"""Profile the model running on the NUCLEO-N657X0-Q and write ``run.json`` for the ML side.

Runs on Windows with the work folder's venv; called by ``dk.sh``. Like the nRF's run_json.py,
this is the only place that turns device data into the device-independent ``run.json``:

- ``check <c_info>``: after compiling, fail if the model does not fit the Nucleo
- ``measure <model> <c_info> <run.json>``: profile the loaded model over the ST-LINK COM port
- ``layers <layers.json>``: time per layer (CPU build) or per NPU epoch
"""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

BAUD_RATE = 921600
STLINK_V3EC_USB_ID = (0x0483, 0x3754)  # its virtual COM port talks to the ST validation app
# The runner reports MCU cycles per inference: the NPU app [pre, NPU, post, total, ...], the
# CPU-only app (CM55_Validation) only [total]. The total is used.
TOTAL_CYCLES_INDEX = 3
# External RAM of the STM32N6570-DK; the compiler's default memory map includes it, the Nucleo
# has none. A model that places anything there cannot run on the Nucleo.
EXTERNAL_RAM_POOL = "hyperRAM"


# Compiled model (network_c_info.json from stedgeai generate)
def footprint(c_info: dict[str, Any]) -> dict[str, int]:
    """Return weights, activations and the generated network code in bytes."""
    memory = c_info["memory_footprint"]
    return {
        "weights_bytes": memory["weights"],
        "activations_bytes": memory["activations"],
        "network_code_bytes": memory["kernel_flash"],
        "network_ram_bytes": memory["kernel_ram"],
    }


def external_ram_bytes(c_info: dict[str, Any]) -> int:
    """Return how many bytes the compiler placed in external RAM."""
    return sum(
        pool["used_size_bytes"]
        for pool in c_info["memory_pools"]
        if pool["name"] == EXTERNAL_RAM_POOL
    )


def check(c_info: dict[str, Any]) -> None:
    """Print the footprint and exit with an error if the model needs external RAM."""
    for name, value in footprint(c_info).items():
        print(f"{name:20s} {value:>10,}")
    if external := external_ram_bytes(c_info):
        sys.exit(f"Model needs {external:,} B in {EXTERNAL_RAM_POOL}, the Nucleo has none.")


# Board (ST's AiRunner over the ST-LINK virtual COM port)
def find_stlink_port() -> str:
    """Return the COM port of the first connected STLINK-V3EC."""
    from serial.tools import list_ports

    for port in list_ports.comports():
        if (port.vid, port.pid) == STLINK_V3EC_USB_ID:
            return port.device
    sys.exit("No STLINK-V3EC COM port found (is the board connected to the ST-LINK socket?)")


def profile(port: str, inferences: int, per_layer: bool = False) -> dict[str, Any]:
    """Run inferences with random inputs on the loaded model; return ST's profiler data.

    Per-layer timing costs a little time per layer, so it gets warmed-up caches first.
    """
    from stm_ai_runner import AiRunner

    runner = AiRunner()
    runner.connect(f"serial:{port}:{BAUD_RATE}")
    if not runner.is_connected:
        sys.exit(f"Cannot connect on {port}: {runner.get_error()} (run dk.sh load first)")
    try:
        session = runner.session(runner.names[0])
        inputs = runner.generate_rnd_inputs(session.name, batch_size=inferences)
        mode = AiRunner.Mode.PERF_ONLY
        if per_layer:
            session.invoke(inputs, mode=mode, disable_pb=True)
            mode |= AiRunner.Mode.PER_LAYER
        _, profiler = session.invoke(inputs, mode=mode, disable_pb=True)
    finally:
        runner.disconnect()
    return profiler


def total_cycles(values: list[int]) -> int:
    """Total MCU cycles of one inference, for the NPU and the CPU-only app."""
    return values[TOTAL_CYCLES_INDEX] if len(values) > TOTAL_CYCLES_INDEX else values[0]


def measurement(profiler: dict[str, Any]) -> dict[str, Any]:
    """Reduce the per-inference values to medians, robust against a slow first inference."""
    cycles = [total_cycles(values) for values in profiler["debug"]["counters"]["values"]]
    return {
        "cycles": int(statistics.median(cycles)),
        "latency_us": round(statistics.median(profiler["c_durations"]) * 1000),
        "inferences": len(cycles),
        "device": profiler["info"]["device"]["desc"],
    }


def layer_times(profiler: dict[str, Any]) -> dict[str, Any]:
    """Mean time per node in execution order: a model layer (CPU build) or an NPU epoch.

    ``model_layer`` is the layer's number in the compiler report (ST's m_id), "-" for an epoch.
    """
    nodes = [
        {
            "index": index,
            "model_layer": node["m_id"],
            "type": node["layer_desc"],
            "name": node["name"],
            "duration_ms": statistics.fmean(node["c_durations"]),
        }
        for index, node in enumerate(profiler["c_nodes"])
    ]
    return {"total_ms": statistics.fmean(profiler["c_durations"]), "nodes": nodes}


# The compiler records itself and its Neural-ART back end in c_info; names as in run.json
COMPILER_TOOLS = {"ST.EdgeAI.Core": "stedgeai", "ATONN Compiler": "neural_art"}


def toolchain(c_info: dict[str, Any], cubeide: str) -> dict[str, str]:
    """Versions that produced the measurement: compilers as reported by them, plus CubeIDE."""
    tools = {
        COMPILER_TOOLS[tool["name"]]: tool["version"].split()[0]  # "4.0.1-20581 7ed50de05"
        for tool in c_info["environment"]["tools"]
        if tool["name"] in COMPILER_TOOLS
    }
    return {**tools, "cubeide": cubeide}


# run.json
def run_json(
    target: str,
    model: Path,
    c_info: dict[str, Any],
    profiler: dict[str, Any],
    cubeide: str,
    weights: str,
) -> dict:
    """Combine model hash, board measurement and compiled footprint into the run.json format.

    Flash and RAM cover the model only (weights + network code, activations + network state),
    not the whole validation app as on the nRF. ``weights`` says where the weights are.
    """
    memory = footprint(c_info)
    flash_weights = memory["weights_bytes"] if weights == "flash" else 0
    ram_weights = memory["weights_bytes"] - flash_weights
    return {
        "target": target,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        **measurement(profiler),
        "arena_used_bytes": memory["activations_bytes"],
        "flash_bytes": flash_weights + memory["network_code_bytes"],
        "ram_bytes": ram_weights + memory["activations_bytes"] + memory["network_ram_bytes"],
        "toolchain": toolchain(c_info, cubeide),
    }


def main() -> None:
    """Dispatch to ``check``, ``measure`` or ``layers``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check_cmd = commands.add_parser("check", help="check the compiled model against the Nucleo")
    check_cmd.add_argument("c_info", type=Path)
    measure_cmd = commands.add_parser("measure", help="profile the loaded model, write run.json")
    measure_cmd.add_argument("model", type=Path, help="the .tflite/.onnx that was compiled")
    measure_cmd.add_argument("c_info", type=Path)
    measure_cmd.add_argument("output", type=Path)
    measure_cmd.add_argument("--ai-runner", type=Path, required=True, help="STEdgeAI ai_runner")
    measure_cmd.add_argument("--target", default="stm32n6", help="device name in results.json")
    measure_cmd.add_argument("--cubeide", required=True, help="STM32CubeIDE version")
    measure_cmd.add_argument("--weights", choices=["flash", "ram"], default="flash")
    measure_cmd.add_argument("--inferences", type=int, default=20)
    measure_cmd.add_argument("--port", help="COM port (default: first STLINK-V3EC)")
    layers_cmd = commands.add_parser("layers", help="time per layer/epoch, write layers.json")
    layers_cmd.add_argument("output", type=Path)
    layers_cmd.add_argument("--ai-runner", type=Path, required=True, help="STEdgeAI ai_runner")
    layers_cmd.add_argument("--inferences", type=int, default=10)
    layers_cmd.add_argument("--port", help="COM port (default: first STLINK-V3EC)")
    args = parser.parse_args()

    if args.command == "check":
        check(json.loads(args.c_info.read_text()))
        return

    # ST's runner module ships with STEdgeAI and is not installed into the venv
    sys.path.insert(0, str(args.ai_runner))
    port = args.port or find_stlink_port()
    print(f"Profiling {args.inferences} inferences on {port}")
    if args.command == "layers":
        layers = layer_times(profile(port, args.inferences, per_layer=True))
        args.output.write_text(json.dumps(layers, indent=1) + "\n")
        print(f"{len(layers['nodes'])} layers/epochs, {layers['total_ms']:.3f} ms -> {args.output}")
        return
    c_info = json.loads(args.c_info.read_text())
    run = run_json(
        args.target, args.model, c_info, profile(port, args.inferences), args.cubeide, args.weights
    )
    args.output.write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
