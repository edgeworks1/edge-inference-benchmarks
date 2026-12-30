# STM32N6 variants

Make variables that change what is measured. Each variant gets its own device name in
`results.json`, so measurements never overwrite each other.

```bash
make -C firmware/stm32n6 measure                # NPU (default)            -> stm32n6
make -C firmware/stm32n6 measure CORE=cpu       # Cortex-M55 only          -> stm32n6-cpu
make -C firmware/stm32n6 measure EC=1           # NPU + epoch controller   -> stm32n6-ec
make -C firmware/stm32n6 measure WEIGHTS=ram    # NPU, weights in RAM      -> stm32n6-ram
make -C firmware/stm32n6 measure EC=1 WEIGHTS=ram                         # -> stm32n6-ec-ram
```

## CORE=cpu: Cortex-M55 only

| | `CORE=npu` | `CORE=cpu` |
| --- | --- | --- |
| `stedgeai generate` | `--st-neural-art` | `--c-api legacy --binary --address 0x71000000 --memory-pool cm55_mempool_nucleo.json` |
| ST app | `NPU_Validation` | `CM55_Validation` (same clocks) |
| Loader | `n6_loader.py` | `cm55_loader.py` |
| Weights | external flash | external flash at `0x71000000` |
| Activations | NPU compiler's memory map | [config/cm55_mempool_nucleo.json](config/cm55_mempool_nucleo.json) |

- `CM55_Validation` only supports the legacy C API (`--address` fails with `E102` otherwise).
- `cm55_mempool_nucleo.json` = ST's `mypool_N6.json` without `POOL_EXT`: the Nucleo has no
  external RAM.
- The CPU app reports one cycle counter per inference instead of four; `run_json.py` handles both.
- `generate` writes the core into `st_ai_output/core`; `load` refuses a model compiled for the
  other core.

## EC=1: epoch controller

The NPU runs chains of hardware epochs on its own instead of the CPU starting each one. `dk.sh`
writes a Neural-ART profile `ec` into the work folder: ST's `default` profile (options and memory
map, as `--st-neural-art` uses without a profile) plus `--enable-epoch-controller`, so that is the
only difference. Needs the NPU (`CORE=cpu EC=1` is an error).

## WEIGHTS=ram: NPU weights in internal RAM

By default the weights live in the external flash and are read from it on every inference.
`WEIGHTS=ram` compiles with ST's memory map without external memories
(`scripts/N6_scripts/my_mpools/stm32n6__noextmem.mpool`), otherwise ST's `default` profile as
for EC. The weights then go to AXISRAM2 and the NPU RAMs (AXISRAM3–6), up to ~2.7 MB; the NPU app
itself only uses AXISRAM1. `n6_loader.py` writes them there through the debugger when loading,
like the app (a product would copy them from flash at boot). In `results.json` they count as RAM.

NPU only: for `CORE=cpu`, ST's `cm55_loader.py` refuses weights outside the external flash.

## make layers: time per layer or epoch

`make layers` takes the same variables as `measure` and writes to `build/layers/<device name>/`:

| File | Content |
| --- | --- |
| `layers.json` | mean time per node in execution order (`index`) over 10 inferences: per model layer (`CORE=cpu`; `model_layer` = `m_id` in the report) or per NPU epoch (`model_layer` `-`) |
| `network_generate_report.txt` | compiler report: names the layers (CPU build) |
| `network_c_info.json` | compiler output: which layers each NPU epoch contains |

- The NPU compiler merges several layers into one epoch and renames them, so CPU and NPU nodes
  do not match one to one.
- With `EC=1` ST's profiler reports whole epoch blocks, not single epochs: use `EC=0` per layer.
- Per-layer timing adds a little overhead, so the sum is a few percent above `measure`.
