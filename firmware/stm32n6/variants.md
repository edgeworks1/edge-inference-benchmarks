# STM32N6 variants

Make variables that change what is measured. Each variant gets its own device name in
`results.json`, so measurements never overwrite each other.

```bash
make -C firmware/stm32n6 measure                # NPU (default)            -> stm32n6
make -C firmware/stm32n6 measure CORE=cpu       # Cortex-M55 only          -> stm32n6-cpu
make -C firmware/stm32n6 measure EC=1           # NPU + epoch controller   -> stm32n6-ec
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
