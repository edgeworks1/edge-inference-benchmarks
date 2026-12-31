# STM32N6: what CPU, flash and NPU clock are worth

`mobilenet` (INT8, 1.47 MiB weights in external flash, 2.8 M MACC), one clock changed at a time,
all others at max (CPU 800, NPU 1000, flash 200, bus 400 MHz). EC off, median of 20 inferences.
CPU = `CORE=cpu`, CPU+NPU = default. One step: `make -C firmware/stm32n6 measure CLOCK=flash=87.5`.

## Key facts

| Upgrade | Effect on `mobilenet` |
| --- | --- |
| Flash 4× (50 → 200 MHz) | 3.0× (CPU), 2.8× (CPU+NPU) |
| CPU 4× (200 → 800 MHz) | 1.8× (CPU) |
| NPU 5× (200 → 1000 MHz) | 1.6×, of which 1.5× from 200 → 400 MHz |
| Add the NPU (same clocks) | 3.5× at flash 200 MHz, 3.6× at 50 MHz |

- Memory bound: with the NPU ~60 % of the time depends on the flash clock
- FC layer (580 KiB weights, 38 % of all): always at the flash bandwidth (97 MB/s at 50 MHz,
  380 MB/s at 200 MHz); at NPU 200 MHz limited by the NPU (~1 byte per NPU clock)
- On the CPU the FC layer barely reacts to the CPU clock (1.3× for 4×), the other layers do (2.5×)
- Software epochs (`ReduceSum`) stay at ~0.7 ms for any flash or NPU clock
- Bytes of weights per inference predict latency, MACC do not
- Weights in internal RAM (e.g. `edge_bench_mlp`): epoch overhead dominates instead, see
  [cpu_vs_npu.md](cpu_vs_npu.md)

![Latency vs. clock](img/clock_sweep_latency.png)

## Latency [µs]

| CPU clock [MHz] | 200 | 350 | 500 | 650 | 800 |
| --- | --: | --: | --: | --: | --: |
| CPU | 43,082 | 31,517 | 27,275 | 24,824 | 23,409 |

| Flash clock [MHz] | 50 | 87.5 | 125 | 162.5 | 200 |
| --- | --: | --: | --: | --: | --: |
| CPU | 69,151 | 43,024 | 32,648 | 26,930 | 23,366 |
| CPU+NPU | 19,051 | 12,023 | 9,218 | 7,714 | 6,772 |

| NPU clock [MHz] | 200 | 400 | 600 | 800 | 1000 |
| --- | --: | --: | --: | --: | --: |
| CPU+NPU | 10,533 | 7,057 | 6,988 | 6,785 | 6,766 |

Same configuration in different sweeps agrees within 0.2 %.

Fit `latency = fixed + k / clock` (within 1 %; the NPU clock does not fit, 11 % off):

| Sweep | Depends on the clock (at max) | Fixed | |
| --- | --: | --: | --- |
| CPU clock, CPU | 6.6 ms | 16.7 ms | 4× clock → 1.8× |
| Flash clock, CPU | 15.2 ms | 8.2 ms | ~100 MB/s from flash |
| Flash clock, CPU+NPU | 4.1 ms | 2.7 ms | ~375 MB/s = 94 % of 400 MB/s |

## Per layer [µs]

| | | 50 | 87.5 | 125 | 162.5 | 200 |
| --- | --- | --: | --: | --: | --: | --: |
| Flash [MHz], CPU | FC layer | 40,889 | 24,670 | 18,223 | 14,618 | 12,344 |
| | all other layers | 28,221 | 18,381 | 14,426 | 12,309 | 11,081 |
| Flash [MHz], CPU+NPU | FC layer | 6,120 | 3,514 | 2,472 | 1,911 | 1,560 |
| | other NPU epochs | 12,228 | 7,830 | 6,072 | 5,132 | 4,541 |
| | software epochs (CPU) | 709 | 692 | 683 | 678 | 677 |

| | | 200 | 350 | 500 | 650 | 800 |
| --- | --- | --: | --: | --: | --: | --: |
| CPU [MHz], CPU | FC layer | 15,984 | 13,914 | 13,179 | 12,562 | 12,358 |
| | all other layers | 27,149 | 17,673 | 14,134 | 12,283 | 11,039 |

| | | 200 | 400 | 600 | 800 | 1000 |
| --- | --- | --: | --: | --: | --: | --: |
| NPU [MHz], CPU+NPU | FC layer | 3,016 | 1,567 | 1,566 | 1,560 | 1,560 |
| | other NPU epochs | 6,816 | 4,821 | 4,755 | 4,561 | 4,542 |
| | software epochs (CPU) | 706 | 678 | 673 | 672 | 671 |

## Lowest clock that costs little latency

Latency only, power not measured.

| Clock | Lowest step within ~5 % of the fastest | One step lower |
| --- | --- | --- |
| Flash | 200 MHz (max) | 162.5 MHz: +14 % (CPU+NPU), +15 % (CPU) |
| NPU | 400 MHz: +4 % (600: +3 %, 800: +0.3 %) | 200 MHz: +56 % |
| CPU (CPU build) | 650 MHz: +6 % | 500 MHz: +17 % |

- NPU 800 MHz and CPU 600 MHz are ST's settings without overdrive (lower core voltage)
- Not measured: CPU clock in the NPU build, combinations of clocks

Raw data (local): `ml/outputs/mobilenet/clock_sweep/`.
