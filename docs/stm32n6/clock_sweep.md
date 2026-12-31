# STM32N6: what CPU, flash and NPU clock are worth

How much faster does `mobilenet` get with a faster CPU, faster external flash or a faster NPU?
One clock changed at a time, all others at their maximum. Goal: a feel for which hardware property
pays off for which kind of model. How the clocks are changed: `CLOCK` in
[variants.md](../../firmware/stm32n6/variants.md).

## Setup

- Model: `mobilenet`, full INT8 TFLite (1.47 MiB weights, 2.8 M MACC); weights in the external
  flash (octal DTR), activations in internal RAM
- Board: NUCLEO-N657X0-Q; maximum clocks: CPU 800 MHz, NPU 1 GHz, flash 200 MHz, bus 400 MHz
- CPU = ST's `CM55_Validation` (Cortex-M55 only), CPU+NPU = ST's `NPU_Validation`; epoch
  controller off (needed for per-layer profiling)
- Median of 20 inferences; per-layer times from a separate run with per-layer instrumentation
- Reproduce one step: `make -C firmware/stm32n6 measure CLOCK=flash=87.5` (plus `CORE=cpu`,
  `make ... layers` per layer); the steps here were run in a loop by a script outside the pipeline

| Sweep | Varies | Fixed | Builds |
| --- | --- | --- | --- |
| CPU | CPU 200–800 MHz | flash 200 MHz | CPU |
| Flash | flash 50–200 MHz | CPU 800 MHz, NPU 1 GHz | CPU, CPU+NPU |
| NPU | NPU 200–1000 MHz | CPU 800 MHz, flash 200 MHz | CPU+NPU |

## Results

![Latency vs. clock](img/clock_sweep_latency.png)

Latency per inference [µs]:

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

Same configuration in different sweeps: CPU 23,409 vs. 23,366 µs, CPU+NPU 6,772 vs. 6,766 µs
(and 6,766 µs in the README): the measurements reproduce within 0.2 %.

### How much of the latency depends on which clock

For CPU and flash the latency follows `fixed + k / clock` within 1 %:

| Sweep | Depends on this clock (at max) | Does not | Reading |
| --- | --: | --: | --- |
| CPU clock, CPU build | 6.6 ms | 16.7 ms | 4× CPU clock → only 1.8× faster |
| Flash clock, CPU build | 15.2 ms | 8.2 ms | ~100 MB/s effective from the flash |
| Flash clock, CPU+NPU build | 4.1 ms | 2.7 ms | ~375 MB/s, 94 % of the flash's 400 MB/s |

The NPU clock does not follow this model (11 % off): up to ~400 MHz the NPU itself limits, above
that the flash. The latency behaves like the maximum of both, not their sum.

### Per layer

`mobilenet` has one fully connected layer with 580 KiB of weights (38 % of all weights). Its time
against the rest of the model [µs]:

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

- The FC layer on the NPU moves its 580 KiB at 97 MB/s (flash 50 MHz) to 380 MB/s (200 MHz):
  always close to the flash's bandwidth. It does not compute, it waits for its weights. At NPU
  200 MHz it is limited by the NPU instead (~1 byte per NPU clock).
- On the CPU, the FC layer barely reacts to the CPU clock (1.3× for 4× clock), the other layers do
  (2.5×). The convolutions with small weights are compute bound on the CPU, the FC layer is not.
- The software epochs (`ReduceSum` of the squeeze-excite blocks, run by the CPU inside the NPU
  build) stay at ~0.7 ms whatever the flash or NPU clock.

Raw data (local, not in the repo): `ml/outputs/mobilenet/clock_sweep/`, `summary.csv` and one
`<clock>_<core>_layers.csv` per sweep.

## Lowest clock that costs little latency

A lower clock usually means less power, so: how far down can each clock go before `mobilenet`
gets noticeably slower? (Latency only; power was not measured.)

| Clock | Lowest step within ~5 % of the fastest | One step lower |
| --- | --- | --- |
| Flash | 200 MHz (max) | 162.5 MHz: +14 % (CPU+NPU), +15 % (CPU) |
| NPU | 400 MHz: +4 % (600: +3 %, 800: +0.3 %) | 200 MHz: +56 % |
| CPU (CPU build) | 650 MHz: +6 % | 500 MHz: +17 % |

- The flash should always run at its maximum: every step down costs a lot.
- The NPU can run at 400 MHz instead of 1 GHz for +4 %, or at 800 MHz for +0.3 %. NPU 800 MHz
  and CPU 600 MHz are ST's settings without overdrive (lower core voltage), a cheap way to save
  power for this model.
- Not measured: the CPU clock in the NPU build (the CPU only runs the software epochs and starts
  the epochs there) and combinations; `CLOCK` changes one clock per build.

## Takeaways

For a model like `mobilenet` (weights much larger than the on-chip RAM, streamed from flash on
every inference):

| Upgrade | Effect here |
| --- | --- |
| Add an NPU (same clocks) | 3.5× at 200 MHz flash, 3.6× at 50 MHz |
| Flash 4× faster (50 → 200 MHz) | 3.0× CPU only, 2.8× with NPU |
| CPU 4× faster (200 → 800 MHz) | 1.8× CPU only |
| NPU 5× faster (200 → 1000 MHz) | 1.6×, of which 1.5× comes from 200 → 400 MHz |

- Memory bandwidth decides first: with the NPU, ~60 % of the time hangs on the flash clock.
  A faster or wider flash (or weights in faster memory) helps more than a faster NPU.
- An NPU helps a lot, but only up to the memory limit; beyond ~400 MHz its clock hardly matters
  for this model.
- MACC counts don't predict latency here; bytes of weights per inference do.
- For models whose weights fit into internal RAM (e.g. `edge_bench_mlp`, 21 KiB) the picture
  differs: there the epoch overhead dominates (see [cpu_vs_npu.md](cpu_vs_npu.md)).
