# STM32N6: Cortex-M55 only vs. Cortex-M55 + Neural-ART NPU

NUCLEO-N657X0-Q, CPU 800 MHz, NPU 1 GHz, same full INT8 TFLite per checkpoint, weights in the
external flash (200 MHz), median of 20 inferences. CPU = `CORE=cpu` (ST's `CM55_Validation`,
software kernels), CPU+NPU = default (`NPU_Validation`). How: [variants.md](../../firmware/stm32n6/variants.md).

## Key facts

- MobileNets: NPU 2.9–3.5× faster than the CPU alone, 4.2–5.4× with the epoch controller (EC)
- MLP (21 k MACC): slower on the NPU without EC (99 vs. 87 µs), 1.4× faster with EC (64 µs)
- EC: 1.28–1.88× faster, ~0 memory cost (`mobilenet` +357 B flash); always use it
- NPU builds need ~⅓ of the RAM (fused layers, streamed activations)
- `mobilenet` is memory bound: one FC layer (576 KiB weights) = 12.4 of 23.4 ms on the CPU;
  on the NPU 1.54 ms ≈ 380 MB/s, the flash limit (400 MB/s)
- Weights in internal RAM: 2.4× (CPU), 1.7× (NPU); CPU from RAM (9.9 ms) ≈ NPU from flash (6.8 ms)
- Ops the NPU can't run (`ReduceSum`) become software epochs: in `mobilenet_v3_micro_2d` 671 µs
  (CPU build: 473 µs) + 301 µs epochs without a model layer = ~40 % of its NPU latency
- Per layer: depthwise conv + HardSwish and SE multiplications 8–23× faster, large 1×1 conv 2–4×,
  small 1×1 conv and multiplications 0.4–0.7× (fixed start-up cost per epoch)

## Results

| Checkpoint              | Cycles CPU | Cycles CPU+NPU | Latency CPU [µs] | Latency CPU+NPU [µs] | Speedup NPU | Arena CPU [KiB] | Arena CPU+NPU [KiB] | Flash CPU [KiB] | Flash CPU+NPU [KiB] | RAM CPU [KiB] | RAM CPU+NPU [KiB] |
| ----------------------- | ---------: | -------------: | ---------------: | -------------------: | ----------: | --------------: | ------------------: | --------------: | ------------------: | ------------: | ----------------: |
| `edge_bench_mlp`        |     69,395 |         79,056 |               87 |                   99 |        0.9× |             1.1 |                 0.4 |            33.2 |                38.4 |           2.8 |               0.4 |
| `mobilenet`             | 18,721,640 |      5,412,545 |           23,402 |                6,766 |        3.5× |            35.1 |                11.2 |          1638.9 |              1707.5 |          75.0 |              11.3 |
| `mobilenet/bad_simd`    | 18,628,059 |      5,748,717 |           23,285 |                7,186 |        3.2× |            35.1 |                11.2 |          1619.3 |              1772.1 |          74.9 |              11.3 |
| `mobilenet/relu`        | 18,504,829 |      5,292,689 |           23,131 |                6,616 |        3.5× |            35.1 |                11.2 |          1631.5 |              1696.3 |          72.3 |              11.3 |
| `mobilenet_v3_micro_2d` |  5,444,111 |      1,903,379 |            6,805 |                2,379 |        2.9× |            40.6 |                18.6 |           234.9 |               268.8 |          68.9 |              18.6 |

Cycles at 800 MHz. Flash and RAM = model only (weights, activations, network code incl. ST's
kernels on the CPU, runtime state). Repeated runs agree within 0.2 %, except the MLP on the CPU
(78–87 µs).

![Latency per model: CPU only, NPU, NPU + epoch controller](img/cpu_vs_npu_latency.png)

## With the epoch controller (`EC=1`)

| Checkpoint              | Latency CPU [µs] | CPU+NPU [µs] | CPU+NPU+EC [µs] | Gain EC | Speedup NPU | Speedup NPU+EC | EC blobs |
| ----------------------- | ---------------: | -----------: | --------------: | ------: | ----------: | -------------: | -------: |
| `edge_bench_mlp`        |               87 |           99 |              64 |   1.55× |        0.9× |           1.4× |        1 |
| `mobilenet`             |           23,402 |        6,766 |           4,965 |   1.36× |        3.5× |           4.7× |       11 |
| `mobilenet/bad_simd`    |           23,285 |        7,186 |           5,595 |   1.28× |        3.2× |           4.2× |       13 |
| `mobilenet/relu`        |           23,131 |        6,616 |           4,940 |   1.34× |        3.5× |           4.7× |       11 |
| `mobilenet_v3_micro_2d` |            6,805 |        2,379 |           1,266 |   1.88× |        2.9× |           5.4× |        8 |

- EC blobs = blocks of hardware epochs run without the CPU; software epochs split them
- Many small epochs gain most (`micro_2d` 1.88×); weight-bound `mobilenet` only 1.36×
- Memory: blobs (145 KB) replace the epoch code (`network.o` 161 → 72 KB): net +0.02 % flash
  (`mobilenet`), −9 % (MLP); arena unchanged. An app copying the blobs to RAM pays their full size

## Weights in internal RAM (`mobilenet`, EC off)

| Weights in | Latency CPU [µs] | Latency CPU+NPU [µs] | Speedup NPU |
| --- | --: | --: | --: |
| external flash (200 MHz) | 23,402 | 6,772 | 3.5× |
| internal RAM | 9,905 | 3,980 | 2.5× |
| Speedup RAM | 2.4× | 1.7× | |

![mobilenet: weights in flash vs. RAM](img/weights_flash_vs_ram.png)

| Per part [µs] | CPU, flash | CPU, RAM | CPU+NPU, flash | CPU+NPU, RAM |
| --- | --: | --: | --: | --: |
| FC layer (580 KiB weights) | 12,384 | 2,946 | 1,559 | 630 |
| other NPU epochs / their layers | 10,587 | 6,527 | 4,542 | 2,697 |
| software epochs (`ReduceSum`) / their layers | 469 | 444 | 671 | 659 |

- FC layer on the NPU: 380 → 940 MB/s; ~1 weight byte per NPU clock wherever the weights live
  (moving them into the NPU RAMs: 613.3 → 613.5 µs). Only fewer weights or a faster NPU help
- NPU: `WEIGHTS=ram` (ST's `stm32n6__noextmem.mpool`, up to ~2.7 MB). CPU: weights as C array in
  the app image (up to ~1.8 MB), needs its own loader, not in the pipeline

## Per-layer data

`make layers CORE=cpu` (per TFLite layer) vs. `make layers` (per NPU epoch, EC off). Epochs were
matched to layers by order and op type (heuristic, script not in the pipeline). Per-layer sums
are a few percent above the latencies.

## STM32Cube AI Studio (~2.5× slower)

| | ST validation apps (here) | Studio app (Nucleo template) |
| --- | --- | --- |
| CPU / NPU clock | 800 MHz / 1 GHz | 600 / 800 MHz |
| External flash | 200 MHz | **50 MHz** |
| App code | internal RAM | external flash (XIP) |
| Epoch controller | off / on | on |

Studio's `mobilenet`: 16.6 ms (NPU + EC) vs. 4,965 µs here (3.3×), mostly the 50 MHz flash.
Its Flash/RAM columns count the whole app, not comparable to the model-only numbers here.
