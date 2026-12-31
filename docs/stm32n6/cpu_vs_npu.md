# STM32N6: Cortex-M55 only vs. Cortex-M55 + Neural-ART NPU

Which models profit from the NPU of the STM32N6, and which run just as well on the CPU alone?
Same board, same INT8 models, same clocks; the only difference is whether ST's compiler maps the
model onto the NPU or generates plain C code for the Cortex-M55.

## Setup

- Board: NUCLEO-N657X0-Q, development boot mode, MCU @ 800 MHz, NPU @ 1 GHz (overdrive, both apps)
- Model: full INT8 TFLite (`int8_full/model.tflite`) of every checkpoint, the same file for both columns
- Weights in the external flash (XSPI2) in both cases, activations in internal RAM
- Median of 20 inferences with random inputs
- **CPU** = `stedgeai generate --target stm32n6 --c-api legacy` (no `--st-neural-art`), ST's
  `CM55_Validation` app: ST's optimized software kernels on the Cortex-M55
- **CPU+NPU** = `stedgeai generate --target stm32n6 --st-neural-art`, ST's `NPU_Validation` app
  (the `stm32n6` numbers from the README)
- Reproduce per checkpoint (details: [variants.md](../../firmware/stm32n6/variants.md)):
  `make -C ml ckpt-to-stm32n6 CKPT=... CORE=cpu`, `... EC=1`, `... WEIGHTS=ram`; per layer:
  `make -C firmware/stm32n6 layers CORE=cpu` and `make -C firmware/stm32n6 layers`

## Results

| Checkpoint              | Cycles CPU | Cycles CPU+NPU | Latency CPU [µs] | Latency CPU+NPU [µs] | Speedup NPU | Arena CPU [KiB] | Arena CPU+NPU [KiB] | Flash CPU [KiB] | Flash CPU+NPU [KiB] | RAM CPU [KiB] | RAM CPU+NPU [KiB] |
| ----------------------- | ---------: | -------------: | ---------------: | -------------------: | ----------: | --------------: | ------------------: | --------------: | ------------------: | ------------: | ----------------: |
| `edge_bench_mlp`        |     69,395 |         79,056 |               87 |                   99 |        0.9× |             1.1 |                 0.4 |            33.2 |                38.4 |           2.8 |               0.4 |
| `mobilenet`             | 18,721,640 |      5,412,545 |           23,402 |                6,766 |        3.5× |            35.1 |                11.2 |          1638.9 |              1707.5 |          75.0 |              11.3 |
| `mobilenet/bad_simd`    | 18,628,059 |      5,748,717 |           23,285 |                7,186 |        3.2× |            35.1 |                11.2 |          1619.3 |              1772.1 |          74.9 |              11.3 |
| `mobilenet/relu`        | 18,504,829 |      5,292,689 |           23,131 |                6,616 |        3.5× |            35.1 |                11.2 |          1631.5 |              1696.3 |          72.3 |              11.3 |
| `mobilenet_v3_micro_2d` |  5,444,111 |      1,903,379 |            6,805 |                2,379 |        2.9× |            40.6 |                18.6 |           234.9 |               268.8 |          68.9 |              18.6 |

Cycles = MCU cycles per inference at 800 MHz. Speedup NPU = latency CPU / latency CPU+NPU.
Arena = activation memory. Flash and RAM cover the model only, not the whole app: weights and
activations where the compiler placed them (weights in flash here), plus generated network code
(flash, on the CPU including ST's software kernels) and runtime state (RAM).
Repeated measurements agree within 0.2 %, except the MLP on the CPU: 78–87 µs between runs
(its few cycles react to cache and flash prefetch state); the conclusions below hold for the whole
range.

### With the epoch controller

By default the CPU starts every NPU epoch itself and waits for it. With the compiler option
`--enable-epoch-controller`, the NPU's epoch controller runs whole chains of hardware epochs on
its own; the CPU only steps in for software epochs. Same models, same app, only this option added:

| Checkpoint              | Latency CPU [µs] | Latency CPU+NPU [µs] | Latency CPU+NPU+EC [µs] | Gain EC | Speedup NPU | Speedup NPU+EC | EC blobs |
| ----------------------- | ---------------: | -------------------: | ----------------------: | ------: | ----------: | -------------: | -------: |
| `edge_bench_mlp`        |               87 |                   99 |                      64 |   1.55× |        0.9× |           1.4× |        1 |
| `mobilenet`             |           23,402 |                6,766 |                   4,965 |   1.36× |        3.5× |           4.7× |       11 |
| `mobilenet/bad_simd`    |           23,285 |                7,186 |                   5,595 |   1.28× |        3.2× |           4.2× |       13 |
| `mobilenet/relu`        |           23,131 |                6,616 |                   4,940 |   1.34× |        3.5× |           4.7× |       11 |
| `mobilenet_v3_micro_2d` |            6,805 |                2,379 |                   1,266 |   1.88× |        2.9× |           5.4× |        8 |

Gain EC = latency CPU+NPU / latency CPU+NPU+EC. Speedup = latency CPU / latency with NPU.
EC blobs = blocks of consecutive hardware epochs the controller runs without the CPU; software
epochs (e.g. `ReduceSum`) split the chain. Device name in `results.json`: `stm32n6-ec`.

Memory: the EC blobs are large (145 KB for `mobilenet`) but replace most of the generated epoch
code (`network.o` 161 → 72 KB) and take over 34 KB of parameters, so the net change is small:
`mobilenet` +357 B flash (+0.02 %), MLP −9 %; arena unchanged, network state 29 → 13 B. In ST's
validation app the blobs stay read-only data (no `.bss`); an app that copies them to RAM pays
their full size there (STM32Cube AI Studio's app: 126 KB `.bss`).

![Latency per model: CPU only, NPU, NPU + epoch controller](img/cpu_vs_npu_latency.png)

### Weights in internal RAM instead of the external flash

`mobilenet` only (1.47 MiB weights), epoch controller off, same clocks. The weights are copied
into RAM by the debugger before the run; a real product would copy them from flash at boot.

| Weights in | Latency CPU [µs] | Latency CPU+NPU [µs] | Speedup NPU |
| --- | --: | --: | --: |
| external flash (200 MHz) | 23,402 | 6,772 | 3.5× |
| internal RAM | 9,905 | 3,980 | 2.5× |
| Speedup RAM | 2.4× | 1.7× | |

![mobilenet: weights in flash vs. RAM](img/weights_flash_vs_ram.png)

Per part of the model [µs] (per-layer runs, NPU epochs matched to the layers they compute):

| | CPU, flash | CPU, RAM | CPU+NPU, flash | CPU+NPU, RAM |
| --- | --: | --: | --: | --: |
| FC layer (580 KiB weights) | 12,384 | 2,946 | 1,559 | 630 |
| all other NPU hardware epochs / their layers | 10,587 | 6,527 | 4,542 | 2,697 |
| software epochs (`ReduceSum`) / their layers | 469 | 444 | 671 | 659 |

- Where the weights live matters as much as the NPU: the CPU alone with weights in RAM
  (9.9 ms) is not far from the NPU reading from flash (6.8 ms).
- The FC layer gets 4.2× (CPU) and 2.5× (NPU) faster; on the NPU it now reads ~940 MB/s instead
  of ~380 MB/s. The NPU still profits from RAM, but less: from flash it was already at the flash's
  limit, from RAM other parts (software epochs, epoch overhead) become a larger share.
- Placement: NPU build with ST's `stm32n6__noextmem.mpool` (FC weights in AXISRAM2, the rest in
  the NPU RAMs AXISRAM3–5); CPU build without `--binary`, so the weights are a C array inside the
  app image (AXISRAM1/2), activations in the NPU RAMs. This fits up to ~2.7 MB (NPU) or ~1.8 MB
  (CPU app) of weights. The NPU build is `WEIGHTS=ram` ([variants.md](../../firmware/stm32n6/variants.md)); the CPU build needed its own loader
  (ST's refuses weights outside the flash) and is not part of the pipeline.
- Moving the FC weights from AXISRAM2 into the NPU RAMs (own `.mpool`: AXISRAM2 off, NPU RAM5+6
  as one 896 KB block) changes nothing: FC layer 613.3 → 613.5 µs, total 3,980 → 3,977 µs. The FC
  layer takes ~1 weight byte per NPU clock wherever the weights live (also 0.98 B/cycle at
  200 MHz from flash): each weight is used once, so only fewer weights or a higher NPU clock help.
  ST's `npu_profiler.py` confirms it: the compiler plans 589,824 cycles for 589,824 MACs
  (1 MAC/cycle, "ideal 2.0 GOPS"), measured 590,688; all weights flow through one stream engine
  (100 % active, ~1.0 GB/s), while the bus interface (1.03 GB/s) and NPU cache are far from
  their limits.
- Raw data (local, not in the repo): `ml/outputs/mobilenet/weights_in_ram/`,
  `ml/outputs/mobilenet/weights_in_npuram/` (FC in NPU RAM, incl. `npu_profiler.log`).

## Observations

- **Without the epoch controller, tiny models don't profit.** The MLP (21 k MACC) is faster on
  the CPU alone: the CPU starting each epoch and waiting for it costs more than the three small
  dense layers. With the epoch controller all three run as one block and the MLP is 1.4× faster
  than on the CPU. The epoch controller should always be on; here it costs almost no memory
  (see above).
- **The epoch controller helps most where there are many small epochs:**
  `mobilenet_v3_micro_2d` gets 1.9× faster, the larger `mobilenet` only 1.36×, because its time
  goes into weight-bound layers (see below), not into epoch overhead.
- **The MobileNets get 2.9–3.5× faster** with the NPU (4.2–5.4× with the epoch controller), and
  need roughly a third of the RAM: the
  NPU compiler fuses layers and streams intermediate results, so fewer activations are stored.
- **MACC alone doesn't predict latency, memory traffic does.** `mobilenet` has only 1.4× the MACC
  of `mobilenet_v3_micro_2d` but takes 3.4× as long on the CPU. More than half of it (12.4 of
  23.4 ms) is one fully connected layer with 590 k weights (576 KiB), read from the external flash
  on every inference. On the NPU the same layer takes 1.54 ms, i.e. ~380 MB/s: close to the limit
  of the octal DTR flash at 200 MHz (400 MB/s). This layer is bound by the flash, not by compute.
  With the weights in internal RAM, `mobilenet` gets 2.4× (CPU) and 1.7× (NPU) faster (see above).
- **Not everything runs on the NPU.** Ops the NPU can't do (here `ReduceSum` of the
  squeeze-excite blocks) become software epochs on the CPU, wrapped in extra Quantize/Dequantize
  epochs. In `mobilenet_v3_micro_2d` these take 671 µs, more than the same layers in the pure CPU
  build (473 µs); another 301 µs go to epochs without any model layer (data movement, cache
  maintenance). Together that is ~40 % of its NPU latency.
- **Per layer, the gains range widely:** depthwise convolutions with HardSwish and the
  squeeze-excite multiplications get 8–23× faster, larger 1×1 convolutions ~2–4×, while small
  1×1 convolutions and multiplications are often slower on the NPU (0.4–0.7×) because each epoch
  has a fixed start-up cost.
- The layout variants of `mobilenet` (`relu`, `bad_simd`) barely change the CPU time; on the NPU,
  `bad_simd` is the slowest, so it profits least (3.2×).

## Per-layer data

The per-layer statements above compare `make layers CORE=cpu` (one entry per TFLite layer) with
`make layers` (one entry per NPU epoch, epoch controller **off**: with it, ST's profiler only
reports whole blobs). The NPU compiler merges and renames layers, so its epochs were matched to
the TFLite layers by order and op type with a script that is not part of the pipeline (the
matching is a heuristic). Epochs without a model layer are NPU overhead (data conversion, cache
maintenance); `PAD` counts with the following convolution. Per-layer runs add a little overhead,
so their sums are a few percent above the latencies in the tables.

## Why STM32Cube AI Studio shows ~2.5× higher latencies

A run of `mobilenet` in STM32Cube AI Studio (September 2026) reported 16.6 ms with the NPU and
73.4 ms without. The difference comes from the app Studio generates, not from the model:

| | ST validation apps (this table) | Studio app (NUCLEO-N657X0-Q template) |
| --- | --- | --- |
| CPU clock | 800 MHz (overdrive) | 600 MHz |
| NPU clock | 1 GHz | 800 MHz |
| External flash (XSPI2) | 200 MHz, octal DTR | **50 MHz**, octal DTR |
| App code | internal RAM | executed from the external flash (XIP) |
| Epoch controller | off (CPU+NPU), on (CPU+NPU+EC) | on |

Studio already uses the epoch controller, so its 16.6 ms compare to 4,965 µs here (3.3×). With a
quarter of the flash bandwidth, the weight-bound layers dominate. Studio's Flash and RAM
columns count the whole application including runtime and epoch controller blobs (the weights
appear twice in its Flash total), so they are not comparable to the model-only numbers here.
