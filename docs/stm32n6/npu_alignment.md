# STM32N6 NPU: channel alignment and MobileNet optimization

NUCLEO-N657X0-Q, ST Edge AI Core 4.0.1, INT8 TFLite, max clocks, median of 20 inferences,
per layer with EC off. Probe and variant scripts are local only (not in the repo).

## How the NPU handles channel counts

Probes: chains of 1×1 convolutions (1×5 pixels) with varied channel counts.

- **Input channels go in equal chunks of ≤ 128; the chunk size must divide the count.**
  - Prime input channels 131–251: 3.7–6× slower per layer (`c → 64`: 104–175 µs vs. 26–39 µs for neighbours)
  - ≤ 127 input channels: smooth, no steps; 257: exception (97 µs)
  - Fewer, larger chunks are faster: 143 = 11·13: 32 µs, 145 = 5·29: 26 µs
- Input channels divisible by 2, 3 or 4 → layer spread over several convolution units (240: 2, 288/576: 3)
- Bad input + odd output add up: `239 → 287`: 1,142 µs vs. `240 → 288`: 85 µs
- Prime output channels: ~+8 µs per small layer (`64 → 59`: 39 µs vs. `64 → 60`: 32 µs)
- Multiples of 8 or 16 bring nothing by themselves: `64 → c` = ~11 µs + 0.35 µs per output channel

![c -> 64 convolution time vs. input channels](img/npu_cin_scan.png)

## Whole networks (untrained, same weights and calibration)

| Variant | NPU, flash | NPU, RAM | NPU + EC | CPU only |
| --- | --: | --: | --: | --: |
| aligned (original channels) | 6,877 µs | 4,203 µs | 5,420 µs | 23,865 µs |
| bad_simd (all −1) | +7 % | +9 % | +12 % | – * |
| prime (every count > 128 → prime below) | **+50 %** | **+71 %** | **+68 %** | −1 % |

- Trained `bad_simd` vs. `mobilenet`: NPU +6 %, NPU + EC +13 %, CPU −0.5 %: the chunk rule, not SIMD
- \* untrained `bad_simd` is 26 % faster on the CPU, all in the FC layer: data-dependent effect of
  ST's CPU kernel (not investigated); trained models are equal on the CPU

## Trained mobilenet: what helps

![Trained mobilenet per optimization step](img/npu_optimization_steps.png)

| Change | NPU, flash | NPU, RAM | NPU + EC | NPU, RAM + EC |
| --- | --: | --: | --: | --: |
| original | 6,772 µs | 3,980 µs | 4,965 µs | 2,330 µs |
| global pooling as `avg_pool2d` | 6,035 µs | 3,266 µs | 4,300 µs | **1,670 µs** |

- All together: **6,772 → 1,670 µs (4.05×)**, same FP32 MAE (0.5062 m), INT8 MAE 0.5545 → 0.5346 m
- `avg_pool2d(x, kernel_size=x.shape[-2:])` instead of `AdaptiveAvgPool2d(1)`: TFLite `MEAN`
  (software on the CPU, 30 software epochs) becomes `AVERAGE_POOL_2D` on the NPU: 0 software
  epochs, 1 EC block instead of 11. Same math, no retraining
- Smaller head 576 → 256 (needs retraining): −18 % from flash, −24 % with EC, ~0 % from RAM
- Compiler options: `-O3` −2 %, `--Oauto --Omax-ca-pipe 0` +19 %: keep the defaults

## Rules for a MobileNet on the STM32N6 NPU

| Avoid | Do |
| --- | --- |
| input channels > 128 that are prime or have only small divisors (139, 239, 283, 571, …) | channels > 128 with a divisor ≤ 128, ideally divisible by 2/3/4 (240, 288, 576) |
| `AdaptiveAvgPool2d` / `torch.mean` for global pooling | `avg_pool2d` with a fixed kernel |
| large FC layers with weights in flash | `EC=1`, `WEIGHTS=ram` if the weights fit (~2.7 MB) |
| `--Oauto` | check the compiler report: 0 `pure software (SW) epochs`; `make layers` for outliers |

Limits: measured on 1×1 convolutions at 1×5 pixels, confirmed on full MobileNets; chunk size and
unit split inferred from measurements, not from ST documentation.
