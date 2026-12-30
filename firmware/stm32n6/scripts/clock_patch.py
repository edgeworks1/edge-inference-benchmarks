"""Print ST's system_clock_config.c with one clock changed: cpu, flash or npu (variants.md).

python3 clock_patch.py <original system_clock_config.c> <cpu|flash|npu>=<MHz> > patched.c
"""

import sys
from pathlib import Path

# MHz -> PLL (M, N, P1, P2): 64 MHz HSI / M * N / P1 / P2, VCO (64 / M * N) within 800..1600 MHz
PLL = {
    "cpu": {200: (16, 200, 4, 1), 350: (16, 350, 4, 1), 500: (16, 250, 2, 1),
            650: (16, 325, 2, 1), 800: (16, 400, 2, 1)},
    "flash": {50: (16, 200, 4, 4), 87.5: (16, 350, 4, 4), 125: (16, 250, 4, 2),
              162.5: (16, 325, 4, 2), 200: (16, 200, 4, 1)},
    "npu": {200: (8, 100, 4, 1), 400: (8, 100, 2, 1), 600: (8, 150, 2, 1),
            800: (8, 100, 1, 1), 1000: (8, 125, 1, 1)},
}  # fmt: skip
START = "void SystemClock_Config_HSI_overdrive(void)"
END = "void SystemClock_Config_HSI_no_overdrive(void)"


def edits(clock: str, m: int, n: int, p1: int, p2: int) -> list[tuple[str, str]]:
    """Text replacements: npu retunes PLL2 (NPU only); cpu (IC1) and flash (IC3) move to PLL4."""
    if clock == "npu":
        return [
            ("PLL2.PLLM = 8;", f"PLL2.PLLM = {m};"),
            ("PLL2.PLLN = 125;", f"PLL2.PLLN = {n};"),
            ("PLL2.PLLP1 = 1;", f"PLL2.PLLP1 = {p1};"),
            ("PLL2.PLLP2 = 1;", f"PLL2.PLLP2 = {p2};"),
        ]
    pll4 = {"PLLState": "RCC_PLL_ON", "PLLSource": "RCC_PLLSOURCE_HSI", "PLLM": m, "PLLN": n,
            "PLLFractional": 0, "PLLP1": p1, "PLLP2": p2}  # fmt: skip
    pll4_on = "\r\n  ".join(f"RCC_OscInitStruct.PLL4.{key} = {val};" for key, val in pll4.items())
    replace = [("RCC_OscInitStruct.PLL4.PLLState = RCC_PLL_OFF;", pll4_on)]
    if clock == "cpu":
        source = "IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL"
        return [*replace, (f"{source}1", f"{source}4")]
    source = "ICSelection[RCC_IC3].ClockSelection = RCC_ICCLKSOURCE_PLL"
    divider = "ICSelection[RCC_IC3].ClockDivider = "
    return [*replace, (f"{source}1", f"{source}4"), (f"{divider}4;", f"{divider}1;")]


def main() -> None:
    """Apply the edits to the overdrive function only and print the file (CRLF as in ST's)."""
    original, spec = Path(sys.argv[1]), sys.argv[2]
    clock, _, mhz = spec.partition("=")
    if float(mhz or 0) not in PLL.get(clock, {}):
        steps = {c: list(s) for c, s in PLL.items()}
        sys.exit(f"clock_patch: {spec} not supported, steps: {steps}")
    text = original.read_bytes().decode()
    start, end = text.index(START), text.index(END)
    code = text[start:end]
    for old, new in edits(clock, *PLL[clock][float(mhz)]):
        assert code.count(old) == 1, f"not in ST's clock function: {old}"
        code = code.replace(old, new)
    sys.stdout.buffer.write((text[:start] + code + text[end:]).encode())


if __name__ == "__main__":
    main()
