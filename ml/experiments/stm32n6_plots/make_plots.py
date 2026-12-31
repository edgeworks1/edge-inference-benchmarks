"""Plots for the STM32N6 reports in docs/stm32n6/.

Raw data from ml/outputs (clock sweep, channel scan); totals that the reports list in tables are
copied here as constants, so plot and table always show the same numbers. Writes PNGs to
docs/stm32n6/img/. Run from the repo root:

    uv run --no-project --with matplotlib python ml/experiments/stm32n6_plots/make_plots.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUTPUTS = REPO / "ml" / "outputs"
IMG = REPO / "docs" / "stm32n6" / "img"

# Reference palette (dataviz skill), light mode; first three categorical slots validated
SURFACE, TEXT, TEXT_2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# Latencies [us] as listed in cpu_vs_npu.md
MODELS = ["edge_bench_mlp", "micro_2d", "mobilenet", "mobilenet/relu", "mobilenet/bad_simd"]
CPU = [87, 6805, 23402, 23131, 23285]
NPU = [99, 2379, 6766, 6616, 7186]
NPU_EC = [64, 1266, 4965, 4940, 5595]
# npu_alignment.md, trained mobilenet
OPTIMIZATION = [
    ("flash (default)", 6772),
    ("flash + avg_pool2d", 6035),
    ("RAM + EC", 2330),
    ("RAM + EC + avg_pool2d", 1670),
]


def style() -> None:
    """Recessive grid and axes, text in text colors."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "font.size": 9,
    })  # fmt: skip


def save(fig: plt.Figure, name: str) -> None:
    """Write one PNG and close the figure."""
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(IMG / name)


def sweep_points(clock: str, core: str) -> list[tuple[float, int]]:
    """(MHz, latency us) of one sweep from the clock sweep summary."""
    with open(OUTPUTS / "mobilenet" / "clock_sweep" / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    points = [(float(r["mhz"]), int(r["latency_us"])) for r in rows]
    keys = [(r["clock"], r["core"]) for r in rows]
    return sorted(p for p, k in zip(points, keys, strict=True) if k == (clock, core))


def bar_labels(ax: plt.Axes, bars, fmt: str = "{:,.0f}") -> None:
    """Value at the end of each horizontal bar, in secondary text color."""
    for bar in bars:
        width = bar.get_width()
        ax.annotate(fmt.format(width), (width, bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7, color=TEXT_2)  # fmt: skip


# cpu_vs_npu.md
def plot_cpu_vs_npu() -> None:
    """Latency per model: CPU only, NPU, NPU + epoch controller (log scale)."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    height, gap = 0.26, 0.02
    for i, (label, values, color) in enumerate(
        [("CPU only", CPU, ORANGE), ("NPU", NPU, BLUE), ("NPU + epoch controller", NPU_EC, AQUA)]
    ):
        ys = [m + (i - 1) * (height + gap) for m in range(len(MODELS))]
        bar_labels(ax, ax.barh(ys, values, height, color=color, label=label))
    ax.set_yticks(range(len(MODELS)), MODELS)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(40, 80000)
    ax.set_xlabel("latency per inference [µs], log scale")
    ax.set_title("STM32N6: CPU only vs. NPU", pad=24)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "cpu_vs_npu_latency.png")


def plot_weights_ram() -> None:
    """mobilenet: weights in flash vs. internal RAM."""
    fig, ax = plt.subplots(figsize=(6, 2.2))
    height = 0.36
    for i, (label, values, color) in enumerate(
        [("weights in flash", [23402, 6772], ORANGE), ("weights in RAM", [9905, 3980], BLUE)]
    ):
        bar_labels(ax, ax.barh([y + (i - 0.5) * (height + 0.02) for y in (0, 1)], values,
                               height, color=color, label=label))  # fmt: skip
    ax.set_yticks([0, 1], ["CPU only", "CPU + NPU"])
    ax.invert_yaxis()
    ax.set_xlim(0, 27000)
    ax.set_xlabel("latency per inference [µs]")
    ax.set_title("mobilenet: where the weights live")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "weights_flash_vs_ram.png")


# clock_sweep.md
def plot_clock_sweep() -> None:
    """Latency vs. clock, one panel per clock, measured points and fit a + b/f."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    panels = [
        ("CPU clock [MHz]", [("CPU only", "cpu", "cpu", ORANGE, "o")]),
        ("flash clock [MHz]", [("CPU only", "flash", "cpu", ORANGE, "o"),
                               ("CPU + NPU", "flash", "npu", BLUE, "s")]),
        ("NPU clock [MHz]", [("CPU + NPU", "npu", "npu", BLUE, "s")]),
    ]  # fmt: skip
    for ax, (xlabel, series) in zip(axes, panels, strict=True):
        for label, clock, core, color, marker in series:
            points = sweep_points(clock, core)
            fs, ts = [f for f, _ in points], [t / 1000 for _, t in points]
            ax.plot(fs, ts, marker=marker, markersize=6, color=color, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)  # fmt: skip
            label_style = {"ha": "right", "fontsize": 7, "color": TEXT_2}
            ax.annotate(f"{ts[-1]:.1f} ms", (fs[-1], ts[-1]), xytext=(0, 7),
                        textcoords="offset points", **label_style)  # fmt: skip
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 75)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("latency [ms]")
    fig.suptitle("mobilenet: one clock varied, all others at maximum", fontweight="bold",
                 fontsize=11, color=TEXT)  # fmt: skip
    save(fig, "clock_sweep_latency.png")


# npu_alignment.md
def is_prime(n: int) -> bool:
    """Trial division."""
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


def plot_cin_scan() -> None:
    """1x1 convolution c -> 64: primes above 128 vs. composites."""
    path = OUTPUTS / "npu_alignment" / "cin_scan_ram" / "conv_times.csv"
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["adapter"] == "0"]
    fig, ax = plt.subplots(figsize=(8, 3))
    for label, keep, color, marker in [
        ("composite", lambda c: not is_prime(c), BLUE, "o"),
        ("prime", is_prime, ORANGE, "^"),
    ]:
        sel = [(int(r["c_in"]), float(r["us"])) for r in rows if keep(int(r["c_in"]))]
        ax.scatter([c for c, _ in sel], [t for _, t in sel], s=28, color=color, marker=marker,
                   label=label, edgecolors=SURFACE, linewidths=1)  # fmt: skip
    ax.annotate("257: compiler takes another path", (257, 96.5), xytext=(-150, 25),
                textcoords="offset points", fontsize=7, color=TEXT_2,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})  # fmt: skip
    ax.set_ylim(0, 190)
    ax.set_xlabel("input channels c (odd values 129…259), output channels 64")
    ax.set_ylabel("time per layer [µs]")
    ax.set_title("NPU: input channels > 128 that are prime run 3.7–6× slower")
    ax.legend(loc="upper left")
    save(fig, "npu_cin_scan.png")


def plot_optimization() -> None:
    """Trained mobilenet: latency per optimization step."""
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    labels, values = zip(*OPTIMIZATION, strict=True)
    bars = ax.barh(range(len(values)), values, 0.55, color=BLUE)
    bar_labels(ax, bars)
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 8000)
    ax.set_xlabel("latency per inference [µs], NPU")
    ax.set_title("Trained mobilenet: 4.05× faster, same accuracy")
    ax.grid(axis="y", visible=False)
    save(fig, "npu_optimization_steps.png")


if __name__ == "__main__":
    style()
    plot_cpu_vs_npu()
    plot_weights_ram()
    plot_clock_sweep()
    plot_cin_scan()
    plot_optimization()
