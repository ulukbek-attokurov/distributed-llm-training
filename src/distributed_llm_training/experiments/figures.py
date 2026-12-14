"""Figures for the README, from the files in results/ (run after the experiments)."""

import glob
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results/data_parallel")
RING_RESULTS = Path("results/collectives")
SFT_RESULTS = Path("results/sft")
FIGURES = Path("docs/figures")
BLUE, ORANGE, GRAY, RED = "#257de0", "#f47230", "#b4b4b4", "#dc3c3d"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)


def load(pattern):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(RESULTS / pattern)))]


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGURES / name}")


def correctness():
    data = load("correctness_4ranks.json")[0]
    tol = data["tolerance"]
    variants = list(dict.fromkeys(r["variant"] for r in data["runs"]))[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(tol, 10, color="#fbe3e3", zorder=0)
    ax.axvline(tol, color=RED, lw=1, ls="--")
    ax.text(tol * 1.4, len(variants) - 0.4, "wrong: max |w − w_ref| > 1e-5", color=RED, fontsize=9, va="top")
    for grad_acc, color, marker, dy in [(1, BLUE, "o", 0.12), (2, ORANGE, "s", -0.12)]:
        rows = {r["variant"]: r for r in data["runs"] if r["grad_acc"] == grad_acc}
        ax.scatter(
            [rows[v]["max_abs_diff"] for v in variants],
            [i + dy for i in range(len(variants))],
            color=color,
            marker=marker,
            s=42,
            zorder=3,
            edgecolors="white",
            linewidths=1.5,
            label=f"gradient accumulation {grad_acc}" + (" (no accumulation)" if grad_acc == 1 else " micro-batches"),
        )
    ax.set_yticks(range(len(variants)), [v.replace("pitfall_", "pitfall: ").replace("_", " ") for v in variants])
    ax.set_xscale("log")
    ax.set_xlim(1e-9, 3)
    ax.set_xlabel("max |w − w_ref| after 3 SGD steps, 4 ranks (single-process reference; log scale)")
    ax.set_title("Every data-parallel variant against single-process training")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, fontsize=9)
    ax.grid(axis="y", visible=False)
    save(fig, "correctness.png")


def comm_granularity():
    runs = load("comm_granularity_run*.json")
    counts = [r["tensors"] for r in runs[0]["rows"]]
    per_run = [[r["median_ms"] for r in run["rows"]] for run in runs]
    med = [statistics.median(v) for v in zip(*per_run, strict=True)]
    lo = [min(v) for v in zip(*per_run, strict=True)]
    hi = [max(v) for v in zip(*per_run, strict=True)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(counts, lo, hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(counts, med, color=BLUE, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5)
    for c, m in zip(counts, med, strict=True):
        ax.annotate(f"{m:.0f} ms", (c, m), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(counts, [f"{c}\n{runs[0]['total_mib'] * 1024 / c:g} KiB" for c in counts])
    ax.set_xlabel("16 MiB all-reduced as N tensors (N, size of each)")
    ax.set_ylabel("time, ms (log)")
    ax.set_ylim(top=max(hi) * 2.2)
    ax.set_title("Same bytes, more calls: the fixed cost of one all-reduce")
    ax.text(
        0.02,
        0.95,
        f"median of {len(runs)} runs; band = min–max of run medians\n2 ranks, gloo, 1 thread/rank",
        transform=ax.transAxes,
        fontsize=8.5,
        color=TEXT2,
        va="top",
    )
    save(fig, "comm_granularity.png")


def step_time():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, model in zip(axes, ["wide", "deep"], strict=True):
        runs = load(f"step_time_{model}_run*.json")
        info = runs[0]
        modes = [r["mode"] for r in info["rows"]][::-1]
        per_mode = {m: [next(r["median_ms"] for r in run["rows"] if r["mode"] == m) for run in runs] for m in modes}
        med = [statistics.median(per_mode[m]) for m in modes]
        lo = [statistics.median(per_mode[m]) - min(per_mode[m]) for m in modes]
        hi = [max(per_mode[m]) - statistics.median(per_mode[m]) for m in modes]
        colors = [GRAY if m in ("compute only", "comm only") else BLUE for m in modes]
        ax.barh(range(len(modes)), med, height=0.62, color=colors, xerr=[lo, hi], ecolor=TEXT2, capsize=2.5)
        for i, m in enumerate(med):
            ax.text(m + max(med) * 0.03 + hi[i], i, f"{m:.0f}", va="center", fontsize=8.5)
        ax.set_yticks(range(len(modes)), modes)
        ax.set_xlim(0, max(med) * 1.2)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{model}: {info['layers']} × Linear({info['width']}), {info['tensors']} gradient tensors")
        ax.set_xlabel("step time, ms (median of 3 runs; whisker = min–max)")
    fig.suptitle(
        "Same 33.6 M parameters, 2 ranks: grey = references (no sync / communication alone)",
        x=0.01,
        ha="left",
        fontsize=9,
        color=TEXT2,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, "step_time.png")


def timeline():
    data = json.loads((RESULTS / "timeline.json").read_text())
    modes = data["modes"]
    end = max(s[3] for ranks in modes.values() for spans in ranks for s in spans)
    fig, axes = plt.subplots(len(modes), 1, figsize=(10, 1.25 * len(modes) * data["world_size"]), sharex=True)
    for ax, (name, ranks) in zip(axes, modes.items(), strict=True):
        labels = []
        for r, spans in enumerate(ranks):
            base = (len(ranks) - 1 - r) * 2.4
            for lane, label, start, stop in spans:
                if lane == "compute" and label == "wait":
                    continue
                y = base + (1.0 if lane == "compute" else 0.0)
                color = BLUE if lane == "compute" else ORANGE
                ax.broken_barh([(start, max(stop - start, 0.6))], (y, 0.8), color=color, edgecolor="white", lw=1)
                if lane == "compute":
                    ax.text(
                        start + (stop - start) / 2, y + 0.4, label, color="white", ha="center", va="center", fontsize=8
                    )
            labels += [(base + 0.4, f"rank {r} comm"), (base + 1.4, f"rank {r} compute")]
        n_comm = sum(s[0] == "comm" for s in ranks[0])
        step = max(s[3] for s in ranks[0])
        ax.set_title(f"{name}: {n_comm} all-reduces, step {step:.0f} ms (rank 0)", fontsize=10)
        ax.set_yticks([y for y, _ in labels], [t for _, t in labels], fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, end * 1.02)
    axes[-1].set_xlabel("time since the step started, ms (one traced step, after 3 warm-up steps)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(
        handles,
        ["compute (forward, backward)", "all-reduce in flight"],
        loc="upper left",
        bbox_to_anchor=(0.01, 1.03),
        ncol=2,
        fontsize=9,
    )
    fig.tight_layout()
    save(fig, "timeline.png")


def ring_cost():
    styles = {"ring": (BLUE, "o"), "reduce + broadcast": (ORANGE, "s"), "dist.all_reduce": (TEXT2, "^")}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True)
    for ax, n in zip(axes, [2, 3, 4], strict=True):
        runs = [json.loads(f.read_text()) for f in sorted(RING_RESULTS.glob(f"ring_cost_{n}ranks_run*.json"))]
        for method, (color, marker) in styles.items():
            per_run = [[r["median_ms"] for r in run["rows"] if r["method"] == method] for run in runs]
            mib = [r["kib"] / 1024 for r in runs[0]["rows"] if r["method"] == method]
            med = [statistics.median(v) for v in zip(*per_run, strict=True)]
            ax.plot(mib, med, color=color, lw=2, marker=marker, ms=6, markeredgecolor="white", label=method)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([2**-8, 2**-4, 1, 2**6], ["4 KiB", "64 KiB", "1 MiB", "64 MiB"])
        ax.set_title(f"{n} ranks")
        ax.set_xlabel("tensor size")
    axes[0].set_ylabel("time, ms (log)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 1.08), ncol=3, fontsize=9)
    fig.tight_layout()
    save(fig, "ring_cost.png")


def sft_training():
    runs = {"1 GPU": ("single", ORANGE, "s"), "2 GPUs, data parallel": ("dp_2gpu", BLUE, "o")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for label, (folder, color, marker) in runs.items():
        lines = (SFT_RESULTS / folder / "rows.jsonl").read_text().splitlines()
        evals = [r for r in map(json.loads, lines) if "eval_loss" in r]
        loss = [r["eval_loss"] for r in evals]
        for ax, x in [(axes[0], [r["step"] for r in evals]), (axes[1], [r["elapsed_s"] / 60 for r in evals])]:
            ax.plot(x, loss, color=color, lw=2, marker=marker, ms=6, markeredgecolor="white", label=label)
    axes[0].set_title("Same learning per step")
    axes[0].set_xlabel("optimizer step (1,024 examples each)")
    axes[0].set_ylabel("validation loss")
    axes[1].set_title("Less time per step")
    axes[1].set_xlabel("wall time, minutes")
    axes[1].set_xlim(left=0)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    save(fig, "sft_training.png")


def main():
    ring_cost()
    sft_training()
    correctness()
    comm_granularity()
    step_time()
    timeline()


if __name__ == "__main__":
    main()
