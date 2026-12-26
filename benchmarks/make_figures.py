"""Render docs/figures/benchmark_summary.png from the raw result JSONs.

Usage:
    python benchmarks/make_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "benchmarks/results"
METHODS = (
    ("A_generic_any_green", "A: any green", "#9e9e9e"),
    ("B_nearest_plausible", "B: nearest/plausible", "#e0a030"),
    ("C_mylight_learned", "MyLight (learned)", "#2f6fdf"),
)


def main() -> None:
    p4 = json.load(open(f"{R}/phase4_association.json"))["modes"]["end_to_end"]
    p2 = json.load(open(f"{R}/phase2_detection.json"))["modes"]
    p7 = json.load(open(f"{R}/phase7_onnx_benchmark.json"))["pipeline"]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.6), dpi=130)

    a = ax[0, 0]
    vals = [p4[k]["query"]["wrong_lane_green_events"] for k, _, _ in METHODS]
    covs = [p4[k]["query"]["coverage"] for k, _, _ in METHODS]
    bars = a.bar([m[1] for m in METHODS], vals, color=[m[2] for m in METHODS])
    for b, v, c in zip(bars, vals, covs, strict=True):
        a.text(
            b.get_x() + b.get_width() / 2,
            v + 0.3,
            f"{v}\ncoverage {c['num']}/{c['den']}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    a.set_ylim(0, max(vals) * 1.45 + 1)
    a.set_title("Wrong-lane green answers (held-out, end-to-end)")
    a.set_ylabel("queries answered GREEN while own lane not green")

    a = ax[0, 1]
    x = range(len(METHODS))
    cov = [p4[k]["query"]["coverage"]["value"] for k, _, _ in METHODS]
    acc = [p4[k]["query"]["accuracy_at_coverage"]["value"] for k, _, _ in METHODS]
    a.bar([i - 0.2 for i in x], cov, 0.4, label="coverage", color="#b0c4de")
    a.bar(
        [i + 0.2 for i in x], acc, 0.4, label="accuracy at coverage", color=[m[2] for m in METHODS]
    )
    for i in x:
        a.text(i - 0.2, cov[i] + 0.01, f"{cov[i]:.2f}", ha="center", fontsize=8)
        a.text(i + 0.2, acc[i] + 0.01, f"{acc[i]:.3f}", ha="center", fontsize=8)
    a.set_xticks(list(x), [m[1] for m in METHODS])
    a.set_ylim(0, 1.12)
    a.set_title("Coverage and accuracy at coverage (272 held-out queries)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)

    a = ax[1, 0]
    bins = ("width <16", "width 16-32", "width >=32")
    for j, (mode, color) in enumerate((("full_frame", "#9e9e9e"), ("tiled_upper", "#2f6fdf"))):
        ap = [p2[mode]["openlane_v2_heldout"][b]["ap50"] for b in bins]
        a.bar([i + (j - 0.5) * 0.38 for i in range(3)], ap, 0.38, label=mode, color=color)
        for i, v in enumerate(ap):
            a.text(i + (j - 0.5) * 0.38, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(range(3), ["<16 px", "16-32 px", ">=32 px"])
    a.set_ylim(0, 1.0)
    a.set_title("Detector AP@0.5 by light width (OpenLane-V2 held-out)")
    a.legend(fontsize=8)

    a = ax[1, 1]
    stages = ("preprocess", "detection", "classification", "temporal", "association")
    left = {"fp32": 0.0, "int8": 0.0}
    colors = ("#cfd8dc", "#2f6fdf", "#7fb3ff", "#e0a030", "#4caf50")
    for s, c in zip(stages, colors, strict=True):
        for k in ("fp32", "int8"):
            v = p7[k]["latency_ms"][s]["p50"]
            a.barh(k.upper(), v, left=left[k], color=c, label=s if k == "fp32" else None)
            left[k] += v
    p7all = json.load(open(f"{R}/phase7_onnx_benchmark.json"))["int8_pipeline"]
    fallback = all(str(p7all[m]).startswith("fp32") for m in ("detector", "classifier"))
    a.set_yticks([0, 1], ["FP32", "INT8*\n(FP32 fallback)" if fallback else "INT8"])
    for k in ("fp32", "int8"):
        tot = p7[k]["latency_ms"]["total"]
        a.text(
            left[k] + 3,
            k.upper(),
            f"p50 {tot['p50']:.0f} ms, p95 {tot['p95']:.0f} ms, {p7[k]['fps']:.1f} FPS",
            va="center",
            fontsize=8,
        )
    a.set_xlim(0, max(left.values()) * 1.9)
    a.set_title(
        "ONNX Runtime CPU pipeline latency, x86-64 desktop (not Pi 5)"
        + ("\n*INT8 lost accuracy, so the INT8 pipeline keeps FP32 models" if fallback else "")
    )
    a.set_xlabel("p50 ms per frame by stage (4 threads)")
    a.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)

    fig.suptitle("MyLight: lane-aware signal recognition, measured results", fontsize=11)
    fig.tight_layout()
    fig.savefig("docs/figures/benchmark_summary.png")
    print("wrote docs/figures/benchmark_summary.png")


if __name__ == "__main__":
    main()
