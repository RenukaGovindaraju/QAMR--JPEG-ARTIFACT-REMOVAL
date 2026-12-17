from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "QAMR_FINAL_V2"
BASE = ROOT / "paper_results/quantitative"
OUT = BASE / "combined"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "JPEG", "QGAC", "FBCNN", "ARCRL",
    "EARN", "DAGN", "JDEC", "HQGN", "QAMR"
]

COLORS = {
    "JPEG": "#808080",
    "QGAC": "#332288",
    "FBCNN": "#4477AA",
    "ARCRL": "#AA3377",
    "EARN": "#228833",
    "DAGN": "#66CCEE",
    "JDEC": "#AA4499",
    "HQGN": "#BBBB33",
    "QAMR": "#CC3311"
}

MARKERS = {
    "JPEG": "x",
    "QGAC": "s",
    "FBCNN": "^",
    "ARCRL": "v",
    "EARN": "D",
    "DAGN": "P",
    "JDEC": "X",
    "HQGN": "d",
    "QAMR": "o"
}

COUNTS = {
    "LIVE1": 29,
    "BSDS500": 200,
    "Urban100": 100
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def read_table(path):
    df = pd.read_csv(path)
    df.columns = [
        str(c).strip().lower().replace("-", "_")
        for c in df.columns
    ]

    aliases = {
        "quality_factor": "qf",
        "bench": "dataset",
        "model": "method",
        "psnr": "psnr_rgb",
        "rgb_psnr": "psnr_rgb",
        "ssim": "ssim_rgb",
        "rgb_ssim": "ssim_rgb",
        "psnr_b_local": "psnr_b",
        "psnrb": "psnr_b",
        "psnr_b_db": "psnr_b"
    }

    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    required = {"dataset", "method", "qf"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Unexpected columns in {path}: {df.columns.tolist()}"
        )

    df["method"] = df["method"].astype(str).str.strip()
    df["qf"] = pd.to_numeric(df["qf"])

    print("Loaded:", path)
    print("Columns:", df.columns.tolist())

    return df


def draw(df, metric, ylabel, datasets, qfs, filename):

    if metric not in df.columns:
        raise ValueError(f"Missing metric column: {metric}")

    fig, axes = plt.subplots(
        1, len(datasets),
        figsize=(5.2 * len(datasets), 6.2),
        squeeze=False
    )

    axes = axes[0]
    legend_handles = {}

    for ax, dataset in zip(axes, datasets):

        for method in METHODS:

            subset = df[
                (df["dataset"] == dataset) &
                (df["method"] == method) &
                (df["qf"].isin(qfs))
            ].copy()

            if subset.empty:
                continue

            if subset["qf"].duplicated().any():
                raise ValueError(
                    f"Duplicate values: {dataset}, {method}"
                )

            subset = subset.sort_values("qf")
            subset[metric] = pd.to_numeric(
                subset[metric], errors="coerce"
            )
            subset = subset.dropna(subset=[metric])

            if subset.empty:
                continue

            local = method == "QAMR"

            label = method + (" (L)" if local else " (P)")

            line, = ax.plot(
                subset["qf"],
                subset[metric],
                color=COLORS[method],
                marker=MARKERS[method],
                linestyle="-" if local else "--",
                linewidth=2.5 if local else 1.5,
                markersize=6 if local else 5,
                label=label,
                zorder=10 if local else 3
            )

            legend_handles[method] = line

            print(
                dataset, method, metric,
                list(zip(subset["qf"], subset[metric]))
            )

        ax.set_title(
            f"{dataset} (N={COUNTS[dataset]})",
            pad=10
        )

        ax.set_xlabel("JPEG quality factor (QF)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(qfs)
        ax.grid(True, alpha=0.20)
        ax.margins(x=0.06, y=0.05)

    present = [m for m in METHODS if m in legend_handles]

    fig.legend(
        [legend_handles[m] for m in present],
        [legend_handles[m].get_label() for m in present],
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.98)
    )

    note = (
        "P: published results from HQGN. "
        "L: local QAMR measurements.\n"
        "Published and local evaluations were conducted separately."
    )

    if metric == "psnr_b":
        note += (
            "\nLocal PSNR-B equivalence to the published "
            "implementation has not been established."
        )

    fig.text(
        0.5, 0.025, note,
        ha="center", va="bottom", fontsize=9
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        top=0.79,
        bottom=0.21,
        wspace=0.32
    )

    for ext in ("png", "pdf", "svg"):
        path = OUT / f"{filename}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("SAVED:", path)

    plt.close(fig)


main = read_table(BASE / "HQGN_Table1_plus_QAMR.csv")

datasets = ["LIVE1", "BSDS500", "Urban100"]
qfs = [10, 20, 30, 40]

draw(
    main, "psnr_rgb", "RGB PSNR (dB)",
    datasets, qfs, "Figure_3_QF_vs_PSNR"
)

draw(
    main, "ssim_rgb", "RGB SSIM",
    datasets, qfs, "Figure_4_QF_vs_SSIM"
)

draw(
    main, "psnr_b", "PSNR-B (dB)",
    datasets, qfs, "Figure_S1_QF_vs_PSNRB"
)

perceptual = read_table(BASE / "HQGN_Table2_plus_QAMR.csv")

for metric, ylabel, filename in [
    ("lpips", "LPIPS (lower is better)", "Figure_S2_LPIPS"),
    ("dists", "DISTS (lower is better)", "Figure_S3_DISTS"),
    ("musiq", "MUSIQ (higher is better)", "Figure_S4_MUSIQ")
]:
    draw(
        perceptual, metric, ylabel,
        ["LIVE1", "Urban100"],
        [10, 20],
        filename
    )

print("\nCOMBINED GRAPH GENERATION COMPLETE")
print("Saved in:", OUT)

