import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ----------------- CONFIG -----------------
# CSV_FILE = "grid_analysis_np6_cuda.csv"
# OUT_FILE = "grid_analysis_plot_cuda.png"
CSV_FILE = "grid_analysis_np6_omp.csv"
OUT_FILE = "grid_analysis_plot_omp.png"

SHAPE_STYLES = {
    "Tall":   {"color": "#3b82f6", "marker": "o", "linestyle": "-"},
    "Wide":   {"color": "#f59e0b", "marker": "s", "linestyle": "--"},
    "Square": {"color": "#10b981", "marker": "^", "linestyle": ":"},
}
TOPOLOGY_ORDER  = ["1x6", "2x3", "3x2", "6x1"]
TOPOLOGY_LABELS = ["1×6", "2×3", "3×2", "6×1"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#e8e8e8",
    "grid.linewidth":    0.6,
    "figure.dpi":        150,
})

# ----------------- LOAD -----------------
df = pd.read_csv(CSV_FILE)
df.columns = df.columns.str.strip()
df["Grid"]      = df["P"].astype(str) + "x" + df["Q"].astype(str)
df["benchmark"] = df["benchmark"].str.replace("MPI+OMP ", "", regex=False).str.strip()

kernels = sorted(df["benchmark"].unique())
shapes  = [s for s in ["Tall", "Wide", "Square"] if s in df["shape"].unique()]

# ----------------- PLOT -----------------
n_cols = min(3, len(kernels))
n_rows = int(np.ceil(len(kernels) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(5.5 * n_cols, 3.8 * n_rows),
                         squeeze=False)

for idx, kernel in enumerate(kernels):
    ax  = axes[idx // n_cols][idx % n_cols]
    kdf = df[df["benchmark"] == kernel]

    for shape in shapes:
        sdf = (
            kdf[kdf["shape"] == shape]
            .groupby("Grid")["gflops"]
            .mean()
            .reindex(TOPOLOGY_ORDER)
        )
        if sdf.isna().all():
            continue
        st = SHAPE_STYLES[shape]
        ax.plot(
            TOPOLOGY_LABELS, sdf.values,
            color=st["color"], marker=st["marker"],
            linestyle=st["linestyle"], linewidth=1.8,
            markersize=6, label=shape,
        )

    ax.set_title(kernel, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel("Grid (P×Q)", fontsize=9)
    ax.set_ylabel("GFLOPS", fontsize=9)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}")
    )
    vals = kdf["gflops"].dropna()
    if not vals.empty:
        pad = (vals.max() - vals.min()) * 0.15 or vals.max() * 0.1
        ax.set_ylim(max(0, vals.min() - pad), vals.max() + pad)

# nascondi subplot vuoti
for idx in range(len(kernels), n_rows * n_cols):
    axes[idx // n_cols][idx % n_cols].set_visible(False)

# legenda condivisa
handles, lbls = axes[0][0].get_legend_handles_labels()
fig.legend(handles, lbls, title="Shape", loc="upper center",
           ncol=3, fontsize=9, title_fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, 1.02))

fig.suptitle("Impact of Grid Topology",
             fontsize=13, fontweight="bold", y=1.05)
fig.tight_layout()
fig.savefig(OUT_FILE, bbox_inches="tight")
print(f"Saved: {OUT_FILE}")
plt.show()