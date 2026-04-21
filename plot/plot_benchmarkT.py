import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# DATASETS
# =========================
DATASETS = {
    "ROWWISE": "test_rowwise_p4.csv",
    "NAIVE_OPT": "test_naive_optimized_p4.csv",
    "NAIVE": "test_naive_p4.csv",
    "TILED": "test_tiled_p4.csv",
    "TRANSPOSE": "test_transpose_p4.csv",
    "TEXTURE": "test_texture_p4.csv",
}

# DATASETS = {
#     "ROWWISE": "test_rowwise_p4.csv",
#     "NAIVE_OPT": "test_naive_optimized_p4.csv",
#     "NAIVE": "test_naive_p4.csv",
#     "SMALL_K": "test_small_k_p4.csv",
# }

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

# =========================
# COLORS (FIXED)
# =========================
COLORS = ["#1A2E5A", "#FFB400", "#800080", "#228B22", "#E31A1C", "#00CED1"]

GRAY  = "#888780"
CREAM = "#F7DC6F"

# =========================
# STYLE
# =========================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})

# =========================
# LOAD
# =========================
def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["size"] = df["M"].astype(str) + "×" + df["N"].astype(str)
    df["gflops_product"] = df["gflops"]
    return df

dfs = {}
for name, path in DATASETS.items():
    try:
        dfs[name] = load(path)
    except Exception as e:
        print(f"[WARNING] Cannot load {path}: {e}")

# =========================
# SIZE ORDER (FIXED ×)
# =========================
SIZE_ORDER = [
    "512×512","1536×512","512×1024",
    "1024×1024","3072×1024","1024×2048",
    "2048×2048","6144×2048","2048×4096",
    "4096×4096","12288×4096","4096×8192", 
    "24576x8192", "8192x1638"
]

names = list(dfs.keys())

# =========================
# FIGURE 1 — GFLOPS
# =========================
fig1, axes = plt.subplots(2, 3, figsize=(16, 9))
fig1.suptitle("GFLOP/s comparison — per k", fontsize=13, fontweight="bold", y=1.01)

k_values = [3, 6, 8, 20, 32]

for ax, k in zip(axes.flat, k_values):

    series = []
    valid = []

    for name in names:
        df = dfs[name]
        s = (df[df["k"] == k]
             .groupby("size")["gflops_product"]
             .mean()
             .reindex(SIZE_ORDER))

        if s.dropna().empty:
            continue

        series.append(s)
        valid.append(name)

    if len(series) == 0:
        continue

    common = series[0].dropna().index
    for s in series[1:]:
        common = common.intersection(s.dropna().index)

    if len(common) == 0:
        continue

    idx = np.arange(len(common))
    w = 0.12

    for i, (name, s) in enumerate(zip(valid, series)):
        s = s.reindex(common)
        ax.bar(idx + i*w, s.values, width=w,
               label=name, color=COLORS[i % len(COLORS)])

    ax.set_title(f"k = {k}", fontweight="bold")
    ax.set_xticks(idx)
    ax.set_xticklabels(common, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=7)

axes.flat[-1].set_visible(False)
fig1.tight_layout()
fig1.savefig(OUT_DIR / "fig1_gflops_comparison.png", bbox_inches="tight")

# =========================
# FIGURE 2 — SCALING (FIX GRID)
# =========================
SELECTED_SIZES = [
    ("512","512"),("1536","512"),("512","1024"),
    ("1024","1024"),("3072","1024"),("1024","2048"),
    ("2048","2048"),("6144","2048"),("2048","4096"),
    ("4096","4096"),("12288","4096"),("4096","8192"), 
    ("24576","8192"), ("8192","16384")
]

# 👉 numero colonne fisso
cols = 4
rows = int(np.ceil(len(SELECTED_SIZES) / cols))

fig2, axes2 = plt.subplots(rows, cols, figsize=(20, 4 * rows))
axes2 = axes2.flatten()   # appiattisce per iterare facilmente

fig2.suptitle("Scalability vs k", fontsize=13, fontweight="bold")

for ax, (M, N) in zip(axes2, SELECTED_SIZES):
    m_val, n_val = int(M), int(N)

    for name, df in dfs.items():
        sub = df[(df["M"] == m_val) & (df["N"] == n_val)].sort_values("k")

        if sub.empty:
            continue

        ax.plot(
            sub["k"],
            sub["gflops_product"],
            marker="o",
            linewidth=2,
            label=name
        )

    ax.set_title(f"{M}×{N}", fontsize=10, fontweight="bold")
    ax.set_xlabel("k")
    ax.set_ylabel("GFLOP/s")
    ax.set_xticks([3, 6, 8, 20, 32])
    ax.legend(fontsize=6)

# 👉 nasconde eventuali subplot vuoti
for ax in axes2[len(SELECTED_SIZES):]:
    ax.set_visible(False)

fig2.tight_layout()
fig2.savefig(OUT_DIR / "fig2_scaling_vs_k.png", bbox_inches="tight")
# =========================
# FIGURE 3 — TIME BREAKDOWN (SAFE)
# =========================
fig3, axes3 = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 5))
fig3.suptitle("Time breakdown — M=4096, N=4096", fontsize=13, fontweight="bold")

if len(dfs) == 1:
    axes3 = [axes3]

for ax, (name, df) in zip(axes3, dfs.items()):

    required = {"scatter_time", "transfer_time", "product_time"}
    if not required.issubset(df.columns):
        ax.set_title(f"{name} (missing cols)")
        continue

    sub = df[(df["M"] == 4096) & (df["N"] == 4096)].sort_values("k")

    if sub.empty:
        continue

    ks = sub["k"].astype(str).values
    sc = sub["scatter_time"].values * 1000
    tr = sub["transfer_time"].values * 1000
    pr = sub["product_time"].values * 1000

    x = np.arange(len(ks))

    ax.bar(x, sc, label="scatter", color=GRAY)
    ax.bar(x, tr, bottom=sc, label="transfer", color="#17A589")
    ax.bar(x, pr, bottom=sc + tr, label="product", color=CREAM)

    ax.set_xticks(x)
    ax.set_xticklabels(["k=" + k for k in ks])
    ax.set_ylabel("ms")
    ax.set_title(name)
    ax.legend(fontsize=8)

fig3.tight_layout()
fig3.savefig(OUT_DIR / "fig3_time_breakdown.png", bbox_inches="tight")