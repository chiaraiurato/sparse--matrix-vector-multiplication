import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------- CONFIG -----------------

DATASETS = {
    "ROWWISE": "test_rowwise_p4.csv",
    "NAIVE_OPT": "test_optimized_naive_p4.csv",
    "NAIVE": "test_naive_p4.csv",
    "TILED": "test_tiled_p4.csv",
    "TEXTURE": "test_texture_p4.csv",
#    "SMALL_K": "test_smallk_p4.csv", 
    "REGISTER_TILED": "test_register_tiled_p4.csv",
    "OPENMP_NAIVE": "test_openmp_p4.csv",
    "OPENMP_OPT": "test_openmp_opt_p4.csv",
    "OPENMP_REGISTER": "test_openmp_register_p4.csv"
}

OUT_DIR = Path("figures/wide_benchmark")
OUT_DIR.mkdir(exist_ok=True)

COLORS = ["#003f5c", "#ff1f5b", "#00cd6c", "#ffc61e", "#af58ba",
          "#ef7627", "#00b0f0", "#ad3a3a", "#1fcecb", "#603813"]

GRAY  = "#888780"
CREAM = "#F7DC6F"


ALLOWED_SIZES = [
    ("512","1024"),
    ("1024","2048"),
    ("2048","4096"),
    ("4096","8192"), 
    ("8192","16384")
]
SPEEDUP_SIZES = [("512","1024"), ("2048","4096"), ("8192","16384")]

SIZE_ORDER = [f"{m}×{n}" for m, n in ALLOWED_SIZES]
SELECTED_SIZES = ALLOWED_SIZES

k_values = [3, 6, 8, 20, 32, 64, 128]

# ----------------- STYLE -----------------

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

# ----------------- SAVE HELPER -----------------

def save_fig(fig, name):
    fig.savefig(OUT_DIR / name, bbox_inches="tight")
    print(f"Saved: {name}")

# ----------------- LOAD DATA -----------------

def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    df["M"] = df["M"].astype(str)
    df["N"] = df["N"].astype(str)

    # filtro dimensioni
    df = df[df[["M", "N"]].apply(tuple, axis=1).isin(ALLOWED_SIZES)]

    df["size"] = df["M"] + "×" + df["N"]

    if "gflops" in df.columns:
        df["gflops_product"] = df["gflops"]

    if "speedup" in df.columns:
        df["speedup"] = pd.to_numeric(df["speedup"], errors="coerce")

    return df

# ----------------- LOAD ALL -----------------

dfs = {}
for name, path in DATASETS.items():
    try:
        dfs[name] = load(path)
    except Exception as e:
        print(f"[WARNING] Cannot load {path}: {e}")

names = list(dfs.keys())

# ----------------- FIGURE 1 -----------------
# GFLOPS vs size per k

for k in k_values:
    fig, ax = plt.subplots(figsize=(10, 6))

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

    if not series:
        plt.close(fig)
        continue

    common = series[0].dropna().index
    for s in series[1:]:
        common = common.intersection(s.dropna().index)

    if len(common) == 0:
        plt.close(fig)
        continue

    idx = np.arange(len(common))
    w = 0.8 / len(valid)

    for i, (name, s) in enumerate(zip(valid, series)):
        ax.bar(idx + i*w,
               s.reindex(common).values,
               width=w,
               label=name,
               color=COLORS[i % len(COLORS)])

    ax.set_title(f"GFLOPS Comparison — k = {k}", fontweight="bold")
    ax.set_xticks(idx + (w * (len(valid)-1) / 2))
    ax.set_xticklabels(common, rotation=35, ha="right")
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))

    fig.tight_layout()
    save_fig(fig, f"bench_fig1_gflops_k{k}.png")
    plt.close(fig)

# ----------------- FIGURE 2 -----------------
# Speedup vs k per size

cols = 3  # Dato che sono 3, una riga da 3 è ottimale
rows = 1
ticks_to_show = [20, 32, 64, 128]
fig2, axes2 = plt.subplots(rows, cols, figsize=(15, 5))
if cols == 1: axes2 = [axes2] 

fig2.suptitle("Speedup Scalability vs k", fontweight="bold", y=1.05)

for ax, (M, N) in zip(axes2, SPEEDUP_SIZES):
    found = False

    for i, (name, df) in enumerate(dfs.items()):
        sub = df[(df["M"] == str(M)) & (df["N"] == str(N))].sort_values("k")

        if sub.empty or "speedup" not in sub.columns:
            continue

        found = True
        ax.plot(sub["k"],
                sub["speedup"],
                marker="o",
                linewidth=2,
                label=name,
                color=COLORS[i % len(COLORS)])

    ax.set_title(f"Size {M}×{N}", fontweight="bold")
    ax.set_xlabel("k")
    ax.set_ylabel("Speedup")
    ax.set_xticks(ticks_to_show)
    ax.set_xticklabels(ticks_to_show)
    ax.axhline(1.0, linestyle="--", linewidth=1, color="black", alpha=0.5)

    if found:
        ax.legend(fontsize=7, loc="best")

fig2.tight_layout()
save_fig(fig2, "bench_fig2_speedup.png")
plt.close(fig2)

# ----------------- FIGURE 3 -----------------
# Breakdown per M=N=4096

fig3, axes3 = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 5))
fig3.suptitle("Time breakdown — 4096×8192", fontweight="bold")

if len(dfs) == 1:
    axes3 = [axes3]

for name, df in dfs.items():
    fig_breakdown, ax_breakdown = plt.subplots(figsize=(8, 6))
    fig_breakdown.suptitle(f"Time breakdown — {name} 4096×8192", fontweight="bold")

    required = {"scatter_time", "transfer_time", "product_time"}
    if not required.issubset(df.columns):
        ax_breakdown.set_title(f"Missing columns: {', '.join(required)}")
        save_fig(fig_breakdown, f"time_breakdown_{name}.png")
        plt.close(fig_breakdown)
        continue

    sub = df[(df["M"] == "4096") & (df["N"] == "8192")].sort_values("k")

    if sub.empty:
        ax_breakdown.set_title(f"No data for {name}")
        save_fig(fig_breakdown, f"time_breakdown_{name}.png")
        plt.close(fig_breakdown)
        continue

    ks = sub["k"].astype(str).values
    sc = sub["scatter_time"].values * 1000
    tr = sub["transfer_time"].values * 1000
    pr = sub["product_time"].values * 1000

    x = np.arange(len(ks))

    ax_breakdown.bar(x, sc, label="distribute", color=GRAY)
    ax_breakdown.bar(x, tr, bottom=sc, label="transfer", color="#17A589")
    ax_breakdown.bar(x, pr, bottom=sc + tr, label="product", color=CREAM)

    ax_breakdown.set_xticks(x)
    ax_breakdown.set_xticklabels(["k=" + k for k in ks])
    ax_breakdown.set_ylabel("ms")
    ax_breakdown.set_xlabel("k")
    ax_breakdown.legend(fontsize=8)

    fig_breakdown.tight_layout()
    save_fig(fig_breakdown, f"time_breakdown_{name}.png")
    plt.close(fig_breakdown)


print("All figures saved in figures/")