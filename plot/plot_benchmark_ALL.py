import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATASETS = {
    "ROWWISE": "test_rowwise_p4.csv",
    "NAIVE_OPT": "test_optimized_naive_p4.csv",
    "NAIVE": "test_naive_p4.csv",
    "TILED": "test_tiled_p4.csv",
    "TEXTURE": "test_texture_p4.csv",
    "SMALL_K": "test_smallk_p4.csv", 
    "REGISTER_TILED": "test_register_tiled_p4.csv",
    "OPENMP_NAIVE": "test_openmp_p4.csv",
    "OPENMP_OPT": "test_openmp_opt_p4.csv",
    "OPENMP_REGISTER": "test_openmp_register_p4.csv"
}

OUT_DIR = Path("figures/all")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = ["#003f5c", "#ff1f5b", "#00cd6c", "#ffc61e", "#af58ba", "#ef7627", "#00b0f0", "#ad3a3a", "#1fcecb", "#603813"]
GRAY  = "#888780"
CREAM = "#F7DC6F"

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

def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["size"] = df["M"].astype(str) + "×" + df["N"].astype(str)
    if "gflops" in df.columns:
        df["gflops_product"] = df["gflops"]
    if "speedup" in df.columns:
        df["speedup"] = pd.to_numeric(df["speedup"], errors='coerce')
    return df

dfs = {}
for name, path in DATASETS.items():
    try:
        dfs[name] = load(path)
    except Exception as e:
        print(f"[WARNING] Cannot load {path}: {e}")

SIZE_ORDER = [
    "512×512","1536×512","512×1024",
    "1024×1024","3072×1024","1024×2048",
    "2048×2048","6144×2048","2048×4096",
    "4096×4096","12288×4096","4096×8192", 
    "8192×8192", "24576×8192", "8192×16384"
]

names = list(dfs.keys())
k_values = [3, 6, 8, 20, 32]



# ----------------- FIGURE 1 -----------------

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

    if len(series) == 0:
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
        s_plot = s.reindex(common)
        ax.bar(idx + i*w, s_plot.values, width=w,
               label=name, color=COLORS[i % len(COLORS)])

    ax.set_title(f"Performance Comparison — k = {k}", fontsize=14, fontweight="bold")
    ax.set_xticks(idx + (w * (len(valid)-1) / 2)) 
    ax.set_xticklabels(common, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1, 1)) 
    
    ax.set_axisbelow(True) 
    
    plt.tight_layout()
    
    filename = f"fig1_gflops_k{k}.png"
    fig.savefig(OUT_DIR / filename, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.close(fig)

# ----------------- FIGURE 2 -----------------
SELECTED_SIZES = [
    ("512","512"),("1536","512"),("512","1024"),
    ("1024","1024"),("3072","1024"),("1024","2048"),
    ("2048","2048"),("6144","2048"),("2048","4096"),
    ("4096","4096"),("12288","4096"),("4096","8192"), 
    ("24576","8192"), ("8192","16384")
]


cols = 4
rows = int(np.ceil(len(SELECTED_SIZES) / cols))

rows_s = int(np.ceil(len(SELECTED_SIZES) / cols))
fig5, axes5 = plt.subplots(rows_s, cols, figsize=(20, 4 * rows_s))
axes5 = axes5.flatten()

fig5.suptitle("Speedup Scalability vs k", fontsize=14, fontweight="bold")

for ax, (M, N) in zip(axes5, SELECTED_SIZES):
    m_val, n_val = int(M), int(N)
    found_data = False

    for i, (name, df) in enumerate(dfs.items()):
        sub = df[(df["M"] == m_val) & (df["N"] == n_val)].sort_values("k")
        
        if sub.empty or "speedup" not in sub.columns:
            continue
        
        found_data = True
        ax.plot(
            sub["k"],
            sub["speedup"],
            marker="o",
            markersize=6,
            linewidth=2,
            label=name,
            color=COLORS[i % len(COLORS)]
        )

    ax.set_title(f"Size: {M}×{N}", fontsize=11, fontweight="bold")
    ax.set_xlabel("k")
    ax.set_ylabel("Speedup (x)")
    ax.set_xticks([3, 6, 8, 20, 32])
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1, alpha=0.6)
    
    if found_data:
        ax.legend(fontsize=7, loc="best")

for ax in axes5[len(SELECTED_SIZES):]:
    ax.set_visible(False)

fig5.tight_layout(rect=[0, 0.03, 1, 0.95])
fig5.savefig(OUT_DIR / "fig2_speedup_lineplot.png", bbox_inches="tight")


# ----------------- FIGURE 3 -----------------
fig3, axes3 = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 5))
fig3.suptitle("Time breakdown — 4096×4096", fontweight="bold")

if len(dfs) == 1:
    axes3 = [axes3]

for ax, (name, df) in zip(axes3, dfs.items()):

    required = {"distribute_time", "transfer_time", "product_time"}
    if not required.issubset(df.columns):
        ax.set_title(f"{name} (missing cols)")
        continue

    sub = df[(df["M"] == "4096") & (df["N"] == "4096")].sort_values("k")

    if sub.empty:
        continue

    ks = sub["k"].astype(str).values
    sc = sub["distribute_time"].values * 1000
    tr = sub["transfer_time"].values * 1000
    pr = sub["product_time"].values * 1000

    x = np.arange(len(ks))

    ax.bar(x, sc, label="distribute", color=GRAY)
    ax.bar(x, tr, bottom=sc, label="transfer", color="#17A589")
    ax.bar(x, pr, bottom=sc + tr, label="product", color=CREAM)

    ax.set_xticks(x)
    ax.set_xticklabels(["k=" + k for k in ks])
    ax.set_ylabel("ms")
    ax.set_title(name)
    ax.legend(fontsize=7)

fig3.tight_layout()
save_fig(fig3, "bench_M=4096_N=4096_time_breakdown.png")
plt.close(fig3)


for name, df in dfs.items():
    fig_breakdown, ax_breakdown = plt.subplots(figsize=(8, 6))
    fig_breakdown.suptitle(f"Time breakdown — {name} 4096×4096", fontweight="bold")

    required = {"scatter_time", "transfer_time", "product_time"}
    if not required.issubset(df.columns):
        ax_breakdown.set_title(f"Missing columns: {', '.join(required)}")
        save_fig(fig_breakdown, f"time_breakdown_{name}.png")
        plt.close(fig_breakdown)
        continue

    sub = df[(df["M"] == "4096") & (df["N"] == "4096")].sort_values("k")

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

print(f"All figures saved in {OUT_DIR}")