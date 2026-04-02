"""
Benchmark comparison: MPI+CUDA texture vs transpose vs MPI+OpenMP
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

TEX_CSV = "test_mpi_openmp_p4_base.csv"
TRP_CSV = "test_texture_p4_texture.csv"
OMP_CSV = "test_transpose_p4.csv"   
OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

BLUE   = "#17A589"
YELLOW = "#F39C12"
PURPLE = "#5B2C6F"
GRAY   = "#888780"
CREAM  = "#F7DC6F"

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.color":         "#e0e0e0",
    "grid.linewidth":     0.6,
    "figure.dpi":         150,
})

def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["size"] = df["M"].astype(str) + "×" + df["N"].astype(str)
    df["gflops_product"] = (2.0 * df["M"] * df["N"] * df["k"] / df["product_time"] / 1e9)
    return df

def get_gflops_prod(df, k, size_order):
    return (df[df["k"] == k]
              .groupby("size")["gflops_product"].mean()
              .reindex(size_order)
              .dropna())

tex = load(TEX_CSV)
trp = load(TRP_CSV)
omp = load(OMP_CSV)

SIZE_ORDER = ["500×500","1500×500","500×1000",
              "1000×1000","3000×1000","1000×2000",
              "2000×2000","6000×2000","2000×4000",
              "4000×4000","12000×4000","4000×8000"]

# FIGURE 1
fig1, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
fig1.suptitle("GFLOP/s (product_time only) — per k",
              fontsize=13, fontweight="bold", y=1.01)

for ax, k in zip(axes.flat, [3, 6, 8, 20, 32]):
    t = get_gflops_prod(tex, k, SIZE_ORDER)
    r = get_gflops_prod(trp, k, SIZE_ORDER)
    o = get_gflops_prod(omp, k, SIZE_ORDER)

    common = t.index.intersection(r.index).intersection(o.index)
    if common.empty: continue
    t, r, o = t.reindex(common), r.reindex(common), o.reindex(common)

    idx = np.arange(len(common))
    w = 0.26
    ax.bar(idx - w, t.values, width=w, label="texture",    color=BLUE)
    ax.bar(idx,     r.values, width=w, label="transpose",  color=YELLOW)
    ax.bar(idx + w, o.values, width=w, label="MPI+OpenMP", color=PURPLE)
    ax.set_title(f"k = {k}", fontsize=11, fontweight="bold")
    ax.set_xticks(idx)
    ax.set_xticklabels(common, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("GFLOP/s")
    ax.legend(fontsize=8)

axes.flat[-1].set_visible(False)
fig1.tight_layout()
fig1.savefig(OUT_DIR / "fig1_gflops_product_only.png", bbox_inches="tight")

# FIGURE 2
SELECTED_SIZES = [("4000","4000"), ("12000","4000"), ("4000","8000"),
                  ("2000","2000"), ("1000","1000")]

fig2, axes2 = plt.subplots(1, len(SELECTED_SIZES), figsize=(18, 4), sharey=False)
fig2.suptitle("Scalability vs k (product_time only)", fontsize=13, fontweight="bold")

for ax, (M, N) in zip(axes2, SELECTED_SIZES):
    m_val, n_val = int(M), int(N)
    tf = tex[(tex["M"] == m_val) & (tex["N"] == n_val)].sort_values("k")
    rf = trp[(trp["M"] == m_val) & (trp["N"] == n_val)].sort_values("k")
    of = omp[(omp["M"] == m_val) & (omp["N"] == n_val)].sort_values("k")
    
    ax.plot(tf["k"], tf["gflops_product"], "o-",  color=BLUE,   label="texture",    linewidth=2)
    ax.plot(rf["k"], rf["gflops_product"], "s--", color=YELLOW, label="transpose",  linewidth=2)
    ax.plot(of["k"], of["gflops_product"], "^:",  color=PURPLE, label="MPI+OpenMP", linewidth=2)
    ax.set_title(f"M={M}, N={N}", fontsize=10, fontweight="bold")
    ax.set_xlabel("k")
    ax.set_ylabel("GFLOP/s")
    ax.set_xticks([3, 6, 8, 20, 32])
    ax.legend(fontsize=8)

fig2.tight_layout()
fig2.savefig(OUT_DIR / "fig2_scaling_k_product.png", bbox_inches="tight")

# FIGURE 3
fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle("Time breakdown — M=4000, N=4000", fontsize=13, fontweight="bold")

datasets = [(axes3[0], tex, "Texture"), (axes3[1], trp, "Transpose"), (axes3[2], omp, "MPI+OpenMP")]
for ax, df, title in datasets:
    sub = df[(df["M"] == 4000) & (df["N"] == 4000)].sort_values("k")
    if sub.empty: continue
    
    ks = sub["k"].astype(str).values
    sc = sub["scatter_time"].values  * 1000
    tr = sub["transfer_time"].values * 1000
    pr = sub["product_time"].values  * 1000
    x  = np.arange(len(ks))
    
    ax.bar(x, sc,            label="scatter",  color=GRAY)
    ax.bar(x, tr, bottom=sc, label="transfer", color=BLUE)
    ax.bar(x, pr, bottom=sc+tr, label="product", color=CREAM)
    
    ax.set_xticks(x)
    ax.set_xticklabels(["k="+k for k in ks])
    ax.set_ylabel("ms")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

fig3.tight_layout()
fig3.savefig(OUT_DIR / "fig3_time_breakdown.png", bbox_inches="tight")