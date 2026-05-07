import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import argparse


DATASETS = {
    "ROWWISE": "test_rowwise_p4.csv",
    "NAIVE_OPT": "test_optimized_naive_p4.csv",
    "NAIVE": "test_naive_p4.csv",
    "TILED": "test_tiled_p4.csv",
    "TEXTURE": "test_texture_p4.csv",
    "SMALL_K": "test_smallk_p4.csv", 
    "REGISTER_TILED": "test_register_tiled_p4.csv",
    "OPENMP_NAIVE": "test_openmp_p4.csv",
    "OPENMP_OPT": "test_openmp_opt_p4.csv"
}

GEOMETRIES = {
    "square": {
        "out_dir": "figures/square_benchmark",
        "allowed_sizes": [
            ("512","512"), ("1024","1024"), ("2048","2048"), ("4096","4096"), ("8192","8192")
        ],
        "breakdown_size": ("4096", "4096")
    },
    "tall": {
        "out_dir": "figures/tall_benchmark",
        "allowed_sizes": [
            ("1536","512"), ("3072","1024"), ("6144","2048"), ("12288","4096"), ("24576","8192")
        ],
        "breakdown_size": ("4096", "4096") 
                                           
    },
    "wide": {
        "out_dir": "figures/wide_benchmark",
        "allowed_sizes": [
            ("512","1024"), ("1024","2048"), ("2048","4096"), ("4096","8192"), ("8192","16384")
        ],
        "breakdown_size": ("4096", "4096")
    }
}

COLORS = ["#003f5c", "#ff1f5b", "#00cd6c", "#ffc61e", "#af58ba",
          "#ef7627", "#00b0f0", "#ad3a3a", "#1fcecb"]

GRAY  = "#888780"
CREAM = "#F7DC6F"

k_values = [3, 6, 8, 20, 32]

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


def load(path, allowed_sizes):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    df["M"] = df["M"].astype(str)
    df["N"] = df["N"].astype(str)

    df = df[df[["M", "N"]].apply(tuple, axis=1).isin(allowed_sizes)]

    df["size"] = df["M"] + "×" + df["N"]

    if "gflops" in df.columns:
        df["gflops_product"] = df["gflops"]

    if "speedup" in df.columns:
        df["speedup"] = pd.to_numeric(df["speedup"], errors="coerce")

    return df

def main():
    parser = argparse.ArgumentParser(description="Plot benchmarks for a specific geometry.")
    parser.add_argument("geometry", choices=["square", "tall", "wide"], help="The geometry to plot.")
    args = parser.parse_args()

    geo_config = GEOMETRIES[args.geometry]
    out_dir = Path(geo_config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_sizes = geo_config["allowed_sizes"]
    size_order = [f"{m}×{n}" for m, n in allowed_sizes]
    
    dfs = {}
    for name, path in DATASETS.items():
        try:
            dfs[name] = load(path, allowed_sizes)
        except Exception as e:
            print(f"[WARNING] Cannot load {path}: {e}")
            pass

    if not dfs:
        print(f"No data found for geometry: {args.geometry}")
        return

    names = list(dfs.keys())
    def save_fig(fig, name):
        fig.savefig(out_dir / name, bbox_inches="tight")
        print(f"Saved: {out_dir / name}")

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
                 .reindex(size_order))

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

        ax.set_title(f"GFLOPS Comparison ({args.geometry}) — k = {k}", fontweight="bold")
        ax.set_xticks(idx + (w * (len(valid)-1) / 2))
        ax.set_xticklabels(common, rotation=35, ha="right")
        ax.set_ylabel("GFLOP/s")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))

        fig.tight_layout()
        save_fig(fig, f"bench_fig1_gflops_k{k}.png")
        plt.close(fig)

    # ----------------- FIGURE 2 -----------------
    cols = 4
    rows = int(np.ceil(len(allowed_sizes) / cols))
    fig2, axes2 = plt.subplots(rows, cols, figsize=(20, 4 * rows))
    if rows == 1: axes2 = [axes2]
    axes2 = np.array(axes2).flatten()

    fig2.suptitle(f"Speedup Scalability vs k ({args.geometry})", fontweight="bold")

    for ax, (M, N) in zip(axes2, allowed_sizes):
        found = False
        for i, (name, df) in enumerate(dfs.items()):
            sub = df[(df["M"] == M) & (df["N"] == N)].sort_values("k")
            if sub.empty or "speedup" not in sub.columns:
                continue
            found = True
            ax.plot(sub["k"], sub["speedup"], marker="o", linewidth=2, label=name, color=COLORS[i % len(COLORS)])

        ax.set_title(f"{M}×{N}", fontweight="bold")
        ax.set_xlabel("k")
        ax.set_ylabel("Speedup")
        ax.set_xticks(k_values)
        ax.axhline(1.0, linestyle="--", linewidth=1)
        if found:
            ax.legend(fontsize=7)

    for ax in axes2[len(allowed_sizes):]:
        ax.set_visible(False)

    fig2.tight_layout()
    save_fig(fig2, "bench_fig2_speedup.png")
    plt.close(fig2)

    # ----------------- FIGURE 3 -----------------
    breakdown_M, breakdown_N = geo_config["breakdown_size"]
    exists = False
    for df in dfs.values():
        if not df[(df["M"] == breakdown_M) & (df["N"] == breakdown_N)].empty:
            exists = True
            break
    
    if not exists:
        breakdown_M, breakdown_N = allowed_sizes[min(3, len(allowed_sizes)-1)]

    fig3, axes3 = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 5))
    fig3.suptitle(f"Time breakdown — {breakdown_M}×{breakdown_N}", fontweight="bold")
    if len(dfs) == 1: axes3 = [axes3]

    for ax, (name, df) in zip(axes3, dfs.items()):
        required = {"scatter_time", "transfer_time", "product_time"}
        if not required.issubset(df.columns):
            ax.set_title(f"{name} (missing cols)")
            continue

        sub = df[(df["M"] == breakdown_M) & (df["N"] == breakdown_N)].sort_values("k")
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
        ax.legend(fontsize=7)

    fig3.tight_layout()
    save_fig(fig3, f"bench_M={breakdown_M}_N={breakdown_N}_time_breakdown.png")
    plt.close(fig3)

if __name__ == "__main__":
    main()
