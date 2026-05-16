import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------- CONFIG -----------------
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

GEOMETRIES = {
    "WIDE": [("512","1024"), ("1024","2048"), ("2048","4096"), ("4096","8192"), ("8192","16384")],
    "TALL": [("1536","512"), ("3072","1024"), ("6144","2048"), ("12288","4096"), ("24576","8192")],
    "SQUARE": [("512","512"), ("1024","1024"), ("2048","2048"), ("4096","4096"), ("8192","8192")]
}

OUT_DIR = Path("figures/geometry_comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GEO_COLORS = {
    "TALL": "#00b0f0",   
    "SQUARE":  "#1fcecb",  
    "WIDE": "#00cd6c"     
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})

# ----------------- LOAD & AGGREGATE DATA -----------------
all_data = []

for kernel_name, path in DATASETS.items():
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        df["M"] = df["M"].astype(str)
        df["N"] = df["N"].astype(str)
        
        if "gflops" in df.columns:
            df["gflops_product"] = df["gflops"]
            
        def detect_geometry(row):
            pair = (row["M"], row["N"])
            for geo_name, sizes in GEOMETRIES.items():
                if pair in sizes:
                    return geo_name
            return "UNKNOWN"

        df["geometry"] = df.apply(detect_geometry, axis=1)
        df = df[df["geometry"] != "UNKNOWN"]
        df["kernel"] = kernel_name
        
        all_data.append(df[["kernel", "geometry", "k", "gflops_product"]])
    except Exception as e:
        print(f"[WARNING] Impossibile caricare {path}: {e}")

master_df = pd.concat(all_data, ignore_index=True)

# ----------------- PLOT -----------------

k_to_analyze = [32, 64]

for target_k in k_to_analyze:
    sub_df = master_df[master_df["k"] == target_k]
    
    grouped = sub_df.groupby(["kernel", "geometry"])["gflops_product"].mean().unstack()
    
    geo_order = ["TALL", "SQUARE", "WIDE"]
    grouped = grouped.reindex(columns=geo_order).dropna(how="all")
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    kernels = grouped.index
    x = np.arange(len(kernels))
    width = 0.25 

    for i, geo in enumerate(geo_order):
        ax.bar(x + i * width, 
               grouped[geo], 
               width, 
               label=geo, 
               color=GEO_COLORS[geo],
               edgecolor='#4d4d4d', 
               linewidth=0.5)
        

    ax.set_title(f"Impatto della Geometria della Matrice sui Kernel (GFLOPS Medi con k={target_k})", 
                 fontweight="bold", fontsize=14, pad=15)
    ax.set_ylabel("GFLOPs", fontsize=12)
    ax.set_xlabel("Kernel", fontsize=12)
    

    ax.set_xticks(x + width)
    ax.set_xticklabels(kernels, rotation=45, ha="right", fontweight="bold")
    
    ax.legend(title="Formato Matrice", fontsize=10, title_fontsize=11, loc="upper right")
    
    print("\n" + "="*50)
    print(f" GFLOPS Medi (k={target_k})")
    print("="*50)
    print(grouped.round(2))
    
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"geometry_impact_k{target_k}.png", bbox_inches="tight")
    plt.close(fig)

print(f"\nGrafici di confronto salvati in '{OUT_DIR}/'")