import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv('grid_analysis_np6_cuda.csv')


df['Grid'] = df['P'].astype(str) + 'x' + df['Q'].astype(str)


df['benchmark'] = df['benchmark'].str.replace('MPI+CUDA ', '', regex=False)


sns.set_theme(style="whitegrid")
plt.figure(figsize=(15, 8))


g = sns.catplot(
    data=df, 
    kind="bar",
    x="Grid", 
    y="gflops", 
    hue="benchmark",
    col="shape", 
    palette="viridis",
    height=5, 
    aspect=1.2,
    sharey=False 
)

g.set_axis_labels("Grid (PxQ)", "GFLOPS")
g.set_titles("Scenario: {col_name}")


for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=0)

plt.subplots_adjust(top=0.85)
g.fig.suptitle('Impact of Grid Topology', fontsize=16)

plt.savefig('grid_analysis_plot_cuda.png', dpi=300, bbox_inches='tight')
print("Plot generated: grid_analysis_plot_cuda.png")
plt.show()