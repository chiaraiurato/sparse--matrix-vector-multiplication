import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('grid_analysis_np6_omp.csv')

# Calcola mb e nb locali e il loro rapporto
df['mb'] = df['M'] / df['P']
df['nb'] = df['N'] / df['Q']
df['mb_nb_ratio'] = (df['mb'] / df['nb']).round(2)
df['ratio_label'] = 'mb/nb=' + df['mb_nb_ratio'].astype(str) + '\n(' + df['P'].astype(str) + 'x' + df['Q'].astype(str) + ')'

df['benchmark'] = df['benchmark'].str.replace('MPI+OpenMP ', '', regex=False)

sns.set_theme(style="whitegrid")

g = sns.catplot(
    data=df,
    kind="bar",
    x="ratio_label",
    y="gflops",
    hue="benchmark",
    col="shape",
    palette="viridis",
    height=5,
    aspect=1.2,
    sharey=False,
    order=df.sort_values('mb_nb_ratio')['ratio_label'].unique()
)

g.set_axis_labels("mb/nb locale (griglia PxQ)", "GFLOPS")
g.set_titles("Scenario: {col_name}")

for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=0)

plt.subplots_adjust(top=0.85)
g.fig.suptitle('Impact of mb/nb locale sulle implementazioni OpenMP', fontsize=16)
plt.savefig('grid_analysis_ratio_omp.png', dpi=300, bbox_inches='tight')
print("Plot generated: grid_analysis_ratio_omp.png")
plt.show()