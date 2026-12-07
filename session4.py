import numpy as np
import pandas as pd
from scipy.stats import skew

skew_table = pd.DataFrame(index=df.select_dtypes(include='number').columns)

skew_table['Mean'] = df.select_dtypes(include='number').mean()
skew_table['Median'] = df.select_dtypes(include='number').median()

# Pandas skewness
skew_table['Pandas Skew'] = df.select_dtypes(include='number').skew()

# SciPy skewness with bias correction
skew_table['Scipy Skew'] = df.select_dtypes(include='number').apply(
    lambda x: skew(x.dropna(), bias=False)
)

# Shape label
def classify_skew(value):
    if value > 0.5:
        return 'Right skewed'
    elif value < -0.5:
        return 'Left skewed'
    else:
        return 'Symmetrical'

skew_table['Shape'] = skew_table['Pandas Skew'].apply(classify_skew)

skew_table


import matplotlib.pyplot as plt
import seaborn as sns

# Select numeric columns
numeric_cols = df.select_dtypes(include='number').columns

# Create 3 side-by-side charts
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col in zip(axes, numeric_cols[:3]):

    # Histogram with KDE
    sns.histplot(
        data=df,
        x=col,
        kde=True,
        ax=ax
    )

    # Calculate mean and median
    mean_value = df[col].mean()
    median_value = df[col].median()

    # Mean: solid vertical line
    ax.axvline(
        mean_value,
        color='red',
        linestyle='-',
        label=f'Mean: {mean_value:.2f}'
    )

    # Median: dashed vertical line
    ax.axvline(
        median_value,
        color='green',
        linestyle='--',
        label=f'Median: {median_value:.2f}'
    )

    # Get skewness from skew_table
    skew_value = skew_table.loc[col, 'Pandas Skew']

    # Chart title
    ax.set_title(f'{col}\nSkewness: {skew_value:.3f}')

    ax.legend()

plt.tight_layout()

# Save before displaying
plt.savefig('skew_shapes.png', dpi=300, bbox_inches='tight')

plt.show()

columns = ['electricity_units', 'electricity_log']

skew_fix_report = pd.DataFrame({
    'Skewness': df[columns].skew(),
    'Mean-Median Gap': df[columns].mean() - df[columns].median()
})

print(skew_fix_report)

# Save report
skew_fix_report.to_csv('skew_fix_report.csv')

log_skewness = df['electricity_log'].skew()

print("Electricity log skewness:", log_skewness)

assert abs(log_skewness) < 0.5, \
    "Log transformation did not reduce skewness below 0.5"

print("Log transformation passed!")
