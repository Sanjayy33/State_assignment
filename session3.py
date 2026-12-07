import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.DataFrame({
    'Branch': ['A', 'A', 'A', 'B', 'B', 'B'],
    'Sales': [100, 200, 300, 150, 250, 350]
})

def my_variance(values, sample=True):
    n = len(values)

    mean = sum(values) / n

    squared_diff = [(x - mean)**2 for x in values]

    denominator = n - 1 if sample else n

    return sum(squared_diff) / denominator


def my_std(values, sample=True):
    return np.sqrt(my_variance(values, sample))


plt.figure(figsize=(12, 6))

ax = plt.gca()

branches = df['Branch'].unique()

colors = sns.color_palette("Set1", len(branches))

for branch, color in zip(branches, colors):

    branch_data = df[df['Branch'] == branch]['delivery_minutes']

    # Calculate mean and standard deviation
    mean = branch_data.mean()
    std = branch_data.std()

    low = mean - std
    high = mean + std

    # Histogram with KDE
    sns.histplot(
        branch_data,
        kde=True,
        stat='density',
        alpha=0.3,
        color=color,
        label=f'{branch} Delivery'
    )

    # Mean - 1 Standard Deviation
    ax.axvline(
        low,
        color=color,
        linestyle='--',
        linewidth=2,
        label=f'{branch} Low Deviation ({low:.2f})'
    )

    # Mean + 1 Standard Deviation
    ax.axvline(
        high,
        color=color,
        linestyle=':',
        linewidth=2,
        label=f'{branch} High Deviation ({high:.2f})'
    )

# Title and labels
plt.title('Delivery Time Distribution: Branch Comparison', fontsize=15)

plt.xlabel('Delivery Minutes')
plt.ylabel('Density')

plt.legend(title='Branch Spread')
plt.tight_layout()

# Save figure
plt.savefig('branch_spread.png', dpi=300, bbox_inches='tight')

plt.show()


def spread_report(df, group_col, value_col):

    def calculate_spread(group):

        mean = group[value_col].mean()
        std = group[value_col].std()

        cv = (std / mean) * 100

        above_45 = (group[value_col] > 45).mean() * 100

        label = 'Consistent' if cv < 15 else 'Unpredictable'

        return pd.Series({
            'Mean': mean,
            'Standard Deviation': std,
            'CV (%)': cv,
            'Orders Above 45 (%)': above_45,
            'Consistency': label
        })

    report = (
        df.groupby(group_col)
          .apply(calculate_spread, include_groups=False)
          .reset_index()
    )

    return report

df = pd.read_csv('tiffin_delivery.csv')

report = spread_report(
    df,
    group_col='branch',
    value_col='delivery_minutes'
)

print(report)
