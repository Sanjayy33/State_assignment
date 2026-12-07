import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Simple random sample
simple_sample = df.sample(n=500, random_state=42)

# 2. Systematic sample: random starting position, then every 20th row
np.random.seed(42)

start = np.random.randint(0, 20)

systematic_sample = df.iloc[start::20].head(500)

# 3. Stratified sample by circle
stratified_sample = (
    df.groupby('circle', group_keys=False)
      .sample(frac=0.05, random_state=42)
)

def calculate_metrics(data, sample_name):

    result = {
        'Sample': sample_name,
        'Mean Recharge': data['recharge'].mean(),
        'Churn Rate (%)': data['churn'].mean() * 100
    }

    # Calculate each circle's share
    circle_share = data['circle'].value_counts(normalize=True) * 100

    for circle, share in circle_share.items():
        result[f'{circle} Share (%)'] = share

    return result

sample_comparison = pd.DataFrame([
    calculate_metrics(df, 'Population'),
    calculate_metrics(simple_sample, 'Simple Random'),
    calculate_metrics(systematic_sample, 'Systematic'),
    calculate_metrics(stratified_sample, 'Stratified')
])

sample_comparison = sample_comparison.set_index('Sample')

sample_comparison = sample_comparison.fillna(0).round(2)

sample_comparison

# Set random seed
np.random.seed(42)

# Population mean
pop_mean = df['recharge'].mean()

# Select top 20% recharge users
top_20 = df[df['recharge'] >= df['recharge'].quantile(0.80)]

# Store repeated sample means
random_means = []
biased_means = []

# Repeat sampling 200 times
for i in range(200):

    # Random sample of 500 users from full population
    random_sample = df.sample(n=500)

    random_means.append(random_sample['recharge'].mean())

    # Sample 500 users only from top 20%
    biased_sample = top_20.sample(n=500)

    biased_means.append(biased_sample['recharge'].mean())


# Create side-by-side histograms
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Random sampling histogram
sns.histplot(random_means, kde=True, ax=axes[0])

axes[0].axvline(
    pop_mean,
    color='red',
    linestyle='--',
    label=f'Population Mean: {pop_mean:.2f}'
)

axes[0].set_title('200 Random Samples')
axes[0].set_xlabel('Mean Recharge')
axes[0].legend()


# Biased sampling histogram
sns.histplot(biased_means, kde=True, ax=axes[1])

axes[1].axvline(
    pop_mean,
    color='red',
    linestyle='--',
    label=f'Population Mean: {pop_mean:.2f}'
)

axes[1].set_title('200 Samples from Top 20%')
axes[1].set_xlabel('Mean Recharge')
axes[1].legend()


plt.tight_layout()

# Save figure before showing
plt.savefig('sampling_bias.png', dpi=300, bbox_inches='tight')

plt.show()
