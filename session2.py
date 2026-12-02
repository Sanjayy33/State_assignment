# %% Task 1: generate 120 days of kirana store sales
import numpy as np
import pandas as pd
import statistics as st
import matplotlib.pyplot as plt

np.random.seed(42)
n_days = 120

dates = pd.date_range('2025-01-01', periods=n_days, freq='D')
sales_inr = np.round(np.random.normal(12000, 2000, n_days)).astype(int)
items_sold = np.random.randint(80, 161, n_days)              # 80 to 160 inclusive
top_payment_mode = np.random.choice(['Cash', 'UPI', 'Card'], n_days)

is_festival = np.zeros(n_days, dtype=bool)
festival_idx = np.random.choice(n_days, 6, replace=False)
is_festival[festival_idx] = True
sales_inr[festival_idx] *= 3

kirana = pd.DataFrame({
    'date': dates.strftime('%Y-%m-%d'),
    'sales_inr': sales_inr,
    'items_sold': items_sold,
    'top_payment_mode': top_payment_mode,
    'is_festival': is_festival,
})
kirana.to_csv('kirana_daily.csv', index=False)
print(kirana.head())

# %% Task 2: mean, median and mode with pandas and with the statistics module
def pandas_measures(s):
    return {'mean': s.mean(), 'median': s.median(), 'mode': s.mode()[0]}

def stats_measures(values):
    # min() of multimode matches pandas' tie-breaking (smallest value)
    return {'mean': st.mean(values), 'median': st.median(values),
            'mode': min(st.multimode(values))}

rows = []
for col in ['sales_inr', 'items_sold']:
    pm = pandas_measures(kirana[col])
    sm = stats_measures(kirana[col].tolist())
    for m in ['mean', 'median', 'mode']:
        rows.append({'column': col, 'measure': m,
                     'pandas': pm[m], 'statistics': sm[m],
                     'agree': bool(np.isclose(pm[m], sm[m]))})

central_summary = pd.DataFrame(rows)
print(central_summary.to_string(index=False))
assert central_summary['agree'].all(), 'pandas and statistics disagree'

# %% Task 3: mean vs median, all days and non-festival days
all_sales = kirana['sales_inr']
non_fest = kirana.loc[~kirana['is_festival'], 'sales_inr']
assert len(non_fest) == 114

labels = ['All 120 days', '114 non-festival days']
means = [all_sales.mean(), non_fest.mean()]
medians = [all_sales.median(), non_fest.median()]

x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
bars_mean = ax.bar(x - w / 2, means, w, label='Mean')
bars_med = ax.bar(x + w / 2, medians, w, label='Median')
for bars in (bars_mean, bars_med):
    ax.bar_label(bars, labels=[f'₹{b.get_height():,.0f}' for b in bars], padding=3)
ax.set_xticks(x, labels)
ax.set_ylabel('Daily sales (₹)')
ax.set_title('Mean vs median daily sales')
ax.legend()
fig.tight_layout()
fig.savefig('mean_vs_median.png', dpi=150)
plt.show()

shift = means[0] - means[1]
print(f'Mean moved from ₹{means[0]:,.2f} to ₹{means[1]:,.2f} '
      f'when festival days were removed (change of ₹{shift:,.2f}, '
      f'{shift / means[0] * 100:.2f}%).')

# %% Task 4: best_average function and report
def best_average(series):
    # Text and boolean columns: mode
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return 'mode', series.mode()[0]
    mean_val = series.mean()
    median_val = series.median()
    # Numeric columns: median if mean and median differ by more than 5%, else mean
    if abs(mean_val - median_val) / abs(median_val) > 0.05:
        return 'median', median_val
    return 'mean', mean_val

kirana_daily = pd.read_csv('kirana_daily.csv')
report_rows = []
for col in kirana_daily.columns:
    if col == 'date':
        continue
    measure, value = best_average(kirana_daily[col])
    report_rows.append({'column': col, 'measure_used': measure, 'value': value})

best_average_report = pd.DataFrame(report_rows)
best_average_report.to_csv('best_average_report.csv', index=False)
print(best_average_report.to_string(index=False))