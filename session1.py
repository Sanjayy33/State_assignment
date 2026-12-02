import numpy as np
import pandas as pd

# ---------- Task 4: generate registrations ----------
np.random.seed(42)
N = 400
branches = ['CSE', 'ECE', 'ME', 'CE', 'EEE']
event_types = ['Dance', 'Coding', 'Quiz', 'Music', 'Robotics']
ticket_types = ['Free', 'Standard', 'VIP']
price_per_ticket = {'Free': 0, 'Standard': 200, 'VIP': 500}

student_id = [f'STU{i:04d}' for i in range(1, N + 1)]
branch = np.random.choice(branches, N)
year = np.random.randint(1, 5, N)                      # 1 to 4
event_type = np.random.choice(event_types, N)
ticket_type = np.random.choice(ticket_types, N)
tickets_bought = np.random.randint(1, 7, N)            # 1 to 6
amount_paid_inr = np.array([price_per_ticket[t] for t in ticket_type]) * tickets_bought
feedback_score = np.random.randint(1, 6, N)            # 1 to 5

df = pd.DataFrame({
    'student_id': student_id,
    'branch': branch,
    'year': year,
    'event_type': event_type,
    'ticket_type': ticket_type,
    'tickets_bought': tickets_bought,
    'amount_paid_inr': amount_paid_inr,
    'feedback_score': feedback_score,
})
df.to_csv('fest_registrations.csv', index=False)

# ---------- Task 1: variable_types ----------
data_type = {
    'student_id': 'Categorical-Nominal',
    'branch': 'Categorical-Nominal',
    'year': 'Numerical-Discrete',
    'event_type': 'Categorical-Nominal',
    'ticket_type': 'Categorical-Ordinal',      # Free < Standard < VIP
    'tickets_bought': 'Numerical-Discrete',
    'amount_paid_inr': 'Numerical-Discrete',   # whole-rupee multiples of 200 or 500
    'feedback_score': 'Categorical-Ordinal',   # 1 to 5 ordered scale
}

rows = []
for col in df.columns:
    examples = df[col].drop_duplicates().head(3).tolist()
    rows.append({'column': col, 'data_type': data_type[col],
                 'example_1': examples[0], 'example_2': examples[1], 'example_3': examples[2]})
variable_types = pd.DataFrame(rows)

# Check: every column marked numerical must be numeric
numeric_cols = set(df.select_dtypes(include='number').columns)
marked_numerical = set(variable_types.loc[variable_types['data_type'].str.startswith('Numerical'), 'column'])
assert marked_numerical <= numeric_cols, f'Not numeric: {marked_numerical - numeric_cols}'
print(variable_types.to_string(index=False))

# ---------- Task 2: event_summary ----------
event_summary = (
    df.groupby('event_type')
      .agg(registrations=('student_id', 'count'),
           total_revenue_inr=('amount_paid_inr', 'sum'),
           avg_tickets_bought=('tickets_bought', 'mean'),
           avg_feedback_score=('feedback_score', 'mean'))
      .reset_index()
      .sort_values('total_revenue_inr', ascending=False)
      .reset_index(drop=True)
)
event_summary[['avg_tickets_bought', 'avg_feedback_score']] = (
    event_summary[['avg_tickets_bought', 'avg_feedback_score']].round(2))
event_summary['promote_first'] = False
event_summary.loc[event_summary['total_revenue_inr'].idxmax(), 'promote_first'] = True
event_summary.to_csv('event_summary.csv', index=False)
print(event_summary.to_string(index=False))

# ---------- Task 3: ML-ready matrix (no scikit-learn) ----------
ticket_code = {'Free': 0, 'Standard': 1, 'VIP': 2}
branch_code = {b: i for i, b in enumerate(sorted(df['branch'].unique()))}

X = np.column_stack([
    df['year'].to_numpy(dtype=float),
    df['tickets_bought'].to_numpy(dtype=float),
    df['amount_paid_inr'].to_numpy(dtype=float),
    df['ticket_type'].map(ticket_code).to_numpy(dtype=float),
    df['branch'].map(branch_code).to_numpy(dtype=float),
]).astype(np.float64)
y = (df['feedback_score'] >= 4).astype(int).to_numpy()

assert X.shape == (400, 5)
np.savez('fest_ml_ready.npz', X=X, y=y)
print('X', X.shape, X.dtype, '| y', y.shape, '| positives:', int(y.sum()))