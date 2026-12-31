import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Synthetic data for 200 customers
rng = np.random.default_rng(42)
n = 200
ref_date = pd.Timestamp('2026-12-31')

signup = pd.Timestamp('2023-01-01') + pd.to_timedelta(rng.integers(0, 1000, n), unit='D')
last = ref_date - pd.to_timedelta(rng.integers(1, 365, n), unit='D')
visits = rng.poisson(12, n) + 1
total_spend = np.round(rng.lognormal(8, 1, n), 2)

days = (ref_date - last).days.to_numpy()
p = 1 / (1 + np.exp(-(0.025 * (days - 180) - 0.20 * (visits - 13))))

df = pd.DataFrame({
    'signup_date': signup, 'last_purchase_date': last,
    'total_spend': total_spend, 'visits': visits,
    'city': rng.choice(['Chennai', 'Mumbai', 'Delhi'], n),
    'plan': rng.choice(['Basic', 'Premium'], n),
    'churned': rng.binomial(1, p)})

for col in ['total_spend', 'visits', 'city']:
    df.loc[rng.choice(n, 10, replace=False), col] = np.nan

# New features
df['signup_year'] = df['signup_date'].dt.year
df['signup_month'] = df['signup_date'].dt.month
df['signup_weekday'] = df['signup_date'].dt.weekday   # Monday = 0
df['days_since_last_purchase'] = (ref_date - df['last_purchase_date']).dt.days
df['spend_per_visit'] = df['total_spend'] / df['visits']
df['log_total_spend'] = np.log1p(df['total_spend'])
print(df.head().to_string())

# Correlation with churned
new = ['signup_year', 'signup_month', 'signup_weekday',
       'days_since_last_purchase', 'spend_per_visit', 'log_total_spend']
corr = df[new + ['churned']].corr()['churned'].drop('churned')
print(corr.sort_values(key=abs, ascending=False).round(3))

# days_since_last_purchase is the most useful: strongest correlation with churn.
# Customers who have not bought for a long time are more likely to have left.
# The other features are weak (data is synthetic, so this is by design).

# Before / after histograms
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(df['total_spend'].dropna(), bins=30, edgecolor='black')
ax[0].set_title('total_spend (before)')
ax[1].hist(df['log_total_spend'].dropna(), bins=30, edgecolor='black')
ax[1].set_title('log1p(total_spend) (after)')
plt.tight_layout()
plt.savefig('day3_task3_histograms.png')
plt.show()