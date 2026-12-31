import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Synthetic data (same as Task 3)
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

def add_features(data):
    d = data.copy()
    signup = pd.to_datetime(d['signup_date'])
    last = pd.to_datetime(d['last_purchase_date'])
    d['signup_year'] = signup.dt.year
    d['signup_month'] = signup.dt.month
    d['signup_weekday'] = signup.dt.weekday
    d['days_since_last_purchase'] = (pd.Timestamp('2026-12-31') - last).dt.days
    d['spend_per_visit'] = d['total_spend'] / d['visits']
    d['log_total_spend'] = np.log1p(d['total_spend'])
    return d.drop(columns=['signup_date', 'last_purchase_date'])

num_cols = ['visits', 'signup_year', 'signup_month', 'signup_weekday',
            'days_since_last_purchase', 'spend_per_visit', 'log_total_spend']
cat_cols = ['city', 'plan']

def build(poly=False):
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if poly:
        steps.append(('poly', PolynomialFeatures(degree=2, include_bias=False)))
    steps.append(('scaler', StandardScaler()))
    prep = ColumnTransformer([
        ('num', Pipeline(steps), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)])
    return Pipeline([('features', FunctionTransformer(add_features)),
                     ('prep', prep),
                     ('model', LogisticRegression(max_iter=5000))])

X = df.drop(columns='churned')
y = df['churned']

# No leakage: each fold fits imputers, scaler and encoder on its training part only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pipe = build()
scores = cross_val_score(pipe, X, y, cv=cv)
print(f"Pipeline CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

# Predict 3 new raw rows
pipe.fit(X, y)
new_rows = pd.DataFrame({
    'signup_date': ['2024-03-15', '2023-07-01', '2025-01-20'],
    'last_purchase_date': ['2026-12-20', '2026-02-10', '2026-11-05'],
    'total_spend': [5200.0, 900.0, np.nan],
    'visits': [18, 4, 11],
    'city': ['Chennai', 'Delhi', 'Pune'],
    'plan': ['Premium', 'Basic', 'Basic']})
print("Predictions for new rows:", pipe.predict(new_rows))

# Save and load
joblib.dump(pipe, 'churn_pipeline.joblib')
loaded = joblib.load('churn_pipeline.joblib')
print("Loaded predictions:", loaded.predict(new_rows))

# Bonus
poly_scores = cross_val_score(build(poly=True), X, y, cv=cv)
print(f"With polynomial: {poly_scores.mean():.3f} +/- {poly_scores.std():.3f}")