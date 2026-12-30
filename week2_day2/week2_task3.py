import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split, GridSearchCV

try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    USE_XGB = False
print("Library:", "XGBoost" if USE_XGB else "scikit-learn GradientBoosting (stand-in)")

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_full, X_test, y_full, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.2, stratify=y_full, random_state=42)

rows, models = [], {}
for lr, n in [(0.3, 200), (0.1, 600), (0.03, 2000)]:
    if USE_XGB:
        m = XGBClassifier(n_estimators=n, learning_rate=lr, max_depth=3,
                          eval_metric="logloss", early_stopping_rounds=20, random_state=42)
        m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        best = m.best_iteration          # counted from 0
        acc = m.score(X_test, y_test)    # uses the best iteration
    else:
        m = GradientBoostingClassifier(n_estimators=n, learning_rate=lr, max_depth=3, random_state=42)
        m.fit(X_train, y_train)
        best, best_loss = 0, np.inf
        for i, p in enumerate(m.staged_predict_proba(X_val)):
            loss = log_loss(y_val, p)
            if loss < best_loss:
                best, best_loss = i, loss
            elif i - best >= 20:         # early stopping, patience 20
                break
        acc = (list(m.staged_predict(X_test))[best] == y_test).mean()
        m = GradientBoostingClassifier(n_estimators=best + 1, learning_rate=lr,
                                       max_depth=3, random_state=42).fit(X_train, y_train)
    rows.append({"learning_rate": lr, "best_iteration": best, "test_accuracy": round(acc, 4)})
    models[lr] = m

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv("learning_rate_table.csv", index=False)

imp = pd.Series(models[0.1].feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance (lr=0.1), top 10\n", imp.head(10).round(3).to_string())
plt.figure(figsize=(8, 5.5))
imp.head(10)[::-1].plot.barh()
plt.title("Top 10 feature importances" + (" (XGBoost)" if USE_XGB else " (sklearn GB)"))
plt.tight_layout(); plt.savefig("boosting_importance.png", dpi=150); plt.show()

# Bonus
Model = XGBClassifier if USE_XGB else GradientBoostingClassifier
grid = GridSearchCV(Model(learning_rate=0.1, random_state=42),
                    {"max_depth": [2, 3, 4, 5], "n_estimators": [50, 100, 200, 300]}, cv=5)
grid.fit(X_full, y_full)
print("\nGridSearch best:", grid.best_params_)
print(f"CV: {grid.best_score_:.4f} | test: {grid.score(X_test, y_test):.4f}")