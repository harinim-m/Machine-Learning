import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# age and income after imputing (from Task 1)
data = pd.DataFrame({'age': [25, 35, 40, 35, 35],
                     'income': [30000, 45000, 48500, 80000, 52000]})

std = StandardScaler().fit_transform(data)
print("Mean:", std.mean(axis=0).round(6), "Std:", std.std(axis=0).round(6))

mm = MinMaxScaler().fit_transform(data)
print("Min:", mm.min(axis=0), "Max:", mm.max(axis=0))

# Split first, then fit the scaler on training data only
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

for name, model in [('KNN', KNeighborsClassifier()),
                    ('Decision tree', DecisionTreeClassifier(random_state=42))]:
    raw = model.fit(X_train, y_train).score(X_test, y_test)
    scaled = model.fit(X_train_s, y_train).score(X_test_s, y_test)
    print(f"{name}: without scaling {raw:.4f} | with scaling {scaled:.4f}")

# KNN uses distances, so large features dominate without scaling.
# A tree splits one feature at a time by threshold; scaling keeps the order.

# Bonus: outliers
x = np.array([[10], [12], [14], [16], [18], [20], [1000]], dtype=float)
comp = pd.DataFrame({'original': x.ravel()})
for name, s in [('standard', StandardScaler()), ('minmax', MinMaxScaler()),
                ('robust', RobustScaler())]:
    comp[name] = s.fit_transform(x).ravel()
print(comp.round(3).to_string(index=False))
# RobustScaler uses median and IQR, so normal values stay well spread.