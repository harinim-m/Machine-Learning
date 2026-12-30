import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

wine = load_wine(as_frame=True)
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

# Single tree with the best settings from Task 1
params = {"criterion": "gini", "max_depth": 3, "min_samples_leaf": 4}
tree_acc = DecisionTreeClassifier(**params, random_state=42).fit(X_train, y_train).score(X_test, y_test)

# ------ Random Forest ------
rf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42)
rf.fit(X_train, y_train)
rf_acc = rf.score(X_test, y_test)
print(f"\nSingle tree: {tree_acc:.3f} | Random forest: {rf_acc:.3f} | OOB: {rf.oob_score_:.3f}")

ns, test_accs, oobs = [10, 50, 100, 300], [], []
for n in ns:
    m = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=42).fit(X_train, y_train)
    test_accs.append(m.score(X_test, y_test))
    oobs.append(m.oob_score_)
    print(f"n={n:3d} test={test_accs[-1]:.3f} oob={oobs[-1]:.3f}")

plt.figure(figsize=(7, 4.5))
plt.plot(ns, test_accs, "o-", label="Test accuracy")
plt.plot(ns, oobs, "s--", label="OOB score")
plt.xlabel("n_estimators"); plt.ylabel("Accuracy"); plt.ylim(0.85, 1.02)
plt.title("Accuracy vs number of trees"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("rf_accuracy.png", dpi=150); plt.show()

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(8, 5))
imp.plot.barh()
plt.xlabel("Importance"); plt.title("Random Forest feature importances")
plt.tight_layout(); plt.savefig("rf_feature_importance.png", dpi=150); plt.show()
print(imp[::-1].round(3).to_string())

# ---------- Bonus: Extra Trees ----------
print("\n== Bonus ==")
et = ExtraTreesClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
print(f"test: RF={rf_acc:.3f} ET={et.score(X_test, y_test):.3f}")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
for name, m in [("Tree", DecisionTreeClassifier(**params, random_state=42)),
                ("RF", RandomForestClassifier(n_estimators=200, random_state=42)),
                ("ET", ExtraTreesClassifier(n_estimators=200, random_state=42))]:
    s = cross_val_score(m, X, y, cv=cv)
    print(f"{name}: {s.mean():.3f} +/- {s.std():.3f}")