import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

wine = load_wine(as_frame=True)
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
#------Decision tree ------
print("== Gini vs Entropy ==")
for c in ["gini", "entropy"]:
    m = DecisionTreeClassifier(criterion=c, random_state=42).fit(X_train, y_train)
    print(f"{c:8s} test accuracy: {m.score(X_test, y_test):.3f}")

# Tune with cross-validation on training data only (test set stays unseen)
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {"criterion": ["gini", "entropy"],
     "max_depth": [2, 3, 4, 5, 6, None],
     "min_samples_leaf": [1, 2, 4, 6, 10]},
    cv=5)
grid.fit(X_train, y_train)
tree = grid.best_estimator_
tree_acc = tree.score(X_test, y_test)
print("\nBest params:", grid.best_params_)
print(f"CV accuracy: {grid.best_score_:.3f} | test accuracy: {tree_acc:.3f}")

plt.figure(figsize=(16, 9))
plot_tree(tree, max_depth=3, feature_names=X.columns,
          class_names=list(wine.target_names), filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree (wine)")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=150)
plt.show()
print("\n" + export_text(tree, feature_names=list(X.columns), show_weights=True))

top5 = (pd.DataFrame({"feature": X.columns, "importance": tree.feature_importances_})
        .sort_values("importance", ascending=False).head(5))
print("Top 5 features (tree)\n", top5.to_string(index=False))
top5.to_csv("top5_features_tree.csv", index=False)