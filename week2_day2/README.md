# Week 2 - Day 2: Machine Learning

## Task 1: Decision Tree (wine)

- Test accuracy: Gini 0.956, Entropy 0.911
- Best settings: criterion=gini, max_depth=3, min_samples_leaf=4 (test 0.956)
- Tree image: decision_tree.png

| Feature | Importance |
|---|---|
| color_intensity | 0.448 |
| flavanoids | 0.439 |
| proline | 0.107 |
| proanthocyanins | 0.005 |
| alcohol | 0.000 |

*First two splits*

1. If color intensity is 3.82 or less, the wine is almost certainly class_1 (46 of 48 training wines).
2. Otherwise, flavanoids of 1.58 or less means mostly class_2 (36 of 37), and above 1.58 means mostly class_0 (42 of 48).

*Gini impurity*

Gini = 1 - sum of p_i squared, where p_i is the share of class i in a node.
It is 0 when a node is pure and higher when classes are mixed.
The tree picks the split that lowers the weighted Gini of the child nodes the most.

## Task 2: Random Forest (wine)

Single tree 0.956, Random Forest 1.000, OOB score 0.970

| n_estimators | Test accuracy | OOB score |
|---|---|---|
| 10 | 0.978 | 0.917 |
| 50 | 1.000 | 0.970 |
| 100 | 1.000 | 0.970 |
| 300 | 1.000 | 0.977 |

*Bagging:* each tree trains on a random sample of rows drawn with replacement, and the forest combines their predictions. Each split also considers a random subset of features.

*Why less overfitting:* one tree can follow noise. Different trees make different mistakes, which largely cancel when combined.

*Bonus (repeated cross-validation):* single tree 0.900, Random Forest 0.977, Extra Trees 0.989. The test set has only 45 wines, so these are more reliable than the 1.000 test score.

## Task 3: XGBoost (breast cancer)

| learning_rate | best iteration | test accuracy |
|---|---|---|
| 0.3 | 32 | 0.9386 |
| 0.1 | 104 | 0.9474 |
| 0.03 | 146 | 0.9386 |

Smaller learning rates needed more trees. A rate of 0.1 gave the highest test accuracy, though the gap is only one test sample. Iterations are counted from 0.

*Gradient boosting vs random forest*

1. A forest builds trees independently; boosting builds them one after another.
2. Each boosting tree corrects the errors left by the earlier ones.
3. Forests usually use deep trees and mainly reduce variance; boosting uses shallow trees and mainly reduces bias.
4. Boosting can overfit with too many rounds, so it needs a learning rate and early stopping.

*Bonus (GridSearchCV):* max_depth=3, n_estimators=300, CV accuracy 0.978, test accuracy 0.956.

## Task 4: K-Means

- Blobs: best k = 4 by silhouette (0.807)
- Mall Customers style data (synthetic): best k = 5 (silhouette 0.692)

| Segment (income, spending) | Description |
|---|---|
| Middle, middle | Average shoppers: keep them engaged with regular offers. |
| High, low | Careful earners: win them with quality and value. |
| Low, low | Budget customers: target with discounts. |
| High, high | Premium customers: offer loyalty rewards. |
| Low, high | Keen spenders: attract with trends and deals. |