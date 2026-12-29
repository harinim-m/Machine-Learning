# Machine Learning Tasks

## Task 1: Splits and Overfitting (task1.ipynb)
| Depth | Train accuracy | Validation accuracy |
|---|---|---|
| 1 | 0.9238 | 0.9123 |
| 3 | 0.9795 | 0.9298 |
| 5 | 0.9941 | 0.9298 |
| 10 | 1.0000 | 0.9298 |
| None | 1.0000 | 0.9298 |

Overfitting begins after depth 3.

![Depth vs accuracy](depth_vs_accuracy.png)

## Task 2: Cross-Validation and Data Leakage (task2.ipynb)
- CV mean 0.9807, std 0.0065
- Leaky score 0.9737, correct score 0.9737
