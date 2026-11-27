# credit-card-fraud-detection
# Credit Card Fraud Detection using Machine Learning

Predicts whether a credit card transaction is fraud or normal, so a bank's fraud team can block or review risky transactions early.

## Dataset
Kaggle: Credit Card Fraud Detection (mlg-ulb/creditcardfraud)
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- 284,807 transactions, 283,726 after removing 1,081 duplicates
- Only 473 are fraud (about 0.17%), so the data is highly imbalanced
- Features: Time, Amount, and V1 to V28 (anonymized with PCA)
- The data file is not included here because it is too large. Download it from Kaggle.

## Method
1. Data check and duplicate removal
2. EDA (class balance, Amount, correlation, boxplots)
3. 80/20 train/test split (random_state=42) and a baseline model
4. Pipelines with scaling inside (no data leakage)
5. 3-fold cross-validation of Logistic Regression, Random Forest and XGBoost
6. Test-set evaluation, threshold tuning and error analysis

## Results (cross-validation)
| Model | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.755 | 0.921 | 0.060 | 0.112 |
| XGBoost | 0.843 | 0.820 | 0.890 | 0.853 |
| Random Forest | 0.822 | 0.791 | 0.867 | 0.826 |

Chosen model: XGBoost. On the test set it caught 75 of 95 frauds (recall 0.79) with 10 false alarms (precision 0.88). The baseline caught none.

## Limitations
- Very few fraud examples
- Anonymized features, so their real meaning is unknown
- Data is from 2013

## How to run
1. Open the notebook in Google Colab.
2. Add your own Kaggle API token (Colab Secrets or the hidden box).
3. Runtime, then Restart session and run all.

## Author
 Yagome Hina
