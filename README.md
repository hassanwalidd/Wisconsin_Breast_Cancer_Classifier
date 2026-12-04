# Breast Cancer Classifier 

I built this to predict whether a breast tumor is malignant or benign from measurements of cell nuclei. I used it to practice a full classification workflow on a small dataset, and to make sure I avoided data leakage.

## Data

The Wisconsin Breast Cancer (Diagnostic) dataset: 569 records, 30 numeric features, and a diagnosis column (357 benign, 212 malignant). It's available on Kaggle. Put it in the project folder as data.csv.

## What I did

1. Dropped the id column and the empty Unnamed: 32 column, and checked for missing values and duplicates (none found).
2. Encoded the diagnosis (B = 0, M = 1).
3. Split the data 80/20 with a stratified split (random_state=42).
4. Fit StandardScaler on the training set only, then applied it to the test set.
5. Applied SMOTE to the training set only, so the test set stays untouched.
6. Trained four models: Logistic Regression, SVM (RBF kernel), Random Forest and Decision Tree (both with max_depth=15).
7. Evaluated each model on the test set with accuracy, precision, recall, F1 and ROC-AUC. AUC is computed from predicted probabilities, not hard labels.
8. Repeated the comparison with 5-fold stratified cross-validation on all 569 records, to check that the results don't depend on one lucky split. The scaler and SMOTE are inside a pipeline, so they are refit on the training part of every fold and never see the validation fold.
9. Compared recall with and without SMOTE inside the same cross-validation.

## Results on the test set (114 samples)

Both results tables use the same column order and are sorted by recall, best first.

| Model | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| SVM | 95.24 | 97.56 | 96.39 | 99.57 | 97.37 |
| Logistic Regression | 95.24 | 97.56 | 96.39 | 99.27 | 97.37 |
| Random Forest | 92.86 | 97.50 | 95.12 | 99.74 | 96.49 |
| Decision Tree | 90.48 | 86.36 | 88.37 | 91.07 | 91.23 |

Logistic Regression and SVM did best on accuracy, recall and F1. Random Forest had the highest AUC on this split but lower recall than SVM and Logistic Regression. The Decision Tree was clearly the weakest.

## Results with 5-fold cross-validation (mean +/- std, %)

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| SVM | 96.25 +/- 3.16 | 97.21 +/- 2.28 | 96.69 +/- 2.04 | 99.50 +/- 0.50 |
| Logistic Regression | 95.77 +/- 3.44 | 96.83 +/- 3.00 | 96.21 +/- 1.57 | 99.49 +/- 0.54 |
| Random Forest | 95.28 +/- 3.31 | 94.18 +/- 3.80 | 94.63 +/- 1.83 | 99.15 +/- 0.53 |
| Decision Tree | 91.98 +/- 1.14 | 91.18 +/- 1.98 | 91.56 +/- 0.76 | 93.33 +/- 0.50 |

SVM and Logistic Regression are again at the top, and their scores are close enough (well within one standard deviation) that I can't say one is better. The Decision Tree is again the weakest.

## Does SMOTE help? (cross-validated recall, %)

| Model | With SMOTE | Without SMOTE |
|---|---|---|
| Logistic Regression | 95.77 | 94.36 |
| SVM | 96.25 | 95.76 |
| Random Forest | 95.28 | 92.00 |
| Decision Tree | 91.98 | 89.17 |

Recall was higher with SMOTE for all four models, most clearly for Random Forest. The fold-to-fold spread is about 3 points, so I treat this as a small gain, not a proven one.

## Limitations

- The test set is small. One wrong prediction changes accuracy by about 0.9 points, so I wouldn't read much into small gaps between models.
- This dataset is clean and easy to separate, so high scores are expected. It doesn't tell me how the models would do on messier clinical data.
- I did not tune hyperparameters. Random Forest and Decision Tree use a fixed max_depth=15.
- The classes are only mildly imbalanced (about 63% / 37%), which is why SMOTE makes only a small difference.
- This is a learning project on one public dataset. It is not a medical tool.

## Run it


pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
jupyter notebook


Open the notebook and run all cells.
