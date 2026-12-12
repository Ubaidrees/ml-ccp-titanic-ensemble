# Multi-Model Ensemble for Noisy Data Classification

**Titanic Survival Prediction with Bagging**

- **Student:** Muhammad Ubaid Idrees
- **Roll No:** 24F-AI-124
- **Course:** Machine Learning, Complex Computing Problem (5 Marks)

## What this project does

The Titanic dataset is small and noisy: `Cabin` is missing for 77% of passengers, `Age`
for about 20%, and `Fare` contains extreme outliers. This project builds a complete,
leakage-free classification pipeline and asks whether ensemble learning helps:

1. **Preprocessing:** drop `Cabin` and identifier columns, median / most-frequent
   imputation, log1p smoothing of `Fare`, engineered `FamilySize` and `IsAlone`
   features, standardization, one-hot encoding, mutual-information feature check.
   All preprocessing sits inside a scikit-learn pipeline, so it is fitted on training
   folds only.
2. **Models:** Decision Tree (pruned), Gaussian Naive Bayes, SVM (RBF kernel).
3. **Ensemble:** Bagging with 300 decision trees on bootstrap samples.
4. **Evaluation:** stratified 5-fold cross-validation plus a held-out 20% test set,
   reporting accuracy, precision, recall and F1-score with confusion matrices.

## Results

| Model | CV F1 | Test Accuracy | Precision | Recall | Test F1 |
|---|---|---|---|---|---|
| Decision Tree | 0.724 | 0.776 | 0.808 | 0.551 | 0.655 |
| Naive Bayes | 0.723 | 0.771 | 0.706 | 0.696 | 0.701 |
| SVM (RBF) | 0.754 | 0.810 | 0.818 | 0.652 | 0.726 |
| **Bagging (ensemble)** | **0.762** | **0.816** | 0.790 | **0.710** | **0.748** |

Bagging performed best in both cross-validation and on the test set. A single deep tree
has high variance on noisy data; averaging 300 trees trained on bootstrap resamples
cancels much of that variance. The notebook also examines overfitting directly: an
unrestricted tree memorized the training set (98.3% train accuracy vs 79.3% test), while
pruning and SVM regularization (C = 1) controlled it.

## Files

- `ML_CCP_Titanic_Ensemble_Ubaid.ipynb` - full notebook with code, visualizations and
  explanations, already executed with outputs
- `ML_CCP_Report_Muhammad_Ubaid_Idrees.pdf` - 2-page report
- `data/titanic.csv` - dataset (891 passengers)
- `results/metrics.csv` - cross-validation and test metrics for every model
- `results/model_comparison.png`, `results/confusion_matrices.png` - figures
- `requirements.txt` - Python dependencies

## How to run

```bash
pip install -r requirements.txt
jupyter notebook ML_CCP_Titanic_Ensemble_Ubaid.ipynb
```

Run all cells top to bottom. The dataset is included in this repository, so no download
is needed. Results are regenerated into `results/`.
