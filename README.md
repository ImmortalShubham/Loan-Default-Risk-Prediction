# Loan Default Risk Prediction Using Supervised Machine Learning

A supervised machine learning project that predicts whether a borrower will default on a loan. It trains and compares five classifiers on the Credit Risk Dataset, explains the results, and selects **Random Forest** as the best model with an F1-score of **0.827** on the test set.

This is an educational prediction exercise. It shows how a lending model is built and judged. It is not a complete credit-decision system.

---

## Table of contents

- [Project overview](#project-overview)
- [Key facts](#key-facts)
- [Dataset](#dataset)
- [How the pipeline works](#how-the-pipeline-works)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Models](#models)
- [Results](#results)
- [Best model in detail](#best-model-in-detail)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Future scope](#future-scope)
- [Author](#author)

---

## Project overview

Lenders record whether past loans were repaid or ended in default. This project studies patterns in 32,581 historical loan records and checks how well five classifiers can predict the recorded default status (`loan_status`) from borrower and loan characteristics.

**Objectives**

- Clean the data: remove duplicates, fix impossible values and handle missing values without data leakage.
- Explore the data to find which factors are linked with default.
- Encode categorical features and scale numeric features correctly.
- Train five classification models and compare them on the same test set.
- Explain why the best model was chosen and what its errors mean.

**Technologies:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook.

## Key facts

| Item | Value |
| --- | --- |
| Dataset | Credit Risk Dataset |
| Raw records | 32,581 rows, 12 columns |
| Records after cleaning | 32,411 rows (165 duplicates and 5 impossible ages removed) |
| Target | `loan_status` — 0 = non-default, 1 = default |
| Class balance | About 78% non-default, 22% default |
| Split | 80/20, stratified by target, `random_state=42` |
| Train / test size | 25,928 / 6,483 loans |
| Models compared | Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, Random Forest |
| Main metric | F1-score on the default class |
| Best model | Random Forest — accuracy 93.38%, precision 96.69%, recall 72.21%, F1-score 0.8268 |

## Dataset

The file `Dataset.csv` in this repository contains the loan records.

| Column | Type | Description |
| --- | --- | --- |
| `person_age` | Numeric | Borrower's age in years |
| `person_income` | Numeric | Borrower's annual income |
| `person_home_ownership` | Categorical | RENT, OWN, MORTGAGE or OTHER |
| `person_emp_length` | Numeric | Length of employment in years (has missing values) |
| `loan_intent` | Categorical | Purpose of the loan, e.g. EDUCATION, MEDICAL, PERSONAL |
| `loan_grade` | Categorical | Lender's risk grade, A (best) to G (worst) |
| `loan_amnt` | Numeric | Loan amount |
| `loan_int_rate` | Numeric | Interest rate in percent (has missing values) |
| `loan_status` | Target | 1 = recorded as default, 0 = not default |
| `loan_percent_income` | Numeric | Loan amount as a share of annual income |
| `cb_person_default_on_file` | Categorical | Previous default on file: Y or N |
| `cb_person_cred_hist_length` | Numeric | Length of credit history in years |

> **Note:** The notebook reads a file named `credit_risk_dataset.csv`. The copy in this repository is named `Dataset.csv`. Rename the file or change the read line in the notebook before you run it.

## How the pipeline works

```text
Dataset.csv
    │
    ▼
1. Load and inspect       shape, types, summary statistics
    │
    ▼
2. Clean                  drop 165 duplicates, drop 5 rows with age > 100,
                          set employment length > 60 years to missing
    │
    ▼
3. Explore (EDA)          class balance, default rate by grade, interest rate
                          and loan-to-income, correlation heatmap
    │
    ▼
4. Encode                 loan_grade → 1–7, default_on_file → 0/1,
                          home ownership and loan intent → one-hot
    │
    ▼
5. Split 80/20            stratified, random_state=42
    │
    ▼
6. Fill missing values    medians learned from the training set only
    │
    ▼
7. Scale                  StandardScaler fitted on the training set only
    │
    ▼
8. Train 5 models         evaluate on the same test set
    │
    ▼
9. Compare and select     F1-score on the default class → Random Forest
```

**Leakage control:** the median values, the scaler and the encoders learn from training data only. The test set is used once, for the final comparison.

## Exploratory data analysis

- **Class balance:** about 78% of loans are non-default and 22% are default. A model that always predicts "non-default" already scores about 78% accuracy, so accuracy alone is misleading. The default class is the one that matters, so F1-score, precision and recall are reported.
- **Loan grade:** the default rate rises steadily from about 10% for grade A to 64–71% for grades E and F. Grade G is almost 98% but has very few loans.
- **Interest rate and loan-to-income:** defaulted loans have higher median interest rates (13.49% vs 10.59%) and take a larger share of income (0.24 vs 0.13).
- **Correlation with the target:** `loan_percent_income` (0.38) and `loan_int_rate` (0.34) have the strongest positive correlation with `loan_status`. `person_income` is negatively correlated (−0.17). `person_age` and `cb_person_cred_hist_length` are strongly correlated with each other (0.88), so they carry overlapping information.
- **Missing values:** `person_emp_length` (895 rows, 2.75%) and `loan_int_rate` (3,116 rows, 9.56%) have missing values.

All of these are associations, not causes.

## Models

All five models use scikit-learn. Default (1) is the positive class.

| Model | Key settings | Notes |
| --- | --- | --- |
| Logistic Regression | `max_iter=1000` | Linear model on scaled features |
| K-Nearest Neighbors | `n_neighbors=5` | Uses scaled features; distance-based |
| Gaussian Naive Bayes | default | Assumes independent, roughly normal features |
| Decision Tree | `max_depth=5` | Limited depth to reduce overfitting |
| Random Forest | `n_estimators=100` | 100 trees that vote together |

Logistic Regression and KNN use the scaled data. Decision Tree and Random Forest split on thresholds and do not need scaling. Gaussian Naive Bayes works on the unscaled data here.

## Results

Test set: 6,483 loans. F1-score uses the **default class** as the positive class.

| Rank | Model | F1-score |
| ---: | --- | ---: |
| 1 | **Random Forest** | **0.827** |
| 2 | Decision Tree | 0.752 |
| 3 | KNN | 0.697 |
| 4 | Logistic Regression | 0.609 |
| 5 | Gaussian Naive Bayes | 0.467 |

F1-score was chosen as the main selection metric because it balances precision (few false alarms) and recall (finding real defaults) and is not inflated by the large non-default class.

**Random Forest leads on every metric** — accuracy, precision, recall and F1-score. The two tree-based models clearly outperform the other three.

Full metrics, confusion matrices and classification reports for all five models are in `ldrp-v2.ipynb`.

### Why accuracy alone is not enough

A model that predicts "non-default" for every loan scores about 78% accuracy while finding **no** defaults. For example, Decision Tree reaches about 91% accuracy with precision around 96%, but its recall is only about 62%. It is usually right when it flags a default, yet it misses many real defaults.

Recall on the default class:

- Logistic Regression ≈ 0.52
- Gaussian Naive Bayes ≈ 0.36
- Decision Tree ≈ 0.62
- KNN ≈ 0.70 (F1 ≈ 0.70)
- Random Forest = 0.722

## Best model in detail

**Random Forest** (100 trees, `random_state=42`) on the test set:

| Metric | Score |
| --- | ---: |
| Accuracy | 93.38% |
| Precision (default) | 96.69% |
| Recall (default) | 72.21% |
| F1-score (default) | 0.8268 |

**Confusion matrix (6,483 loans):**

|  | Predicted non-default | Predicted default |
| --- | ---: | ---: |
| **Actual non-default** | 5,031 | 34 |
| **Actual default** | 394 | 1,024 |

- When the model predicts default, it is correct about 97% of the time. It raises only 34 false alarms.
- It finds 1,024 of 1,418 real defaults. It misses 394 defaults (about 28%).
- **Trade-off:** the model is careful but misses a meaningful share of defaults. A lender who wants to catch more defaults could accept more false alarms, for example by lowering the decision threshold. That means rejecting some good borrowers.

The notebook also draws the top three levels of the Decision Tree. The first split is on `loan_percent_income` (at 0.31), followed by `loan_grade`, home ownership (RENT), `person_income` and `person_emp_length`. These match the patterns seen in EDA.

## Repository structure

```text
Loan-Default-Risk-Prediction/
├── ldrp-v2.ipynb            # full analysis: cleaning, EDA, models, evaluation
├── Dataset.csv              # loan records (32,581 rows)
├── requirements.txt         # Python dependencies
├── Shubham Report File.docx # written project report
└── README.md
```

## Getting started

**Requirements:** Python 3.10+ and Jupyter Notebook (or VS Code with the Jupyter extension).

```bash
git clone https://github.com/ImmortalShubham/Loan-Default-Risk-Prediction.git
cd Loan-Default-Risk-Prediction

pip install -r requirements.txt
```

Rename the data file so the notebook can find it, then open the notebook:

```bash
mv Dataset.csv credit_risk_dataset.csv   # or change the pd.read_csv line in the notebook
jupyter notebook ldrp-v2.ipynb
```

Run the cells from top to bottom. The notebook is self-contained: it cleans the data, trains all five models and prints the comparison table. No saved model artifact is included.

## Limitations

- Results come from one dataset, one train-test split and one fixed set of model settings. There is no cross-validation or repeated testing yet.
- The classes are imbalanced (about 78:22), and no resampling or class weighting is used.
- About 10% of interest rates are missing and are filled with the median. This may hide useful information.
- Loan grade and interest rate are set by the lender, so they may already reflect the lender's own risk view.
- The patterns are associations, not causes.
- **Do not use this model for real lending decisions.** It is a learning project, not a validated credit system.

## Future scope

- Add k-fold cross-validation and tune hyperparameters (tree depth, number of trees) to improve recall on defaults.
- Handle class imbalance with class weights or SMOTE.
- Use SHAP or feature importance to explain individual predictions.
- Compare a better decision threshold against the business cost of missed defaults and false alarms.
- Test on newer data and on data from the target market.
- Deploy the final model as a simple web app for loan screening demos.

## Author

**Shubham Kumar**
B.Tech, Computer Science and Engineering
Predictive Analytics Project
GitHub: [@ImmortalShubham](https://github.com/ImmortalShubham)
