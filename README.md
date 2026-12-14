# Credit Scoring & Repayment Issue Analysis

A data analysis and baseline machine-learning project exploring customer repayment issues using financial and behavioral features. The project was completed as part of a data-analysis bootcamp / FinTech learning project.

## Project Overview

The goal is to explore customer data, identify patterns associated with repayment issues, and build a baseline Logistic Regression classifier. The notebook covers data quality checks, exploratory data analysis (EDA), feature preparation, and model evaluation.

**Important:** This is an educational analysis, not a production-ready credit scoring system or a recommendation for making real lending decisions.

## Dataset

The notebook expects a CSV file named:

`MasterClass-FinTech01-Data.csv`

The dataset contains **1,500 customer records** and initially **15 columns** (14 input features and the target variable `repayment_issue`). The target is imbalanced: approximately **89%** of records are labeled as having a repayment issue.

The CSV is not included in this repository by default. Please only publish it if you have permission to share it and have checked that it contains no personal or confidential information.

## Workflow

1. **Initial inspection** — review dataset dimensions, data types, descriptive statistics, and missing values.
2. **Missing-data handling** — impute missing monthly income with the median and employment type with the mode.
3. **Exploratory analysis** — examine target distribution, feature distributions, skewness, correlations, outliers, and anomalous patterns.
4. **Categorical encoding** — one-hot encode `employment_type`.
5. **Feature transformation** — apply `log1p` transformations to monthly income, average monthly spending, and credit limit.
6. **Feature engineering** — create:
   - `debt_income_x_late_payments`
   - `spend_to_income_ratio`
   - `credit_utilization`
7. **Train/test split** — split the data into 80% training and 20% test sets using stratification and `random_state=42`.
8. **Feature scaling** — use `StandardScaler`, fitting it on the training data and transforming the test data.
9. **Baseline model** — train and evaluate a Logistic Regression classifier.

## Model and Evaluation

The notebook reports a baseline Logistic Regression accuracy of **89.33%**.

However, accuracy is misleading because the target classes are strongly imbalanced. The notebook's test-set analysis indicates that the model identifies the majority “repayment issue” class very well, but detects only **2 of 32** “no issue” cases (approximately **6% recall** for the minority class). This means the baseline model is not reliable for distinguishing both groups and should not be considered suitable for real-world credit decisions.

The notebook discusses possible next steps, including decision-threshold evaluation, better handling of class imbalance, and ongoing monitoring for changes in data patterns.

## Tools & Libraries

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook

## How to Run

1. Clone or download this repository.
2. Ensure Python and Jupyter Notebook are installed.
3. Place `MasterClass-FinTech01-Data.csv` in the same directory as the notebook (if you are authorized to use the dataset).
4. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

5. Open the notebook in Jupyter and run the cells in order.

## Repository Contents

- `fintech2.0 - Copy.ipynb` — notebook containing the analysis, preprocessing, feature engineering, and baseline model evaluation.
- `README.md` — project description and instructions.

## Limitations

- The dataset is highly imbalanced.
- The baseline model's accuracy does not reflect its poor minority-class recall.
- The project uses a single train/test split and a baseline model; further validation and model development are needed.
- Results depend on the dataset and its assumptions; they should not be generalized to real customers or lending decisions.

## Author

Shayan Mohammadi
