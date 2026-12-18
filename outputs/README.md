
# Week 03 - Supervised Prediction Comparison

## Project Overview
This project compares supervised machine learning algorithms for classification and regression tasks.

## 1. Classification Task

- Dataset: Built-in Wine dataset from Scikit-learn.
- Features: Wine chemical measurements.
- Target: Wine class/category.
- Algorithms:
  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Support Vector Machine (SVM)

### Validation Results

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 96.30% |
| KNN | 92.59% |
| SVM | 100% |

Selected Model: SVM

Test Accuracy: 96.30%

## 2. Regression Task

- Dataset: 15 synthetic records.
- Feature: Study Hours.
- Target: Score.
- Algorithms:
  - Dummy Regressor
  - Linear Regression
  - Polynomial Regression

### Results

| Model | MAE | R2 Score |
|---|---:|---:|
| Dummy Regressor | 21.417 | -0.002 |
| Linear Regression | 0.993 | 0.998 |
| Polynomial Regression | 0.988 | 0.998 |

The regression comparison graph is saved in `outputs/regression_comparison.png`.

## 3. Boundary Testing

- Empty input: Rejected.
- Single item: Accepted.
- Zero value: Accepted.
- Negative value: Accepted.
- Duplicate values: Accepted.

## 4. Files Included

- `classification.py`
- `classification_output.txt`
- `regression.py`
- `regression_data.csv`
- `outputs/regression_output.txt`
- `outputs/regression_comparison.png`

## 5. Dependencies

- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

Install dependencies:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

## 6. How to Run

Run classification:

```bash
python classification.py
```

Run regression:

```bash
python regression.py
```

## 7. Observation

Classification predicts categories, while regression predicts numerical values.

The SVM model achieved the highest validation accuracy in the classification task. Polynomial Regression achieved the lowest MAE in the current regression comparison.

## 8. Data Provenance and Limitations

The Wine dataset is provided by Scikit-learn. The regression dataset is synthetic and created for this assignment. Results are based on these datasets and do not guarantee real-world performance.
