# Machine Learning Labs

A collection of hands-on machine learning labs, preprocessing scripts, and introductory notes covering exploratory data analysis (EDA), data cleaning, feature encoding, scaling, train-test splitting, and feature importance using Python and Google Colab.

[[https://colab.research.google.com/assets/colab-badge.svg]](https://colab.research.google.com/drive/15KYaEFCHAEbyiRSOQezw3UHtypDhCLo2)

## Repository Structure

| File | Description |
| :--- | :--- |
| `TitanicDS_Basic.py` | **Lab 1:** Automated dataset download (`heptapod/titanic`), initial data inspection, and 4-panel EDA visualizations. |
| `Titanic_Data_Cleaning_and_Split.py` | **Lab 2:** Missing-value imputation, Label & One-Hot encoding, stratified 80/20 train-test split, `StandardScaler` normalization, and Random Forest feature importance ranking. |
| `README.md` | Project overview, core ML concepts, lab summaries, and setup instructions. |

## Core Concepts & Theory

- **Machine Learning:** Teaching computers to learn patterns from data and experience rather than relying on hard-coded, step-by-step rules.
- **Supervised Learning:** Training models on labeled input-output pairs (e.g., email spam filtering, property price prediction, passenger survival classification).
- **Unsupervised Learning:** Discovering hidden patterns or natural groupings in unlabeled data (e.g., streaming recommendation engines, anomaly and fraud detection).

## Labs Overview

### Lab 1: Titanic Dataset EDA & Visualization (`TitanicDS_Basic.py`)
- **Dataset:** Kaggle `heptapod/titanic` (`train_and_test2.csv`, 1,309 rows × 28 columns), downloaded automatically via `kagglehub`.
- **Data Inspection:** Checks schema (`info()`), shape, first 5 rows (`head()`), summary statistics (`describe(include='all')`), and duplicate counts.
- **Visualizations:**
  - **Passenger Age Distribution:** Histogram with KDE curve.
  - **Passenger Fare Distribution:** Box plot highlighting spread and outliers.
  - **Survival Rate by Sex:** Bar plot comparing male (`0`) and female (`1`) survival rates.
  - **Correlation Heatmap:** Annotated correlation matrix across `Age`, `Fare`, `Sex`, `sibsp`, `Parch`, `Pclass`, and `2urvived`.

### Lab 2: Data Cleaning, Encoding, Scaling & 80/20 Split (`Titanic_Data_Cleaning_and_Split.py`)
- **Column Pruning:** Drops 19 zero-variance placeholder columns (`zero`–`zero.18`) and `Passengerid`, and renames `2urvived` to `Survived`.
- **Missing Values:** Imputes the 2 missing `Embarked` entries with the column mode (`2.0` / Southampton), leaving 0 nulls.
- **Categorical Encoding:** Applies Label Encoding to binary `Sex` and One-Hot Encoding (`drop_first=True`) to nominal `Embarked` (`Embarked_Q`, `Embarked_S`) to avoid false ordinal ordering.
- **Stratified 80/20 Split:** Splits data into `1,047` training rows (26.17% survived) and `262` test rows (25.95% survived) before scaling to prevent data leakage.
- **Feature Scaling:** Fits `StandardScaler` on training numerical columns (`Age`, `Fare`, `sibsp`, `Parch`, `Pclass`) and transforms both splits to mean `0.000` and std `1.000`.
- **Feature Importance:** Ranks all 8 predictors using a 200-tree `RandomForestClassifier`, with the top 5 features (`Sex`, `Fare`, `Age`, `Pclass`, `Parch`) accounting for **91.9%** of total model importance.

## Tech Stack

- **Language:** Python 3
- **Environment:** Google Colab
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `kagglehub`

## Getting Started

1. **Run in Google Colab (Recommended):** Open the [TitanicDS Colab Notebook](https://colab.research.google.com/drive/15KYaEFCHAEbyiRSOQezw3UHtypDhCLo2) and run the cells sequentially.
2. **Run Locally:**
   ```bash
   git clone [https://github.com/Py-Cipherer/Machine-Learning-Labs.git](https://github.com/Py-Cipherer/Machine-Learning-Labs.git)
   cd Machine-Learning-Labs
   pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
   ```
   > **Note:** `Titanic_Data_Cleaning_and_Split.py` expects the `df` DataFrame loaded in `TitanicDS_Basic.py` (designed to run as the next cell in the Colab notebook).

## Resources

- [Google Colab Notebook (`TitanicDS.ipynb`)](https://colab.research.google.com/drive/15KYaEFCHAEbyiRSOQezw3UHtypDhCLo2)
- [GeeksforGeeks — Introduction to Machine Learning](https://www.geeksforgeeks.org/machine-learning/introduction-machine-learning/)
