import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# 1. Drop 19 all-zero placeholder columns & Passengerid; rename target column
zero_cols = [c for c in df.columns if c.startswith("zero")]
df_clean = df.drop(columns=zero_cols + ["Passengerid"]).rename(columns={"2urvived": "Survived"})

# 2. Handle missing values: impute the 2 missing Embarked entries with the mode (2.0 = S)
df_clean["Embarked"] = df_clean["Embarked"].fillna(df_clean["Embarked"].mode()[0])

# 3. Encode text/categorical columns: Label Encoding (Sex) + One-Hot Encoding (Embarked)
df_clean["Sex"] = LabelEncoder().fit_transform(df_clean["Sex"].map({0: "Male", 1: "Female"}))
df_clean["Embarked_txt"] = df_clean["Embarked"].map({0.0: "C", 1.0: "Q", 2.0: "S"})
df_encoded = pd.get_dummies(
    df_clean.drop(columns=["Embarked"]),
    columns=["Embarked_txt"],
    prefix="Embarked",
    drop_first=True,
    dtype=int
)

# 4. Split 80/20 BEFORE scaling to prevent data leakage (stratified on Survived)
X = df_encoded.drop(columns=["Survived"])
y = df_encoded["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Scale numerical columns using StandardScaler (fit on train only, transform both)
num_cols = ["Age", "Fare", "sibsp", "Parch", "Pclass"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# Verify cleaning, split, and scaling
print("Remaining nulls:", df_encoded.isnull().sum().sum())
print(f"X_train shape: {X_train_scaled.shape} | Survival rate: {y_train.mean():.2%}")
print(f"X_test shape:  {X_test_scaled.shape}  | Survival rate: {y_test.mean():.2%}")
print("\nScaled X_train numeric summary:")
print(X_train_scaled[num_cols].describe().loc[["mean", "std"]].round(3))

# 6. Rank feature importance on the training set
rf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=6)
rf.fit(X_train_scaled, y_train)
importances = pd.Series(rf.feature_importances_, index=X_train_scaled.columns).sort_values(ascending=False)
print("\nFeature Importance Ranking (Random Forest):")
print((importances * 100).round(2).astype(str) + "%")
