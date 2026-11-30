import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
df = pd.read_csv(
    "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
def create_features(data):

    data = data.copy()

    # Feature 1: Age Group
    data["AgeGroup"] = pd.cut(
        data["Age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=[
            "Young",
            "EarlyCareer",
            "MidCareer",
            "Senior",
            "Experienced"
        ]
    )

    # Feature 2: Tenure Group
    data["TenureGroup"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-1, 2, 5, 10, 100],
        labels=[
            "New",
            "Short",
            "Medium",
            "Long"
        ]
    )

    # Feature 3: Career Stage
    data["CareerStage"] = pd.cut(
        data["TotalWorkingYears"],
        bins=[-1, 5, 15, 30, 100],
        labels=[
            "Beginner",
            "Intermediate",
            "Experienced",
            "Expert"
        ]
    )

    # Feature 4: Job Hopping Ratio
    data["JobHoppingRatio"] = (
        data["NumCompaniesWorked"] /
        (data["TotalWorkingYears"] + 1)
    )

    # Feature 5: Promotion Wait Ratio
    data["PromotionWaitRatio"] = (
        data["YearsSinceLastPromotion"] /
        (data["YearsAtCompany"] + 1)
    )

    # Remove unnecessary columns
    data = data.drop(
        columns=[
            "EmployeeNumber",
            "EmployeeCount",
            "Over18",
            "StandardHours"
        ]
    )

    return data


X_train_fe = create_features(X_train)

print("Original features:", X_train.shape[1])
print("New features:", X_train_fe.shape[1])

print("\nNew feature columns:")
print([
    "AgeGroup",
    "TenureGroup",
    "CareerStage",
    "JobHoppingRatio",
    "PromotionWaitRatio"
])

X_train_fe.head()
numerical_features = X_train_fe.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train_fe.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("ColumnTransformer created successfully!")

logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

print("Logistic Regression pipeline created!")

rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

print("Random Forest pipeline created!")
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "roc_auc": "roc_auc",
    "f1": "f1"
}

# Logistic Regression evaluation
lr_scores = cross_validate(
    logistic_pipeline,
    X_train_fe,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)

# Random Forest evaluation
rf_scores = cross_validate(
    rf_pipeline,
    X_train_fe,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)

print("Cross-validation completed!")
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],

    "CV ROC-AUC": [
        lr_scores["test_roc_auc"].mean(),
        rf_scores["test_roc_auc"].mean()
    ],

    "CV F1": [
        lr_scores["test_f1"].mean(),
        rf_scores["test_f1"].mean()
    ]
})

results["CV ROC-AUC"] = results["CV ROC-AUC"].round(4)
results["CV F1"] = results["CV F1"].round(4)

print(results)
import os

os.makedirs("results", exist_ok=True)

results.to_csv(
    "results/baseline_results.csv",
    index=False
)

print("Results table saved successfully!")
