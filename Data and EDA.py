import os
import pandas as pd

print("Current working directory:", os.getcwd())
print("Files in data folder:", os.listdir("data"))
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load IBM HR Attrition dataset
df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Display dataset information
print("Dataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. DATA TYPES")
print(df.dtypes)
print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())
print("\n5. DUPLICATE RECORDS")
print("Duplicate Rows:", df.duplicated().sum())
print("\n6. ATTRITION CLASS BALANCE")

print(df["Attrition"].value_counts())

print("\nAttrition Percentage:")

print(
    df["Attrition"].value_counts(normalize=True) * 100
)
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Attrition",
    hue="Attrition",
    palette="Set2",
    legend=False
)

plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

plt.show()
from sklearn.model_selection import train_test_split

# Separate features and target
X = df.drop(columns=["Attrition", "EmployeeNumber"])
y = df["Attrition"].map({"Yes": 1, "No": 0})

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())
from sklearn.model_selection import train_test_split

# Separate features and target
X = df.drop(columns=["Attrition", "EmployeeNumber"])
y = df["Attrition"].map({"Yes": 1, "No": 0})

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
train_df = X_train.copy()
train_df["Attrition"] = y_train
plt.figure(figsize=(8, 5))

sns.countplot(
    data=train_df,
    x="OverTime",
    hue="Attrition",
    palette="Set2"
)

plt.title("Employee Attrition vs Overtime")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")
plt.legend(
    title="Attrition",
    labels=["No", "Yes"]
)

plt.tight_layout()
plt.show()


from sklearn.model_selection import train_test_split

X = df.drop(columns=["Attrition", "EmployeeNumber"])
y = df["Attrition"].map({"Yes": 1, "No": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

train_df = X_train.copy()
train_df["Attrition"] = y_train

plt.figure(figsize=(8, 5))

sns.countplot(
    data=train_df,
    x="OverTime",
    hue="Attrition",
    palette="Set2"
)

plt.title("Employee Attrition vs Overtime")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")

plt.tight_layout()
plt.savefig("data/Chart_2_Overtime.png")
plt.show()
import matplotlib.pyplot as plt
import seaborn as sns

# Create training dataframe
train_df = X_train.copy()
train_df["Attrition"] = y_train

sns.set_theme(style="whitegrid")

# Chart 1: Attrition Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=train_df, x="Attrition", hue="Attrition",
              palette="Set2", legend=False)
plt.title("Employee Attrition Distribution")
plt.show()


# Chart 2: Attrition vs Overtime
plt.figure(figsize=(8, 5))
sns.countplot(data=train_df, x="OverTime", hue="Attrition",
              palette="Set1")
plt.title("Attrition vs Overtime")
plt.show()


# Chart 3: Attrition vs Job Role
plt.figure(figsize=(12, 6))
sns.countplot(data=train_df, x="JobRole", hue="Attrition",
              palette="Set2")
plt.xticks(rotation=45, ha="right")
plt.title("Attrition vs Job Role")
plt.tight_layout()
plt.show()


# Chart 4: Attrition vs Monthly Income
plt.figure(figsize=(8, 5))
sns.boxplot(data=train_df, x="Attrition", y="MonthlyIncome",
            hue="Attrition", palette="Set2", legend=False)
plt.title("Attrition vs Monthly Income")
plt.show()


# Chart 5: Attrition vs Years at Company
plt.figure(figsize=(8, 5))
sns.boxplot(data=train_df, x="Attrition", y="YearsAtCompany",
            hue="Attrition", palette="Set2", legend=False)
plt.title("Attrition vs Years at Company")
plt.show()