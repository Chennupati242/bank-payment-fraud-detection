
# BANK PAYMENT FRAUD DETECTION
# STAGE 3: DATA PREPROCESSING


import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# 1. PROJECT PATHS
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# 2. LOAD DATASET
print("\nLoading BankSim dataset")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# 3. CLEAN COLUMN VALUES
# Remove unwanted quotation marks and spaces
categorical_columns = df.select_dtypes(
    include=["object", "str"]
).columns

for col in categorical_columns:
    df[col] = df[col].astype(str).str.strip(" '\"")

print("\nCategorical values cleaned.")


# 4. CHECK DATA QUALITY

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

# Remove duplicates if any are found
df = df.drop_duplicates()

# 5. REMOVE UNNECESSARY FEATURES

# Remove constant columns
constant_columns = [
    col for col in df.columns
    if df[col].nunique() <= 1 and col != "fraud"
]

print("\nConstant columns removed:", constant_columns)

df = df.drop(columns=constant_columns)

# Remove customer identifier
# We will retain transaction and merchant information.
if "customer" in df.columns:
    df = df.drop(columns=["customer"])

print("\nRemaining columns:")
print(df.columns.tolist())


# 6. SEPARATE FEATURES AND TARGET

X = df.drop(columns=["fraud"])
y = df["fraud"]

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)


# 7. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and testing split completed.")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# 8. SAVE PROCESSED DATA

X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

# Save cleaned dataset for reference
df.to_csv(PROCESSED_DIR / "cleaned_dataset.csv", index=False)

print("\nAll processed files saved successfully!")

print("\nFinal training fraud distribution:")
print(y_train.value_counts())

print("\nFinal testing fraud distribution:")
print(y_test.value_counts())

