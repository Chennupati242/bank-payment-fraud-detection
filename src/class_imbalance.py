
# BANK PAYMENT FRAUD DETECTION
# STAGE 5: CLASS IMBALANCE ANALYSIS


import pandas as pd
from pathlib import Path
from imblearn.over_sampling import SMOTE


# 1. PROJECT PATHS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 2. LOAD DATA


print("\nLoading engineered datasets")

X_train = pd.read_csv(DATA_DIR / "X_train_engineered.csv")
X_test = pd.read_csv(DATA_DIR / "X_test_engineered.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 3. CHECK CLASS DISTRIBUTION


print("\nOriginal training distribution:")
print(y_train.value_counts())

print("\nOriginal testing distribution:")
print(y_test.value_counts())


# 4. CALCULATE CLASS IMBALANCE RATIO


majority = y_train.value_counts()[0]
minority = y_train.value_counts()[1]

imbalance_ratio = majority / minority

print("\nClass imbalance ratio:", round(imbalance_ratio, 2))


# 5. APPLY SMOTE TO TRAINING DATA ONLY


print("\nApplying SMOTE to training data")

smote = SMOTE(
    sampling_strategy="auto",
    random_state=42
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nSMOTE completed.")

print("\nResampled training distribution:")
print(pd.Series(y_train_smote).value_counts())

print("\nResampled training shape:", X_train_smote.shape)


# 6. VERIFY TEST DATA IS UNCHANGED

print("\nTesting distribution after SMOTE:")
print(y_test.value_counts())

print("\nTesting shape:", X_test.shape)


# 7. SAVE RESAMPLED TRAINING DATA

X_train_smote.to_csv(
    DATA_DIR / "X_train_smote.csv",
    index=False
)

pd.Series(y_train_smote, name="fraud").to_csv(
    DATA_DIR / "y_train_smote.csv",
    index=False
)

print("\nResampled training data saved successfully!")

print("\nCLASS IMBALANCE HANDLING COMPLETED!")
