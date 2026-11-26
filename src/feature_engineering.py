

# BANK PAYMENT FRAUD DETECTION
# STAGE 4: FEATURE ENGINEERING

import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# 2. LOAD TRAINING AND TESTING DATA

print("\nLoading preprocessed datasets")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 3. CLEAN AGE FEATURE

def clean_age(value):
    value = str(value).strip()

    if value in ["U", ""]:
        return -1

    try:
        return int(value)
    except ValueError:
        return -1


X_train["age"] = X_train["age"].apply(clean_age)
X_test["age"] = X_test["age"].apply(clean_age)

print("\nAge feature converted successfully.")


# 4. IDENTIFY FEATURE TYPES

numeric_features = ["step", "age", "amount"]

categorical_features = [
    "gender",
    "merchant",
    "category"
]

print("\nNumerical features:", numeric_features)
print("Categorical features:", categorical_features)


# 5. BUILD PREPROCESSING PIPELINE

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# 6. FIT ONLY ON TRAINING DATA

print("\nFitting feature engineering pipeline...")

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# 7. SAVE FITTED PREPROCESSING PIPELINE

pipeline_path = ARTIFACT_DIR / "preprocessing_pipeline.joblib"

joblib.dump(preprocessor, pipeline_path)

print("\nPreprocessing pipeline saved at:", pipeline_path)


# 8. GET FEATURE NAMES

feature_names = preprocessor.get_feature_names_out()

print("\nTotal engineered features:", len(feature_names))


# 9. CONVERT TO DATAFRAMES

X_train_final = pd.DataFrame(
    X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed,
    columns=feature_names
)

X_test_final = pd.DataFrame(
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    columns=feature_names
)


# 10. SAVE ENGINEERED FEATURES

X_train_final.to_csv(
    OUTPUT_DIR / "X_train_engineered.csv",
    index=False
)

X_test_final.to_csv(
    OUTPUT_DIR / "X_test_engineered.csv",
    index=False
)

print("\nEngineered training shape:", X_train_final.shape)
print("Engineered testing shape:", X_test_final.shape)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")



