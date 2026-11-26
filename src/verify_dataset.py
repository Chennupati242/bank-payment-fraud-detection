
from pathlib import Path
import pandas as pd

# Find project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset path
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bs140513_032310.csv"

# Check dataset
if not DATA_PATH.exists():
    raise FileNotFoundError("BankSim dataset not found!")

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n BANKSIM DATASET REPORT")

print("\n1. Dataset dimensions:")
print(df.shape)

print("\n2. Column names:")
print(df.columns.tolist())

print("\n3. First five transactions:")
print(df.head())

print("\n4. Dataset information:")
print(df.info())

print("\n5. Missing values:")
print(df.isnull().sum())

print("\n6. Duplicate records:")
print(df.duplicated().sum())

print("\n7. Fraud distribution:")
print(df["fraud"].value_counts())

print("\n8. Fraud percentage:")
print(df["fraud"].value_counts(normalize=True) * 100)

