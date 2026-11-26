
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bs140513_032310.csv"
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")


print("BANK PAYMENT FRAUD DETECTION - EXPLORATORY DATA ANALYSIS")



# 2. BASIC DATASET UNDERSTANDING
print("\n1. DATASET OVERVIEW")

print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)

print("\nUnique values in each column:")
print(df.nunique())


# 3. TARGET DISTRIBUTION
print("\n2. FRAUD DISTRIBUTION")

fraud_counts = df["fraud"].value_counts()
fraud_percentages = df["fraud"].value_counts(normalize=True) * 100

print(fraud_counts)
print("\nPercentages:")
print(fraud_percentages)

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="fraud")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fraud_distribution.png", dpi=300)
plt.close()


# 4. TRANSACTION AMOUNT ANALYSIS

print("\n3. TRANSACTION AMOUNT STATISTICS")

print(df.groupby("fraud")["amount"].describe())

plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="fraud", y="amount")
plt.ylim(0, df["amount"].quantile(0.99))
plt.title("Transaction Amount by Fraud Status")
plt.xlabel("Fraud Status")
plt.ylabel("Transaction Amount")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "amount_by_fraud.png", dpi=300)
plt.close()

# 5. FRAUD BY TRANSACTION CATEGORY

print("\n4. FRAUD RATE BY CATEGORY")

category_fraud = (
    df.groupby("category")["fraud"]
    .agg(["count", "sum", "mean"])
    .sort_values("mean", ascending=False)
)

category_fraud.columns = [
    "total_transactions",
    "fraud_transactions",
    "fraud_rate"
]

category_fraud["fraud_rate"] *= 100

print(category_fraud)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=category_fraud.reset_index(),
    x="fraud_rate",
    y="category"
)

plt.title("Fraud Rate Across Transaction Categories")
plt.xlabel("Fraud Rate (%)")
plt.ylabel("Transaction Category")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fraud_by_category.png", dpi=300)
plt.close()


# 6. AGE AND GENDER ANALYSIS

print("\n5. FRAUD BY AGE")

print(pd.crosstab(
    df["age"],
    df["fraud"],
    normalize="index"
) * 100)

print("\n6. FRAUD BY GENDER")

print(pd.crosstab(
    df["gender"],
    df["fraud"],
    normalize="index"
) * 100)


# 7. TRANSACTION TIME ANALYSIS

print("\n7. TRANSACTION STEP ANALYSIS")

print("Minimum step:", df["step"].min())
print("Maximum step:", df["step"].max())

fraud_by_step = df.groupby("step")["fraud"].mean() * 100

plt.figure(figsize=(12, 5))
plt.plot(fraud_by_step.index, fraud_by_step.values)
plt.title("Fraud Rate Across Transaction Steps")
plt.xlabel("Transaction Step")
plt.ylabel("Fraud Rate (%)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "fraud_over_time.png", dpi=300)
plt.close()


# 8. AMOUNT DISTRIBUTION
plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="amount",
    hue="fraud",
    bins=50,
    log_scale=(False, True),
    element="step"
)

plt.title("Transaction Amount Distribution by Fraud Status")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency (log scale)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "amount_distribution.png", dpi=300)
plt.close()


# 9. CORRELATION ANALYSIS
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(8, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "correlation_matrix.png", dpi=300)
plt.close()


# 10. SAVE EDA SUMMARY
summary_path = PROJECT_ROOT / "reports" / "eda_summary.txt"

with open(summary_path, "w") as file:
    file.write("BANKSIM EXPLORATORY DATA ANALYSIS\n\n")
    file.write(f"Dataset shape: {df.shape}\n")
    file.write(f"Fraud counts:\n{fraud_counts}\n\n")
    file.write(f"Fraud percentages:\n{fraud_percentages}\n\n")
    file.write(f"Amount statistics:\n{df.groupby('fraud')['amount'].describe()}\n\n")
    file.write(f"Fraud by category:\n{category_fraud}\n")

print("\nEDA completed successfully!")
print("Charts saved in:", FIGURE_DIR)
print("Summary saved in:", summary_path)
