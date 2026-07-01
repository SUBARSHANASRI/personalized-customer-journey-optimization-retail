"""
Day 1 - ML Level
Exploratory Data Analysis for the customer churn dataset.
Produces summary statistics and plots saved to ../outputs/eda_plots/
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(CURRENT_DIR, "..", "data", "customer_churn_data.csv")

OUT_DIR = os.path.join(CURRENT_DIR, "..", "outputs", "eda_plots")
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def run_eda():
    print("DATA_PATH =", DATA_PATH)
    print("Exists =", os.path.exists(DATA_PATH))
    df = pd.read_csv(DATA_PATH)

    summary = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "churn_rate": round(df["churn"].mean(), 4),
        "missing_values_total": int(df.isnull().sum().sum()),
    }
    print("Dataset summary:", summary)
    print("\nNumeric feature summary:\n", df.describe().T[["mean", "std", "min", "max"]])

    # 1. Churn distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x="churn", data=df, hue="churn", palette=["#4C72B0", "#DD8452"], legend=False)
    plt.title("Churn Class Distribution")
    plt.xlabel("Churn (0 = Retained, 1 = Churned)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/churn_distribution.png", dpi=120)
    plt.close()

    # 2. Correlation heatmap of numeric features
    numeric_df = df.select_dtypes(include="number").drop(columns=["customer_id"])
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Correlation Heatmap - Numeric Features")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()

    # 3. Cart abandonment rate vs churn
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="churn", y="cart_abandon_rate", data=df, hue="churn", palette=["#4C72B0", "#DD8452"], legend=False)
    plt.title("Cart Abandonment Rate by Churn Status")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cart_abandon_vs_churn.png", dpi=120)
    plt.close()

    # 4. Churn rate by loyalty tier
    plt.figure(figsize=(6, 4))
    order = ["Bronze", "Silver", "Gold", "Platinum"]
    churn_by_tier = df.groupby("loyalty_tier")["churn"].mean().reindex(order)
    churn_by_tier.plot(kind="bar", color="#55A868")
    plt.title("Churn Rate by Loyalty Tier")
    plt.ylabel("Churn Rate")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/churn_rate_by_loyalty_tier.png", dpi=120)
    plt.close()

    # 5. Distribution of days since last purchase, split by churn
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="days_since_last_purchase", hue="churn", element="step",
                 stat="density", common_norm=False, palette=["#4C72B0", "#DD8452"])
    plt.title("Days Since Last Purchase by Churn Status")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/days_since_last_purchase_dist.png", dpi=120)
    plt.close()

    # 6. Churn rate by acquisition channel
    plt.figure(figsize=(7, 4))
    churn_by_channel = df.groupby("acquisition_channel")["churn"].mean().sort_values()
    churn_by_channel.plot(kind="barh", color="#8172B2")
    plt.title("Churn Rate by Acquisition Channel")
    plt.xlabel("Churn Rate")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/churn_rate_by_channel.png", dpi=120)
    plt.close()

    print(f"\nSaved 6 EDA plots to {OUT_DIR}/")
    return summary


if __name__ == "__main__":
    run_eda()
