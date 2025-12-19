# eda.py
import matplotlib.pyplot as plt
import seaborn as sns
from utilities import load_datasets

sns.set(style="whitegrid")

def main():
    train_df, test_df = load_datasets()

    # 1. Shape of datasets
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    # 2. Summary statistics
    print("\nSummary statistics (train):")
    print(train_df.describe())

    # 3. Percentage distribution of normal vs attack (train)
    label_counts = train_df["binary_label"].value_counts(normalize=True) * 100
    print("\nTrain normal vs attack (%):")
    print(label_counts.rename({0: "normal", 1: "attack"}))

    # 4. Bar chart: normal vs attack (train + test)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    train_df["binary_label"].value_counts().rename({0: "normal", 1: "attack"}).plot(
        kind="bar", ax=axes[0]
    )
    axes[0].set_title("Train: Normal vs Attack")
    axes[0].set_ylabel("Count")

    test_df["binary_label"].value_counts().rename({0: "normal", 1: "attack"}).plot(
        kind="bar", ax=axes[1]
    )
    axes[1].set_title("Test: Normal vs Attack")

    plt.tight_layout()
    plt.show()

    # 5. Correlation heatmap (train, using only numeric features)
    plt.figure(figsize=(12, 10))
    numeric_cols = train_df.select_dtypes(include=["int64", "float64"]).columns
    corr = train_df[numeric_cols].corr()
    sns.heatmap(corr, cmap="coolwarm")
    plt.title("Correlation Heatmap (Train Numeric Features)")
    plt.show()

    # 6. Bar chart: attack type distribution (only train)
    attack_only = train_df[train_df["binary_label"] == 1]
    attack_counts = attack_only["attack_type"].value_counts(normalize=True) * 100

    plt.figure(figsize=(12, 5))
    attack_counts.plot(kind="bar")
    plt.title("Attack Type Distribution (Train)")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    print("\nAttack type distribution (%):")
    print(attack_counts)


if __name__ == "__main__":
    main()
