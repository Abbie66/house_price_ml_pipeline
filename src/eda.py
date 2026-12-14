
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "real_estate.csv"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def run_eda():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    target = "Y house price of unit area"

    features = [
        "X1 transaction date",
        "X2 house age",
        "X3 distance to the nearest MRT station",
        "X4 number of convenience stores",
        "X5 latitude",
        "X6 longitude"
    ]

    print("\n========== EDA REPORT ==========")

    # 1. Dataset information
    print("\nDataset shape:", df.shape)

    # 2. Target distribution
    print("\nTarget variable statistics:")
    print(df[target].describe())

    # 3. Feature statistics
    print("\nFeature statistics:")
    print(df[features].describe())

    # 4. Duplicate records
    print("\nDuplicate rows:", df.duplicated().sum())

    # 5. Correlation with target
    print("\nFeature correlations with house price:")
    print(
        df.corr(numeric_only=True)[target]
        .drop(target)
        .sort_values(ascending=False)
    )

    # 6. IQR outlier inspection
    print("\nPotential target outliers (IQR method):")

    q1 = df[target].quantile(0.25)
    q3 = df[target].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[
        (df[target] < lower_bound) |
        (df[target] > upper_bound)
    ]

    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)
    print("Potential outlier count:", len(outliers))

    # 7. Target distribution chart
    plt.figure(figsize=(8, 5))
    plt.hist(df[target], bins=25, edgecolor="black")
    plt.title("Distribution of House Prices")
    plt.xlabel("House Price per Unit Area")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "target_distribution.png")
    plt.close()

    # 8. Feature distributions
    df[features].hist(figsize=(14, 10), bins=20, edgecolor="black")
    plt.suptitle("Feature Distributions", fontsize=16)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_distributions.png")
    plt.close()

    # 9. Correlation heatmap
    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    image = plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    plt.colorbar(image)

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png")
    plt.close()

    # 10. Each feature against the target
    for feature in features:

        plt.figure(figsize=(7, 5))

        plt.scatter(df[feature], df[target], alpha=0.65)

        plt.title(f"{feature} vs House Price")
        plt.xlabel(feature)
        plt.ylabel("House Price per Unit Area")

        plt.tight_layout()

        safe_name = (
            feature.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        plt.savefig(FIGURE_DIR / f"{safe_name}_vs_price.png")
        plt.close()

    print("\nEDA completed successfully!")
    print("Charts saved in:", FIGURE_DIR)


if __name__ == "__main__":
    run_eda()
