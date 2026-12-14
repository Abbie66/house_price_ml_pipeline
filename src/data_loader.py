
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_house_price_data():
    """
    Download the UCI Real Estate Valuation dataset
    and save the combined features and target to CSV.
    """

    print("Downloading UCI Real Estate Valuation dataset...")

    # Dataset ID 477
    dataset = fetch_ucirepo(id=477)

    # Separate features and target
    features = dataset.data.features
    targets = dataset.data.targets

    # Combine into one DataFrame
    df = pd.concat([features, targets], axis=1)

    # Project root directory
    project_root = Path(__file__).resolve().parents[1]

    # Create data directory if it does not exist
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Save dataset
    output_path = data_dir / "real_estate.csv"
    df.to_csv(output_path, index=False)

    print("\nDataset downloaded successfully!")
    print(f"Saved to: {output_path}")

    return df


if __name__ == "__main__":

    df = load_house_price_data()

    print("\n===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)

    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())

    print("\n===== FIRST FIVE ROWS =====")
    print(df.head())

    print("\n===== DATA TYPES =====")
    print(df.dtypes)

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== STATISTICAL SUMMARY =====")
    print(df.describe())
