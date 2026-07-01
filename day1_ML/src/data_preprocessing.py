"""
Day 1 - ML Level
Data preprocessing pipeline for the customer churn dataset.

Handles:
 - missing value checks / imputation
 - categorical encoding (One-Hot)
 - numerical feature scaling (StandardScaler)
 - train/test split (stratified on target)

Usage:
    from data_preprocessing import load_and_preprocess
    X_train, X_test, y_train, y_test, feature_names, preprocessor = load_and_preprocess()
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from feature_engineering import engineer_features

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    CURRENT_DIR,
    "..",
    "data",
    "customer_churn_data.csv"
)
TARGET = "churn"
ID_COL = "customer_id"

NUMERIC_FEATURES = [
    "age", "tenure_days", "sessions_last_30d", "avg_session_duration_min",
    "pages_viewed_per_session", "cart_abandon_rate", "total_purchases_last_year",
    "total_spend_last_year", "days_since_last_purchase", "email_open_rate",
    "support_tickets_last_year", "discount_usage_rate", "wishlist_items",
    "avg_spend_per_purchase", "engagement_score", "is_inactive_60d",
    "purchase_frequency", "ticket_to_purchase_ratio",
]
CATEGORICAL_FEATURES = [
    "region", "device_type", "acquisition_channel", "loyalty_tier",
]


def load_raw_data(path=None):
    if path is None:
        path = DATA_PATH
    df = pd.read_csv(path)
    return df


def report_missing_values(df: pd.DataFrame):
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("No missing values detected in the dataset.")
    else:
        print("Missing values per column:\n", missing)
    return missing


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def load_and_preprocess(path=None, test_size=0.2, random_state=42):
    if path is None:
        path = DATA_PATH

    df = load_raw_data(path)
    df = load_raw_data(path)
    report_missing_values(df)
    df = engineer_features(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    cat_feature_names = preprocessor.named_transformers_["cat"]["onehot"] \
        .get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    feature_names = NUMERIC_FEATURES + cat_feature_names

    return X_train, X_test, y_train.values, y_test.values, feature_names, preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_names, _ = load_and_preprocess()
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Number of engineered features:", len(feature_names))
    print("Train churn rate: %.3f | Test churn rate: %.3f" %
          (y_train.mean(), y_test.mean()))
