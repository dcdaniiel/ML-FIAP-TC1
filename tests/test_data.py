import pandas as pd

from churn.data import clean, save_processed, split


def test_clean_fills_total_charges_and_drops_id(raw_df):
    df = clean(raw_df)
    assert "customerID" not in df.columns
    assert df["TotalCharges"].dtype == float
    assert df.isna().sum().sum() == 0
    assert (df.loc[raw_df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_clean_maps_target_to_binary(raw_df):
    df = clean(raw_df)
    assert set(df["Churn"].unique()) <= {0, 1}
    assert df["Churn"].sum() == (raw_df["Churn"] == "Yes").sum()


def test_split_is_stratified_and_reproducible(raw_df):
    df = clean(raw_df)
    X_train, X_test, y_train, y_test = split(df, test_size=0.2, seed=42)
    assert len(X_test) == 40 and len(X_train) == 160
    assert "Churn" not in X_train.columns
    assert abs(y_train.mean() - y_test.mean()) < 0.03
    again = split(df, test_size=0.2, seed=42)
    assert list(again[1].index) == list(X_test.index)


def test_clean_works_without_target_column(raw_df):
    features_only = raw_df.drop(columns=["Churn"])
    cleaned = clean(features_only)
    assert "Churn" not in cleaned.columns
    assert "customerID" not in cleaned.columns
    assert cleaned["TotalCharges"].dtype == float


def test_save_processed_roundtrip(raw_df, tmp_path):
    df = clean(raw_df)
    path = save_processed(df, tmp_path / "processed" / "clean.csv")
    assert pd.read_csv(path).shape == df.shape
