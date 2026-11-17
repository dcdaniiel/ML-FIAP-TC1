import numpy as np

from churn.data import clean, split
from churn.features import FEATURE_COLUMNS, build_preprocessor


def test_feature_columns_cover_all_inputs(raw_df):
    X = clean(raw_df).drop(columns=["Churn"])
    assert sorted(FEATURE_COLUMNS) == sorted(X.columns)


def test_preprocessor_outputs_numbers_and_ignores_new_categories(raw_df):
    X_train, X_test, _, _ = split(clean(raw_df))
    preprocessor = build_preprocessor().fit(X_train)

    X_new = X_test.copy()
    X_new.loc[X_new.index[0], "PaymentMethod"] = "Pix"  # categoria nunca vista
    encoded = preprocessor.transform(X_new)

    assert encoded.shape[0] == len(X_new)
    assert not np.isnan(encoded).any()
