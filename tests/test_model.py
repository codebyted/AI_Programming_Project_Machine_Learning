import numpy as np
import pandas as pd

from app import create_features, forecast_future, train_model


def make_prices(n=120, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"Date": dates, "Close": close})


def test_features_do_not_use_same_day_close():
    prices = make_prices()
    base = create_features(prices)

    changed = prices.copy()
    changed.loc[changed.index[-1], "Close"] += 50  # move only the last close
    after = create_features(changed)

    feature_cols = [c for c in base.columns if c not in ("Date", "Close")]
    pd.testing.assert_frame_equal(base[feature_cols], after[feature_cols])


def test_forecast_returns_requested_business_days():
    feats = create_features(make_prices())
    model, *_, feature_cols = train_model(feats)

    future = forecast_future(feats[["Date", "Close"]], model, feature_cols, n_days=5)

    assert len(future) == 5
    assert future["Date"].min() > feats["Date"].max()
    assert (future["Date"].dt.day_of_week < 5).all()
    assert future["Predicted_Close"].notna().all()


def test_forecast_follows_a_rising_trend():
    # A steady uptrend: a model trained on raw prices would flatline at the
    # training maximum; the return-based model should keep climbing.
    dates = pd.bdate_range("2024-01-01", periods=150)
    prices = pd.DataFrame({"Date": dates, "Close": 100 + np.arange(150, dtype=float)})
    feats = create_features(prices)
    model, X_test, y_test, y_pred_test, feature_cols = train_model(feats)

    future = forecast_future(feats[["Date", "Close"]], model, feature_cols, n_days=5)

    assert future["Predicted_Close"].iloc[-1] > feats["Close"].iloc[-1]
    assert abs(y_pred_test - y_test.to_numpy()).mean() < 1.0
