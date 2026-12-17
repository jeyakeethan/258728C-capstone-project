import numpy as np
import pandas as pd


TIME_FEATURES = [
    "hour", "day_of_week", "day_of_year", "month",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]

UNISOLAR_EXOGENOUS = ["Ghi", "CloudOpacity", "AirTemperature", "RelativeHumidity"]

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], errors="coerce")
    out["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    out["day_of_week"] = ts.dt.dayofweek
    out["day_of_year"] = ts.dt.dayofyear
    out["month"] = ts.dt.month
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    return out

def weather_only_feature_columns(df: pd.DataFrame):
    """UNISOLAR deployment features available from a weather forecast API.

    Target-history lags are intentionally excluded so a future hour can be
    predicted without accidentally using future observed solar generation.
    """
    exogenous = [
        c for c in UNISOLAR_EXOGENOUS
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    return exogenous + [
        c for c in TIME_FEATURES
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
