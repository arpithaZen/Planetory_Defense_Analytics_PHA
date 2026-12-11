import numpy as np
import pandas as pd

BASE_FEATURES = ["H", "albedo", "e", "a", "i", "om", "w", "ma", "rms"]
ANGLE_FEATURES = ["om", "w", "ma"]
MODEL_FEATURES = ["H", "albedo", "e", "a", "i", "rms", "om_sin", "om_cos", "w_sin", "w_cos", "ma_sin", "ma_cos"]

def add_cyclical_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    for col in ANGLE_FEATURES:
        values = pd.to_numeric(x[col], errors="coerce")
        radians = np.deg2rad(values)
        x[f"{col}_sin"] = np.sin(radians)
        x[f"{col}_cos"] = np.cos(radians)
    return x[MODEL_FEATURES]

def valid_orbits(frame: pd.DataFrame) -> pd.Series:
    e = pd.to_numeric(frame["e"], errors="coerce")
    a = pd.to_numeric(frame["a"], errors="coerce")
    return e.ge(0) & a.gt(0)
