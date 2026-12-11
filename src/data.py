from pathlib import Path
import pandas as pd
from src.features import BASE_FEATURES, valid_orbits

def load_case(path: Path, target: str, sample_size=None, random_state=42):
    columns = list(dict.fromkeys(BASE_FEATURES + [target]))
    df = pd.read_csv(path, usecols=columns, low_memory=False)
    df = df.drop_duplicates().copy()
    df = df.loc[valid_orbits(df)]
    df = df.dropna(subset=[target])  # Never impute a target.
    for c in columns:
        if c not in {"pha"}:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if target == "pha":
        df[target] = df[target].astype(str).str.strip().str.upper().map({"Y": 1, "N": 0})
        df = df.dropna(subset=[target])
        df[target] = df[target].astype(int)
    else:
        df = df[df[target] > 0]
    if sample_size and len(df) > sample_size:
        if target == "pha":
            # Keep minority examples represented in the laptop-sized sample.
            parts = []
            for _, g in df.groupby(target):
                n = min(len(g), max(1, int(sample_size * (len(g) / len(df)))))
                parts.append(g.sample(n, random_state=random_state))
            df = pd.concat(parts, ignore_index=True)
            if len(df) > sample_size:
                df = df.sample(sample_size, random_state=random_state)
        else:
            df = df.sample(sample_size, random_state=random_state)
    return df
