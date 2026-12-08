import numpy as np
import pandas as pd


def descriptive_stats(values) -> dict:
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna().astype(float)
    if series.empty:
        return {"count": 0, "mean": np.nan, "median": np.nan, "mode": np.nan,
                "variance": np.nan, "std": np.nan, "minimum": np.nan, "maximum": np.nan}
    modes = series.mode()
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "mode": float(modes.iloc[0]) if not modes.empty else np.nan,
        "variance": float(series.var(ddof=1)) if len(series) > 1 else 0.0,
        "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
        "minimum": float(series.min()),
        "maximum": float(series.max()),
    }


def quartiles(values) -> tuple[float, float, float]:
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if series.empty:
        return (np.nan, np.nan, np.nan)
    return tuple(float(value) for value in series.quantile([0.25, 0.5, 0.75]))
