import pandas as pd


def detect_zscore(data: pd.DataFrame, feature: str, warning_threshold: float,
                  anomaly_threshold: float) -> pd.DataFrame:
    values = pd.to_numeric(data[feature], errors="coerce")
    mean = values.mean()
    std = values.std(ddof=1)
    zscores = ((values - mean) / std) if pd.notna(std) and std != 0 else pd.Series(0.0, index=data.index)

    result = pd.DataFrame(index=data.index)
    result["session_id"] = data["id"] if "id" in data.columns else data.index.astype(str)
    result["feature"] = feature
    result["actual_value"] = values
    result["z_score"] = zscores
    absolute_z = zscores.abs()
    result["category"] = "Normal"
    result.loc[absolute_z >= warning_threshold, "category"] = "Warning"
    result.loc[absolute_z >= anomaly_threshold, "category"] = "High Anomaly"
    result["reason"] = result["z_score"].apply(
        lambda z: "|z| is below the warning threshold" if abs(z) < warning_threshold
        else ("|z| meets or exceeds the high-anomaly threshold" if abs(z) >= anomaly_threshold
              else "|z| meets or exceeds the warning threshold")
    )
    result["actual_label"] = pd.to_numeric(data["label"], errors="coerce") if "label" in data else None
    return result
