import pandas as pd


def evaluate(actual, predicted) -> dict:
    actual_series = pd.Series(actual).fillna(0).astype(int)
    predicted_series = pd.Series(predicted).fillna(0).astype(int)
    tp = int(((actual_series == 1) & (predicted_series == 1)).sum())
    tn = int(((actual_series == 0) & (predicted_series == 0)).sum())
    fp = int(((actual_series == 0) & (predicted_series == 1)).sum())
    fn = int(((actual_series == 1) & (predicted_series == 0)).sum())
    total = tp + tn + fp + fn
    return {
        "matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
