from pathlib import Path
import pandas as pd

REQUIRED_LABEL_COLUMNS = {"label", "attack_cat"}


def _clean(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.columns = [str(column).strip() for column in data.columns]
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].replace(r"^\s*$", pd.NA, regex=True)
    return data


def validate_unsw(data: pd.DataFrame) -> tuple[bool, str]:
    missing = REQUIRED_LABEL_COLUMNS - set(data.columns)
    if missing:
        return False, f"Missing required UNSW-NB15 columns: {', '.join(sorted(missing))}"
    labels = set(pd.to_numeric(data["label"], errors="coerce").dropna().unique())
    if not labels.issubset({0, 1}) or not labels:
        return False, "The label column is invalid; expected binary values 0 and 1."
    return True, "Valid UNSW-NB15 structure detected."


def load_csv(path: Path) -> tuple[pd.DataFrame | None, str]:
    try:
        data = pd.read_csv(path)
        data = _clean(data)
        valid, message = validate_unsw(data)
        return (data if valid else None), message
    except Exception as exc:
        return None, f"Could not read {path.name}: {exc}"


def load_local_dataset(data_dir: Path) -> dict:
    result = {"training": None, "testing": None, "combined": None, "messages": []}
    for kind, filename in (("training", "UNSW_NB15_training-set.csv"), ("testing", "UNSW_NB15_testing-set.csv")):
        path = data_dir / filename
        if path.exists():
            data, message = load_csv(path)
            result[kind] = data
            result["messages"].append(f"{filename}: {message}")
    frames = [frame for frame in (result["training"], result["testing"]) if frame is not None]
    if frames:
        result["combined"] = pd.concat(frames, ignore_index=True)
    return result


def save_upload(uploaded_file, data_dir: Path) -> tuple[pd.DataFrame | None, str]:
    name = uploaded_file.name.strip().lower()
    if "training" in name:
        target_name = "UNSW_NB15_training-set.csv"
    elif "testing" in name:
        target_name = "UNSW_NB15_testing-set.csv"
    else:
        return None, "Rename or upload the file using its official name containing 'training-set' or 'testing-set'."

    target = data_dir / target_name
    target.write_bytes(uploaded_file.getvalue())
    data, message = load_csv(target)
    if data is None:
        target.unlink(missing_ok=True)
    return data, message


def numeric_columns(data: pd.DataFrame) -> list[str]:
    return [
        column for column in data.select_dtypes(include="number").columns
        if column.lower() not in {"id", "label"}
        and data[column].notna().sum() > 0
    ]


def missing_report(data: pd.DataFrame) -> pd.DataFrame:
    counts = data.isna().sum()
    result = pd.DataFrame({"Column": counts.index, "Missing Values": counts.values})
    result["Missing %"] = (result["Missing Values"] / len(data) * 100).round(3)
    return result.sort_values("Missing Values", ascending=False)
