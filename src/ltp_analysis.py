import pandas as pd


def analyze_ltp(file_path: str) -> dict:
    """Analyze LTP data from a CSV file."""

    df = pd.read_csv(file_path)


    required_columns = {"mouse_id", "group", "ltp_120min"}

    if not required_columns.issubset(df.columns):
        raise ValueError("CSV is missing required columns.")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["mouse_id"].duplicated().any():
        raise ValueError("Duplicate mouse IDs detected.")

    if set(df["group"]) != {"Control", "Treatment"}:
        raise ValueError("Expected Control and Treatment groups.")



    summary = df.groupby("group")["ltp_120min"].agg(
        ["mean", "std", "count"]
    )

    control_mean = float(summary.loc["Control", "mean"])
    treatment_mean = float(summary.loc["Treatment", "mean"])

    difference = treatment_mean - control_mean

    result = {
        "control_mean": round(control_mean, 2),
        "treatment_mean": round(treatment_mean, 2),
        "mean_difference": round(difference, 2),
        "n_control": int(summary.loc["Control", "count"]),
        "n_treatment": int(summary.loc["Treatment", "count"])
    }

    return result
