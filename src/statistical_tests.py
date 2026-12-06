import math

import pandas as pd
from scipy.stats import ttest_ind

from ltp_analysis import analyze_ltp


def perform_t_test(
    file_path: str,
    test_type: str = "welch"
) -> dict:
    """Perform a two-sided independent-samples t-test on LTP data."""

    # Reuse the existing dataset validation.
    analysis = analyze_ltp(file_path)

    df = pd.read_csv(file_path)

    control = df.loc[
        df["group"] == "Control", "ltp_120min"
    ].to_numpy(dtype=float)

    treatment = df.loc[
        df["group"] == "Treatment", "ltp_120min"
    ].to_numpy(dtype=float)

    if len(control) < 2 or len(treatment) < 2:
        raise ValueError(
            "Each group must contain at least two animals."
        )

    if test_type not in {"welch", "student"}:
        raise ValueError("Unsupported t-test type.")

    equal_var = test_type == "student"

    test_result = ttest_ind(
        treatment,
        control,
        equal_var=equal_var,
        alternative="two-sided"
    )

    p_value = float(test_result.pvalue)
    t_statistic = float(test_result.statistic)

    if not (
        math.isfinite(p_value)
        and math.isfinite(t_statistic)
    ):
        raise ValueError("Invalid statistical test result.")

    return {
        **analysis,
        "test_type": test_type,
        "alternative": "two-sided",
        "t_statistic": round(t_statistic, 6),
        "p_value": p_value,
        "alpha": 0.05,
        "statistically_significant": p_value < 0.05
    }


def main():
    import json

    result = perform_t_test(
        "data/ltp_sample.csv",
        test_type="welch"
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
