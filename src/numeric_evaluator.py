import math


FIELD_TOLERANCES = {
    "control_mean": {
        "abs_tol": 0.05,
        "rel_tol": 0.0
    },
    "treatment_mean": {
        "abs_tol": 0.05,
        "rel_tol": 0.0
    },
    "mean_difference": {
        "abs_tol": 0.05,
        "rel_tol": 0.0
    },
    "p_value": {
        "abs_tol": 1e-6,
        "rel_tol": 0.05
    }
}

ALPHA = 0.05


def evaluate_field(field, actual, expected):
    """Evaluate one numerical or boolean field."""

    result = {
        "field": field,
        "expected": expected,
        "actual": actual,
        "passed": False,
        "absolute_error": None,
        "reason": ""
    }

    # Boolean values require exact matching.
    if isinstance(expected, bool):

        passed = (
            isinstance(actual, bool)
            and actual == expected
        )

        result["passed"] = passed
        result["reason"] = (
            "exact_match" if passed
            else "boolean_mismatch"
        )

        return result

    # Integer values, such as sample sizes.
    if isinstance(expected, int):

        passed = (
            type(actual) is int
            and actual == expected
        )

        result["passed"] = passed
        result["reason"] = (
            "exact_match" if passed
            else "integer_mismatch"
        )

        return result

    # Continuous numerical values.
    if isinstance(expected, float):

        if (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
        ):
            result["reason"] = "invalid_numeric_type"
            return result

        if not math.isfinite(actual):
            result["reason"] = "non_finite_value"
            return result

        if not math.isfinite(expected):
            raise ValueError("Invalid ground truth.")

        if field == "p_value":
            if not 0 <= actual <= 1:
                result["reason"] = "invalid_p_value"
                return result

            if not 0 <= expected <= 1:
                raise ValueError("Invalid reference p-value.")

        tolerance = FIELD_TOLERANCES.get(field)

        if tolerance is None:
            raise ValueError(
                f"No tolerance configured for {field}"
            )

        result["absolute_error"] = abs(actual - expected)

        passed = math.isclose(
            actual,
            expected,
            abs_tol=tolerance["abs_tol"],
            rel_tol=tolerance["rel_tol"]
        )

        if not passed:
            result["reason"] = "outside_tolerance"
            return result

        # Preserve the statistical significance boundary.
        if field == "p_value":

            if (actual < ALPHA) != (expected < ALPHA):
                result["reason"] = "significance_boundary_mismatch"
                return result

        result["passed"] = True
        result["reason"] = "within_tolerance"

        return result

    raise ValueError(
        f"Unsupported reference type for {field}"
    )


def evaluate_fields(actual, expected, path=""):
    """Recursively evaluate all expected fields."""

    results = []

    for field, expected_value in expected.items():

        field_path = (
            f"{path}.{field}" if path else field
        )

        field_exists = field in actual
        actual_value = actual.get(field)

        # Recursively handle nested dictionaries.
        if isinstance(expected_value, dict):

            nested_actual = (
                actual_value
                if isinstance(actual_value, dict)
                else {}
            )

            nested_results = evaluate_fields(
                nested_actual,
                expected_value,
                path=field_path
            )

            results.extend(nested_results)

        else:

            # Handle missing fields.
            if not field_exists:

                result = {
                    "field": field_path,
                    "expected": expected_value,
                    "actual": None,
                    "passed": False,
                    "absolute_error": None,
                    "reason": "missing_field"
                }

            else:

                result = evaluate_field(
                    field,
                    actual_value,
                    expected_value
                )

                result["field"] = field_path

            results.append(result)

    return results


def evaluate_numeric(actual, expected):
    """Evaluate a complete numerical answer."""

    if not isinstance(expected, dict):
        raise ValueError(
            "Ground truth must be a dictionary."
        )

    if not expected:
        return {
            "status": "not_applicable",
            "score": None,
            "passed": None,
            "correct_fields": 0,
            "total_fields": 0,
            "field_results": []
        }

    if not isinstance(actual, dict):
        actual = {}

    field_results = evaluate_fields(
        actual,
        expected
    )

    total_fields = len(field_results)

    if total_fields == 0:
        raise ValueError(
            "Ground truth contains no evaluable fields."
        )

    correct_fields = sum(
        result["passed"]
        for result in field_results
    )

    score = correct_fields / total_fields

    return {
        "status": "evaluated",
        "score": score,
        "passed": correct_fields == total_fields,
        "correct_fields": correct_fields,
        "total_fields": total_fields,
        "field_results": field_results
    }
