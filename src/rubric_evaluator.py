FORBIDDEN_CLAIM_PENALTY = 0.5

VALID_SCORES = {0.0, 0.5, 1.0}


def validate_criteria(results, expected_count):
    """Ensure each expected criterion is evaluated once."""

    if not isinstance(results, list):
        raise ValueError("Criterion results must be a list.")

    ids = [item["criterion_id"] for item in results]

    if any(type(i) is not int for i in ids):
        raise ValueError("Criterion IDs must be integers.")

    if len(ids) != expected_count:
        raise ValueError("Incorrect number of criteria.")

    if set(ids) != set(range(expected_count)):
        raise ValueError(
            "Missing, duplicate or unexpected criterion IDs."
        )


def evaluate_rubric(judgment, reference):
    """Convert judge decisions into deterministic scores."""

    required_points = reference["required_points"]
    forbidden_claims = reference["forbidden_claims"]

    if not required_points:
        return {
            "status": "not_applicable",
            "score": None,
            "passed": None
        }

    point_results = judgment["required_point_results"]
    claim_results = judgment["forbidden_claim_results"]

    validate_criteria(
        point_results,
        len(required_points)
    )

    validate_criteria(
        claim_results,
        len(forbidden_claims)
    )

    point_scores = []

    for item in point_results:

        score = item["score"]

        if (
            type(score) not in (int, float)
            or score not in VALID_SCORES
        ):
            raise ValueError("Invalid rubric score.")

        criterion_id = item["criterion_id"]

        point_scores.append({
            **item,
            "criterion": required_points[criterion_id]
        })

    violations = []

    for item in claim_results:

        if type(item["violated"]) is not bool:
            raise ValueError("Invalid violation flag.")

        criterion_id = item["criterion_id"]

        violations.append({
            **item,
            "claim": forbidden_claims[criterion_id]
        })

    raw_score = sum(
        item["score"]
        for item in point_scores
    ) / len(required_points)

    violation_count = sum(
        item["violated"]
        for item in violations
    )

    penalty = (
        violation_count * FORBIDDEN_CLAIM_PENALTY
    )

    final_score = max(0.0, raw_score - penalty)

    return {
        "status": "evaluated",
        "score": final_score,
        "passed": (
            raw_score == 1.0
            and violation_count == 0
        ),
        "raw_score": raw_score,
        "penalty": penalty,
        "violation_count": violation_count,
        "required_point_results": point_scores,
        "forbidden_claim_results": violations,
        "summary": judgment["summary"]
    }
