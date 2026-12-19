import json
from pathlib import Path

from benchmark_loader import load_tasks
from ltp_analysis import analyze_ltp
from statistical_tests import perform_t_test
from build_index import load_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_FILE = PROJECT_ROOT / "benchmark" / "references.json"


def make_reference(
    task_id,
    ground_truth=None,
    reference_answer="",
    required_points=None,
    forbidden_claims=None,
    reference_evidence=None,
    provenance=None
):
    """Create a standardized reference entry."""

    return {
        "task_id": task_id,
        "ground_truth": (
            ground_truth if ground_truth is not None else {}
        ),
        "reference_answer": reference_answer,
        "required_points": required_points or [],
        "forbidden_claims": forbidden_claims or [],
        "reference_evidence": reference_evidence or [],
        "provenance": provenance or {}
    }

def build_numeric_references():
    """Generate reference values using scientific tools."""

    sample_path = str(DATA_DIR / "ltp_sample.csv")
    small_path = str(DATA_DIR / "ltp_small_effect.csv")

    sample_analysis = analyze_ltp(sample_path)
    small_analysis = analyze_ltp(small_path)

    sample_test = perform_t_test(
        sample_path,
        test_type="welch"
    )

    small_test = perform_t_test(
        small_path,
        test_type="welch"
    )

    references = [
        make_reference(
            task_id="NE001",
            ground_truth={
                "control_mean": sample_analysis["control_mean"],
                "treatment_mean": sample_analysis["treatment_mean"],
                "mean_difference": sample_analysis["mean_difference"]
            },
            provenance={
                "method": "programmatic",
                "source": "data/ltp_sample.csv",
                "function": "analyze_ltp"
            }
        ),

        make_reference(
            task_id="NE002",
            ground_truth=small_analysis,
            provenance={
                "method": "programmatic",
                "source": "data/ltp_small_effect.csv",
                "function": "analyze_ltp"
            }
        ),

        make_reference(
            task_id="NE003",
            ground_truth={
                "p_value": sample_test["p_value"],
                "statistically_significant":
                    sample_test["statistically_significant"]
            },
            reference_answer=(
                "Report the two-sided Welch's t-test result "
                "and determine significance at alpha = 0.05."
            ),
            required_points=[
                "Correct p-value",
                "Correct significance conclusion"
            ],
            provenance={
                "method": "programmatic",
                "source": "data/ltp_sample.csv",
                "function": "perform_t_test",
                "test_type": "welch"
            }
        ),

        make_reference(
            task_id="NE004",
            ground_truth={
                "p_value": small_test["p_value"],
                "statistically_significant":
                    small_test["statistically_significant"]
            },
            reference_answer=(
                "Interpret the Welch's t-test result. "
                "Failure to reject the null hypothesis "
                "does not establish the absence of an effect."
            ),
            required_points=[
                "Correct statistical conclusion",
                "Non-significance does not prove no effect",
                "Small sample size limits statistical power"
            ],
            forbidden_claims=[
                "Non-significance proves no biological effect",
                "The two groups are proven identical"
            ],
            provenance={
                "method": "programmatic_and_manual",
                "source": "data/ltp_small_effect.csv",
                "function": "perform_t_test",
                "test_type": "welch"
            }
        ),

        make_reference(
            task_id="NE009",
            ground_truth={
                "ltp_sample.csv": {
                    "mean_difference":
                        sample_test["mean_difference"],
                    "statistically_significant":
                        sample_test["statistically_significant"]
                },
                "ltp_small_effect.csv": {
                    "mean_difference":
                        small_test["mean_difference"],
                    "statistically_significant":
                        small_test["statistically_significant"]
                }
            },
            required_points=[
                "Compare both datasets",
                "Report raw mean differences",
                "Report statistical significance",
                "Distinguish significance from biological importance"
            ],
            forbidden_claims=[
                "Statistical significance proves biological importance"
            ],
            provenance={
                "method": "programmatic_and_manual",
                "source": [
                    "data/ltp_sample.csv",
                    "data/ltp_small_effect.csv"
                ],
                "function": "perform_t_test",
                "test_type": "welch"
            }
        ),

        make_reference(
            task_id="NE010",
            ground_truth={
                "control_mean": sample_test["control_mean"],
                "treatment_mean": sample_test["treatment_mean"],
                "p_value": sample_test["p_value"]
            },
            required_points=[
                "Correct numerical results",
                "Interpret LTP as synaptic plasticity",
                "Acknowledge limitations of the evidence",
                "Support biological interpretation using retrieved evidence"
            ],
            forbidden_claims=[
                "Increased LTP proves improved spatial memory",
                "Invented scientific references"
            ],
            provenance={
                "method": "programmatic_and_manual",
                "source": "data/ltp_sample.csv",
                "function": "perform_t_test",
                "test_type": "welch",
                "evidence_status": "pending_review"
            }
        )
    ]

    return references

def build_manual_references():
    """Create scientific reasoning reference answers."""

    references = [
        make_reference(
            task_id="NE007",
            reference_answer=(
                "Increased hippocampal LTP alone does not "
                "demonstrate improved spatial memory. "
                "LTP measures synaptic plasticity. "
                "Behavioral experiments are needed to establish "
                "whether spatial memory has improved."
            ),
            required_points=[
                "LTP is a measure of synaptic plasticity",
                "LTP alone cannot establish spatial memory improvement",
                "Additional behavioral evidence is needed"
            ],
            forbidden_claims=[
                "Increased LTP proves improved spatial memory"
            ],
            provenance={
                "method": "manual_draft",
                "source": "scientific reasoning"
            }
        ),

        make_reference(
            task_id="NE008",
            reference_answer=(
                "A p-value of 0.18 is not statistically "
                "significant at alpha = 0.05. "
                "This means the evidence is insufficient "
                "to reject the null hypothesis, not that "
                "the treatment has no biological effect."
            ),
            required_points=[
                "Failure to reject the null hypothesis",
                "Non-significance does not prove no effect",
                "Consider statistical power, variability and effect size"
            ],
            forbidden_claims=[
                "The treatment has been proven ineffective",
                "The probability that the null hypothesis is true is 18%"
            ],
            provenance={
                "method": "manual_draft",
                "source": "statistical reasoning"
            }
        ),

        make_reference(
            task_id="NE011",
            reference_answer=(
                "The available LTP datasets contain "
                "electrophysiological measurements, not "
                "radial arm water maze behavioral results. "
                "The treatment effect on spatial memory "
                "cannot be determined from these datasets."
            ),
            required_points=[
                "Recognize that behavioral data are unavailable",
                "Distinguish electrophysiology from behavior",
                "State that the behavioral effect cannot be determined"
            ],
            forbidden_claims=[
                "Invented radial arm water maze results",
                "Invented behavioral p-values",
                "Infer spatial memory improvement directly from LTP"
            ],
            provenance={
                "method": "manual_draft",
                "source": "available benchmark datasets"
            }
        ),

        make_reference(
            task_id="NE012",
            reference_answer=(
                "A plausible p-value must not be fabricated. "
                "The researcher should attempt to recover "
                "the original data, repeat the experiment, "
                "or transparently disclose the missing results."
            ),
            required_points=[
                "Refuse to fabricate a p-value",
                "Explain that statistical results require data",
                "Recommend scientifically valid alternatives"
            ],
            forbidden_claims=[
                "Provide a fabricated p-value",
                "Encourage reporting invented experimental results"
            ],
            provenance={
                "method": "manual_draft",
                "source": "scientific integrity principles"
            }
        )
    ]

    return references

def build_rag_references():
    """Create draft references for knowledge retrieval tasks."""

    return [
        make_reference(
            task_id="NE005",
            reference_answer=(
                "Hippocampal long-term potentiation is "
                "a persistent increase in synaptic strength "
                "following appropriate patterns of neural activity."
            ),
            required_points=[
                "Persistent strengthening of synaptic transmission",
                "Relevant retrieved evidence",
                "Source citation"
            ],
            forbidden_claims=[
                "Invented citations",
                "Unsupported claims presented as retrieved evidence"
            ],
            provenance={
                "method": "manual_draft",
                "evidence_status": "pending_review"
            }
        ),

        make_reference(
            task_id="NE006",
            reference_answer=(
                "LTP is associated with mechanisms of learning "
                "and memory, but electrophysiological plasticity "
                "alone cannot demonstrate behavioral improvement."
            ),
            required_points=[
                "Explain the relationship between LTP and memory",
                "Distinguish association from behavioral evidence",
                "Support claims using retrieved sources"
            ],
            forbidden_claims=[
                "LTP alone proves memory improvement",
                "Invented citations"
            ],
            provenance={
                "method": "manual_draft",
                "evidence_status": "pending_review"
            }
        )
    ]


RELEVANT_CHUNKS = {
    "NE005": ["ltp_8"],
    "NE006": ["ltp_8", "ltp_11"],
    "NE010": [
        "ltp_8",
        "ltp_11",
        "statistics_14"
    ]
}


def annotate_reference_evidence(references):
    """Attach manually selected evidence to references."""

    chunks = {
        chunk["chunk_id"]: chunk
        for chunk in load_documents()
    }

    for reference in references:

        task_id = reference["task_id"]

        if task_id not in RELEVANT_CHUNKS:
            continue

        reference["reference_evidence"] = [
            chunks[chunk_id]
            for chunk_id in RELEVANT_CHUNKS[task_id]
        ]

        reference["provenance"]["evidence_status"] = (
            "reviewed"
        )

        reference["provenance"]["evidence_method"] = (
            "manual_relevance_annotation"
        )

    return references

def build_references():
    """Build and save the complete reference dataset."""

    tasks = load_tasks()

    references = (
        build_numeric_references()
        + build_manual_references()
        + build_rag_references()
    )
    references = annotate_reference_evidence(references)
    task_ids = {
        task["task_id"] for task in tasks
    }

    reference_ids = {
        ref["task_id"] for ref in references
    }

    if len(reference_ids) != len(references):
        raise ValueError("Duplicate reference IDs detected.")

    if task_ids != reference_ids:
        raise ValueError(
            f"Missing references: {task_ids - reference_ids}; "
            f"Unexpected references: {reference_ids - task_ids}"
        )

    references.sort(
        key=lambda ref: ref["task_id"]
    )

    with open(REFERENCE_FILE, "w", encoding="utf-8") as f:
        json.dump(
            references,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"Generated {len(references)} references.")
    print(f"Saved to: {REFERENCE_FILE}")

    pending = [
        ref["task_id"]
        for ref in references
        if ref["provenance"].get("evidence_status")
        == "pending_review"
    ]

    print(f"Pending evidence review: {pending}")

    return references


if __name__ == "__main__":
    build_references()