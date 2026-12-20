import csv

from statistics import mean


def safe_mean(values):
    """Calculate mean while excluding unavailable values."""

    valid = [
        value for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def get_evaluations(results, name):
    """Collect successfully evaluated results."""

    return [
        row["evaluations"][name]
        for row in results
        if (
            name in row["evaluations"]
            and row["evaluations"][name]["status"]
            == "evaluated"
        )
    ]


def summarize_scores(results, name, evaluation_type):
    """Summarize an evaluator's scores and coverage."""

    evaluations = get_evaluations(results, name)

    expected = sum(
        evaluation_type in row["evaluation_types"]
        for row in results
    )

    passed = sum(
        e["passed"] for e in evaluations
    )

    return {
        "expected_tasks": expected,
        "evaluated_tasks": len(evaluations),
        "mean_score": safe_mean(
            [e["score"] for e in evaluations]
        ),
        "pass_rate": (
            passed / len(evaluations)
            if evaluations else None
        ),
        "end_to_end_pass_rate": (
            passed / expected
            if expected else None
        )
    }


def summarize_results(results):
    """Aggregate benchmark performance metrics."""

    numeric = get_evaluations(
        results, "numeric"
    )

    trajectory = get_evaluations(
        results, "trajectory"
    )

    rag = get_evaluations(
        results, "rag"
    )

    faithfulness = get_evaluations(
        results, "faithfulness"
    )

    correct_fields = sum(
        e["correct_fields"] for e in numeric
    )

    total_fields = sum(
        e["total_fields"] for e in numeric
    )

    queries = [
        query
        for evaluation in rag
        for query in evaluation["query_results"]
    ]

    completed_agents = [
        row["agent_result"]
        for row in results
        if (
            row["agent_result"] is not None
            and row["agent_result"]["status"]
            == "completed"
        )
    ]

    agent_metrics = [
        agent["metrics"]
        for agent in completed_agents
        if "metrics" in agent
    ]

    numeric_summary = summarize_scores(
        results, "numeric", "numeric"
    )

    numeric_summary["micro_accuracy"] = (
        correct_fields / total_fields
        if total_fields else None
    )

    numeric_summary["correct_fields"] = correct_fields
    numeric_summary["total_fields"] = total_fields

    return {
        "total_tasks": len(results),

        "reliability": {
            "agent_completed": len(completed_agents),
            "agent_completion_rate": (
                len(completed_agents) / len(results)
                if results else None
            ),
            "fully_evaluated_tasks": sum(
                row["status"] == "completed"
                for row in results
            ),
            "non_completed_tasks": [
                {
                    "task_id": row["task_id"],
                    "status": row["status"]
                }
                for row in results
                if row["status"] != "completed"
            ]
        },

        "numeric": numeric_summary,

        "scientific_rubric": summarize_scores(
            results, "rubric", "rubric"
        ),

        "trajectory": {
            **summarize_scores(
                results,
                "trajectory",
                "trajectory"
            ),
            "mean_tool_f1": safe_mean([
                e["tool_selection"]["f1"]
                for e in trajectory
            ]),
            "mean_execution_success_rate": safe_mean([
                e["execution"]["execution_success_rate"]
                for e in trajectory
            ])
        },

        "rag": {
            "expected_tasks": sum(
                "retrieval" in row["evaluation_types"]
                for row in results
            ),
            "evaluated_tasks": len(rag),
            "retrieval_queries": len(queries),

            "mean_precision_at_3": safe_mean([
                q["precision_at_k"] for q in queries
            ]),

            "mean_recall_at_3": safe_mean([
                q["recall_at_k"] for q in queries
            ]),

            "mrr": safe_mean([
                q["reciprocal_rank"] for q in queries
            ]),

            "mean_evidence_coverage": safe_mean([
                e["evidence_coverage"] for e in rag
            ]),

            "mean_citation_validity": safe_mean([
                e["citations"]["citation_validity"]
                for e in rag
            ]),

            "tasks_with_citations": sum(
                e["citations"]["has_citations"]
                for e in rag
            ),

            "faithfulness_evaluated_tasks": len(
                faithfulness
            ),

            "mean_faithfulness": safe_mean([
                e["faithfulness"]
                for e in faithfulness
            ]),

            "mean_citation_support": safe_mean([
                e["citation_support"]
                for e in faithfulness
            ])
        },

        "efficiency": {
            "mean_agent_latency_seconds": safe_mean([
                m["latency_seconds"]
                for m in agent_metrics
            ]),

            "mean_agent_api_calls": safe_mean([
                m["api_calls"]
                for m in agent_metrics
            ]),

            "mean_tool_calls": safe_mean([
                m["tool_calls"]
                for m in agent_metrics
            ]),

            "mean_agent_tokens": safe_mean([
                m["total_tokens"]
                for m in agent_metrics
                if m["usage_complete"]
            ]),

            "total_benchmark_latency_seconds": sum(
                row["total_latency_seconds"]
                for row in results
                if row["total_latency_seconds"] is not None
            )
        }
    }


def export_summary_csv(results, output_path):
    """Export one row per benchmark task."""

    columns = [
        "task_id",
        "category",
        "difficulty",
        "status",
        "numeric_score",
        "rubric_score",
        "trajectory_score",
        "evidence_coverage",
        "citation_validity",
        "faithfulness",
        "agent_api_calls",
        "tool_calls",
        "agent_tokens",
        "agent_latency_seconds",
        "total_latency_seconds"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()

        for row in results:

            evaluations = row["evaluations"]

            agent = row["agent_result"] or {}

            metrics = agent.get("metrics", {})

            rag = evaluations.get("rag", {})

            writer.writerow({
                "task_id": row["task_id"],
                "category": row["category"],
                "difficulty": row["difficulty"],
                "status": row["status"],

                "numeric_score": evaluations.get(
                    "numeric", {}
                ).get("score"),

                "rubric_score": evaluations.get(
                    "rubric", {}
                ).get("score"),

                "trajectory_score": evaluations.get(
                    "trajectory", {}
                ).get("score"),

                "evidence_coverage": rag.get(
                    "evidence_coverage"
                ),

                "citation_validity": rag.get(
                    "citations", {}
                ).get("citation_validity"),

                "faithfulness": evaluations.get(
                    "faithfulness", {}
                ).get("faithfulness"),

                "agent_api_calls": metrics.get(
                    "api_calls"
                ),

                "tool_calls": metrics.get(
                    "tool_calls"
                ),

                "agent_tokens": (
                    metrics.get("total_tokens")
                    if metrics.get("usage_complete")
                    else None
                ),

                "agent_latency_seconds": metrics.get(
                    "latency_seconds"
                ),

                "total_latency_seconds": row[
                    "total_latency_seconds"
                ]
            })
