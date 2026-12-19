import json
import re

from tool_result_utils import unwrap_tool_result


def extract_retrieval_calls(trace):
    """Extract successful RAG calls from the agent trace."""

    retrieval_calls = []

    for call in trace:

        if call["tool"] != "search_knowledge":
            continue

        if not call["success"]:
            continue

        result = unwrap_tool_result(call["result"])

        if not isinstance(result, dict):
            continue

        if "error" in result:
            continue

        retrieval_calls.append({
            "query": call["arguments"]["query"],
            "chunks": result["results"]
        })

    return retrieval_calls

def evaluate_retrieval(
    retrieved_chunks,
    reference_evidence,
    k=3
):
    """Calculate deterministic retrieval metrics."""

    if k < 1:
        raise ValueError("k must be positive.")

    relevant_ids = {
        chunk["chunk_id"]
        for chunk in reference_evidence
    }

    if not relevant_ids:
        raise ValueError("No reference evidence.")

    retrieved_ids = [
        chunk["chunk_id"]
        for chunk in retrieved_chunks[:k]
    ]

    matched = set(retrieved_ids) & relevant_ids

    precision = len(matched) / k

    recall = len(matched) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant_ids:

            reciprocal_rank = 1 / rank
            break

    return {
        "k": k,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit_at_k": bool(matched),
        "retrieved_ids": retrieved_ids,
        "matched_ids": sorted(matched),
        "missing_ids": sorted(
            relevant_ids - matched
        ),
        "non_reference_ids": sorted(
            set(retrieved_ids) - relevant_ids
        )
    }


def evaluate_citations(report, retrieved_chunks):
    """Check whether cited chunk IDs were retrieved."""

    if isinstance(report, str):
        answer_text = report
    else:
        answer_text = json.dumps(
            report,
            ensure_ascii=False
        )

    cited_ids = set(
        re.findall(
            r"\b[a-z][a-z0-9_]*_\d+\b",
            answer_text
        )
    )

    retrieved_ids = {
        chunk["chunk_id"]
        for chunk in retrieved_chunks
    }

    valid_ids = cited_ids & retrieved_ids

    return {
        "cited_ids": sorted(cited_ids),
        "valid_ids": sorted(valid_ids),
        "unretrieved_ids": sorted(
            cited_ids - retrieved_ids
        ),
        "citation_validity": (
            len(valid_ids) / len(cited_ids)
            if cited_ids else None
        ),
        "has_citations": bool(cited_ids)
    }


def evaluate_rag(task, reference, agent_result):
    """Evaluate retrieval and citation behavior."""

    if "retrieval" not in task["evaluation_types"]:
        return {
            "status": "not_applicable"
        }

    reference_evidence = reference["reference_evidence"]

    if not reference_evidence:
        return {
            "status": "pending_evidence"
        }

    calls = extract_retrieval_calls(
        agent_result["trace"]
    )

    query_results = []

    unique_chunks = {}

    for call in calls:

        metrics = evaluate_retrieval(
            call["chunks"],
            reference_evidence,
            k=3
        )

        query_results.append({
            "query": call["query"],
            **metrics
        })

        for chunk in call["chunks"]:

            unique_chunks[chunk["chunk_id"]] = chunk

    relevant_ids = {
        chunk["chunk_id"]
        for chunk in reference_evidence
    }

    retrieved_ids = set(unique_chunks)

    matched = retrieved_ids & relevant_ids

    coverage = len(matched) / len(relevant_ids)

    citations = evaluate_citations(
        agent_result["report"],
        list(unique_chunks.values())
    )

    return {
        "status": "evaluated",
        "task_id": task["task_id"],
        "retrieval_calls": len(calls),
        "query_results": query_results,
        "evidence_coverage": coverage,
        "matched_evidence_ids": sorted(matched),
        "missing_evidence_ids": sorted(
            relevant_ids - matched
        ),
        "retrieved_evidence": list(
            unique_chunks.values()
        ),
        "citations": citations
    }
