
import asyncio
import time

from benchmark_runner import (
    PROJECT_ROOT,
    save_json
)

from mcp_agent import configured_mcp_session
from tool_result_utils import unwrap_tool_result


REFERENCE_IDS = {
    "ltp_8",
    "ltp_11",
    "statistics_14"
}


BROAD_1 = (
    "hippocampal LTP norepinephrine interpretation "
    "limitations two-sided Welch t-test "
    "biological significance"
)

BROAD_2 = (
    "hippocampal LTP norepinephrine biological "
    "interpretation limitations small sample size "
    "two-sided Welch t-test"
)

FOCUSED_1 = (
    "Hippocampal long-term potentiation, "
    "synaptic plasticity, learning and memory"
)

FOCUSED_2 = (
    "Statistical significance versus biological "
    "importance and experimental limitations"
)


STRATEGIES = {
    "single_broad": [BROAD_1],
    "two_broad": [BROAD_1, BROAD_2],
    "decomposed": [FOCUSED_1, FOCUSED_2]
}


async def retrieve_query(session, query):

    started = time.perf_counter()

    response = await session.call_tool(
        "search_knowledge",
        arguments={"query": query}
    )

    if getattr(response, "isError", False):

        raise RuntimeError(
            f"Retrieval failed: {query}"
        )

    result = unwrap_tool_result(
        response.model_dump(mode="json")
    )

    if (
        not isinstance(result, dict)
        or "results" not in result
        or "error" in result
    ):

        raise RuntimeError(
            f"Invalid retrieval result: {result}"
        )

    return {
        "query": query,
        "results": result["results"],
        "latency_seconds": (
            time.perf_counter() - started
        )
    }


def evaluate_strategy(query_results):

    retrieved = {}

    total_returned = 0

    for query_result in query_results:

        for chunk in query_result["results"]:

            total_returned += 1

            retrieved[chunk["chunk_id"]] = chunk

    retrieved_ids = set(retrieved)

    matched = retrieved_ids & REFERENCE_IDS

    missing = REFERENCE_IDS - retrieved_ids

    return {
        "query_count": len(query_results),
        "total_returned_chunks": total_returned,
        "unique_chunks": len(retrieved_ids),
        "retrieved_ids": sorted(retrieved_ids),
        "matched_reference_ids": sorted(matched),
        "missing_reference_ids": sorted(missing),
        "evidence_coverage": (
            len(matched) / len(REFERENCE_IDS)
        ),
        "unique_evidence_precision": (
            len(matched) / len(retrieved_ids)
            if retrieved_ids else None
        ),
        "query_results": query_results
    }


async def main():

    output_dir = (
        PROJECT_ROOT / "outputs"
        / "analysis" / "retrieval_diagnostics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    query_cache = {}

    results = {}

    async with configured_mcp_session(
        ["search_knowledge"]
    ) as (session, tools):

        for name, queries in STRATEGIES.items():

            query_results = []

            for query in queries:

                if query not in query_cache:

                    query_cache[query] = (
                        await retrieve_query(
                            session, query
                        )
                    )

                query_results.append(
                    query_cache[query]
                )

            evaluation = evaluate_strategy(
                query_results
            )

            results[name] = evaluation

            print("\nStrategy:", name)

            print(
                "Coverage:",
                evaluation["evidence_coverage"]
            )

            print(
                "Retrieved:",
                evaluation["retrieved_ids"]
            )

            print(
                "Missing:",
                evaluation["missing_reference_ids"]
            )

            save_json(
                output_dir / "retrieval_results.json",
                results
            )


if __name__ == "__main__":
    asyncio.run(main())
