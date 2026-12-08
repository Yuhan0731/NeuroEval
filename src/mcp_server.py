from typing import Literal

from mcp.server.fastmcp import FastMCP

from scientific_tools import execute_tool


mcp = FastMCP("NeuroEval Neuroscience Server")


@mcp.tool()
def analyze_ltp(
    file_path: Literal[
        "data/ltp_sample.csv",
        "data/ltp_small_effect.csv"
    ]
) -> dict:
    """Calculate group means, mean difference, and sample sizes.

    Does not perform statistical significance testing.
    """

    return execute_tool(
        "analyze_ltp",
        {"file_path": file_path}
    )


@mcp.tool()
def perform_t_test(
    file_path: Literal[
        "data/ltp_sample.csv",
        "data/ltp_small_effect.csv"
    ],
    test_type: Literal["welch", "student"]
) -> dict:
    """Perform a two-sided independent-samples t-test.

    Returns descriptive statistics, t-statistic, and p-value.
    Prefer Welch's test unless equal variances are justified.
    """

    return execute_tool(
        "perform_t_test",
        {
            "file_path": file_path,
            "test_type": test_type
        }
    )


@mcp.tool()
def list_datasets() -> dict:
    """List available neuroscience datasets."""

    return {
        "datasets": [
            {
                "file_path": "data/ltp_sample.csv",
                "description": (
                    "Synthetic LTP dataset with a "
                    "large group mean difference."
                )
            },
            {
                "file_path": "data/ltp_small_effect.csv",
                "description": (
                    "Synthetic LTP dataset with a "
                    "small group mean difference."
                )
            }
        ]
    }

if __name__ == "__main__":
    mcp.run(transport="stdio")
