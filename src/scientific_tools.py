from ltp_analysis import analyze_ltp
from statistical_tests import perform_t_test


ALLOWED_FILES = {
    "data/ltp_sample.csv",
    "data/ltp_small_effect.csv"
}


TOOLS = [
    {
        "type": "function",
        "name": "analyze_ltp",
        "description": (
            "Calculate descriptive statistics for "
            "hippocampal LTP data, including group means, "
            "mean difference, and sample sizes. "
            "Does not perform significance testing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "enum": sorted(ALLOWED_FILES),
                    "description": "LTP dataset to analyze."
                }
            },
            "required": ["file_path"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "perform_t_test",
        "description": (
            "Perform a two-sided independent-samples "
            "t-test on hippocampal LTP data. "
            "Returns descriptive statistics, t-statistic, "
            "and p-value. Prefer Welch's t-test unless "
            "equal population variances are justified."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "enum": sorted(ALLOWED_FILES),
                    "description": "LTP dataset to test."
                },
                "test_type": {
                    "type": "string",
                    "enum": ["welch", "student"],
                    "description": "Type of t-test."
                }
            },
            "required": ["file_path", "test_type"],
            "additionalProperties": False
        },
        "strict": True
    }
]


TOOL_REGISTRY = {
    "analyze_ltp": analyze_ltp,
    "perform_t_test": perform_t_test
}


def execute_tool(name: str, arguments: dict) -> dict:
    """Validate and execute a registered scientific tool."""

    if name not in TOOL_REGISTRY:
        return {"error": "Unknown tool."}

    if not isinstance(arguments, dict):
        return {"error": "Invalid arguments."}

    file_path = arguments.get("file_path")

    if (
        not isinstance(file_path, str)
        or file_path not in ALLOWED_FILES
    ):
        return {"error": "Dataset is not permitted."}

    try:
        function = TOOL_REGISTRY[name]

        return function(**arguments)

    except (TypeError, ValueError, KeyError, OSError) as error:
        return {
            "error": str(error),
            "tool": name
        }
