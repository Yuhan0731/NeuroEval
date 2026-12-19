import json


def unwrap_tool_result(result):
    """Decode JSON payloads wrapped in MCP text content."""

    if not isinstance(result, dict):
        return result

    content = result.get("content")

    if isinstance(content, list) and len(content) == 1:

        item = content[0]

        if item.get("type") == "text":

            try:
                return json.loads(item["text"])

            except (json.JSONDecodeError, KeyError):
                return result

    return result
