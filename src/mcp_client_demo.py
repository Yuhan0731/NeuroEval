import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent


SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=[str(PROJECT_ROOT / "src/mcp_server.py")],
    cwd=str(PROJECT_ROOT)
)


async def main():

    async with stdio_client(SERVER_PARAMS) as (read, write):

        async with ClientSession(read, write) as session:

            # Step 1: Initialize connection.
            await session.initialize()

            print("Connected to Neuroscience MCP Server.")

            # Step 2: Discover available tools.
            tools = await session.list_tools()

            print("\nAvailable tools:")

            for tool in tools.tools:

                print("\nTool:", tool.name)
                print("Description:", tool.description)

                print("Input schema:")
                print(json.dumps(tool.inputSchema, indent=2))

            # Step 3: Execute a tool through MCP.
            result = await session.call_tool(
                "perform_t_test",
                arguments={
                    "file_path": "data/ltp_sample.csv",
                    "test_type": "welch"
                }
            )

            print("\nTool result:")
            print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
