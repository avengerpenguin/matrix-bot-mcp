from fastmcp import FastMCP


mcp = FastMCP("Matrix Bot MCP 🕵🏻‍♀️🤖🛠️")


@mcp.tool
def ask_user(str) -> int:
    """
    Ask the user a question or get a clarification from them.
    Use in cases where you need an answer.
    """
    raise NotImplementedError
