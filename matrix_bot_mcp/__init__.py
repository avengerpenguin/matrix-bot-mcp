import os

from fastmcp import FastMCP
from nio import AsyncClient, RoomSendResponse

mcp = FastMCP("Matrix Bot MCP 🕵🏻‍♀️🤖🛠️")


@mcp.tool
async def ask_user(question: str) -> str:
    """
    Ask the user a question or get a clarification from them.
    Use in cases where you need an answer.
    """
    user_id = os.environ["USER_ID"]
    client = AsyncClient(os.environ["HOMESERVER"], user_id)
    try:
        client.restore_login(
            user_id=user_id,
            device_id=os.environ["DEVICE_ID"],
            access_token=os.environ["ACCESS_TOKEN"],
        )
        response = await client.room_send(
            room_id=os.environ["ROOM_ID"],
            message_type="m.room.message",
            content={"msgtype": "m.text", "body": question},
        )
        if not isinstance(response, RoomSendResponse):
            raise RuntimeError(f"Failed to send Matrix message: {response}")
        return response.event_id
    finally:
        await client.close()
