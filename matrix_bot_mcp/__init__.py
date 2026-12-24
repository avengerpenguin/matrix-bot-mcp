import os

from fastmcp import FastMCP
from nio import AsyncClient, RoomMessageText, RoomSendResponse, SyncResponse

mcp = FastMCP("Matrix Bot MCP 🕵🏻‍♀️🤖🛠️")


@mcp.tool
async def notify_user(message: str) -> None:
    """
    Send a notification to the user to let them know something.
    Use this in cases where you don't need a reply, but you would like to give the
    user an FYI or an update on something.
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
            content={"msgtype": "m.text", "body": message},
        )
        if not isinstance(response, RoomSendResponse):
            raise RuntimeError(f"Failed to send Matrix message: {response}")
    finally:
        await client.close()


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
        sync_response = await client.sync(timeout=0)
        if not isinstance(sync_response, SyncResponse):
            raise RuntimeError(f"Failed to sync Matrix messages: {sync_response}")
        since = sync_response.next_batch

        response = await client.room_send(
            room_id=os.environ["ROOM_ID"],
            message_type="m.room.message",
            content={"msgtype": "m.text", "body": question},
        )
        if not isinstance(response, RoomSendResponse):
            raise RuntimeError(f"Failed to send Matrix message: {response}")

        while True:
            sync_response = await client.sync(timeout=30000, since=since)
            if not isinstance(sync_response, SyncResponse):
                raise RuntimeError(f"Failed to sync Matrix messages: {sync_response}")
            since = sync_response.next_batch

            room = sync_response.rooms.join.get(os.environ["ROOM_ID"])
            if room is None:
                continue

            for event in room.timeline.events:
                if not isinstance(event, RoomMessageText) or event.sender == user_id:
                    continue
                relation = event.source.get("content", {}).get("m.relates_to", {})
                if (
                    relation.get("rel_type") == "m.thread"
                    and relation.get("event_id") == response.event_id
                ):
                    return event.body
    finally:
        await client.close()
