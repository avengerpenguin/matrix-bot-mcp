import asyncio
import os

from fastmcp import FastMCP
from nio import (
    AsyncClient,
    JoinedRoomsResponse,
    LoginResponse,
    RoomCreateResponse,
    RoomGetStateResponse,
    RoomMessageText,
    RoomPreset,
    RoomSendResponse,
    SyncResponse,
)

mcp = FastMCP("Matrix Bot MCP 🕵🏻‍♀️🤖🛠️")

_login_cache: dict[tuple[str, str], LoginResponse] = {}
_login_locks: dict[tuple[str, str], asyncio.Lock] = {}
_room_cache: dict[tuple[str, str, str], str] = {}
_room_locks: dict[tuple[str, str, str], asyncio.Lock] = {}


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
        await matrix_login(client, user_id)
        room_id = await get_room_id(client)
        response = await client.room_send(
            room_id=room_id,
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
        await matrix_login(client, user_id)
        sync_response = await client.sync(timeout=0)
        if not isinstance(sync_response, SyncResponse):
            raise RuntimeError(f"Failed to sync Matrix messages: {sync_response}")
        since = sync_response.next_batch

        room_id = await get_room_id(client)

        response = await client.room_send(
            room_id=room_id,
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

            room = sync_response.rooms.join.get(room_id)
            if room is None:
                continue

            for event in room.timeline.events:
                if (
                    not isinstance(event, RoomMessageText)
                    or event.sender == client.user_id
                ):
                    continue
                relation = event.source.get("content", {}).get("m.relates_to", {})
                if (
                    relation.get("rel_type") == "m.thread"
                    and relation.get("event_id") == response.event_id
                ):
                    return event.body
    finally:
        await client.close()


async def matrix_login(client: AsyncClient, user_id: str) -> None:
    if "ACCESS_TOKEN" in os.environ:
        client.restore_login(
            user_id=user_id,
            device_id=os.environ["DEVICE_ID"],
            access_token=os.environ["ACCESS_TOKEN"],
        )
        return

    key = (client.homeserver, user_id)
    async with _login_locks.setdefault(key, asyncio.Lock()):
        session = _login_cache.get(key)
        if session is not None:
            client.restore_login(
                user_id=session.user_id,
                device_id=session.device_id,
                access_token=session.access_token,
            )
            return

        response = await client.login(os.environ["BOT_PASSWORD"])
        if not isinstance(response, LoginResponse):
            raise RuntimeError(f"Failed to log in to Matrix: {response}")
        _login_cache[key] = response


async def get_room_id(client: AsyncClient) -> str:
    if "ROOM_ID" in os.environ:
        return os.environ["ROOM_ID"]

    key = (client.homeserver, client.user_id, os.environ["MY_MATRIX_ID"])
    async with _room_locks.setdefault(key, asyncio.Lock()):
        if key not in _room_cache:
            _room_cache[key] = await get_or_create_dm_room(client)
        return _room_cache[key]


async def get_or_create_dm_room(client: AsyncClient) -> str:
    operator_id = os.environ["MY_MATRIX_ID"]
    rooms_response = await client.joined_rooms()
    if not isinstance(rooms_response, JoinedRoomsResponse):
        raise RuntimeError(f"Failed to list joined Matrix rooms: {rooms_response}")

    for room_id in rooms_response.rooms:
        state_response = await client.room_get_state(room_id)
        if not isinstance(state_response, RoomGetStateResponse):
            raise RuntimeError(
                f"Failed to read Matrix room {room_id}: {state_response}"
            )

        state = {
            (event["type"], event["state_key"]): event["content"]
            for event in state_response.events
        }
        if state.get(("m.room.join_rules", ""), {}).get("join_rule") != "invite":
            continue
        history = state.get(("m.room.history_visibility", ""), {})
        if history.get("history_visibility") == "world_readable":
            continue

        members = {
            user_id
            for (event_type, user_id), content in state.items()
            if event_type == "m.room.member"
            and content.get("membership") in ("join", "invite")
        }
        if members == {client.user_id, operator_id}:
            return room_id

    response = await client.room_create(
        is_direct=True,
        invite=[operator_id],
        preset=RoomPreset.private_chat,
    )
    if not isinstance(response, RoomCreateResponse):
        raise RuntimeError(f"Failed to create Matrix DM: {response}")
    return response.room_id
