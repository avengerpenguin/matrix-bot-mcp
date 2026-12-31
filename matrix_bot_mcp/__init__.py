import base64
import os
from io import BytesIO

from fastmcp import Context, FastMCP
from fastmcp.server.lifespan import lifespan
from nio import (
    AsyncClient,
    JoinedRoomsResponse,
    LoginResponse,
    ProfileSetAvatarResponse,
    ProfileSetDisplayNameResponse,
    RoomCreateResponse,
    RoomGetStateResponse,
    RoomMessageText,
    RoomPreset,
    RoomSendResponse,
    SyncResponse,
    UploadResponse,
)


@lifespan
async def app_lifespan(server):
    user_id = os.environ["USER_ID"]
    client = AsyncClient(os.environ["HOMESERVER"], user_id)
    try:
        if "ACCESS_TOKEN" in os.environ:
            client.restore_login(
                user_id=user_id,
                device_id=os.environ["DEVICE_ID"],
                access_token=os.environ["ACCESS_TOKEN"],
            )
        else:
            response = await client.login(os.environ["BOT_PASSWORD"])
            if not isinstance(response, LoginResponse):
                raise RuntimeError(f"Failed to log in to Matrix: {response}")

        await _configure_profile(client)
        room_id = await get_room_id(client)

        yield {
            "client": client,
            "room_id": room_id,
        }
    finally:
        await client.close()


async def _configure_profile(client: AsyncClient) -> None:
    if "BOT_NAME" in os.environ:
        display_name = await client.set_displayname(os.environ["BOT_NAME"])
        if not isinstance(display_name, ProfileSetDisplayNameResponse):
            raise RuntimeError(f"Failed to set Matrix display name: {display_name}")

    if "AVATAR_URI" in os.environ:
        header, separator, payload = os.environ["AVATAR_URI"].partition(",")
        if (
            not separator
            or not header.startswith("data:")
            or not header.endswith(";base64")
        ):
            raise ValueError("AVATAR_URI must be a base64 data URI")
        try:
            avatar = base64.b64decode(payload, validate=True)
        except ValueError as exc:
            raise ValueError("AVATAR_URI contains invalid base64 data") from exc
        content_type = header.removeprefix("data:").removesuffix(";base64")
        with BytesIO(avatar) as data:
            upload, _ = await client.upload(
                data,
                content_type=content_type or "application/octet-stream",
                filesize=len(avatar),
            )
        if not isinstance(upload, UploadResponse):
            raise RuntimeError(f"Failed to upload Matrix avatar: {upload}")
        avatar_result = await client.set_avatar(upload.content_uri)
        if not isinstance(avatar_result, ProfileSetAvatarResponse):
            raise RuntimeError(f"Failed to set Matrix avatar: {avatar_result}")


mcp = FastMCP("Matrix Bot MCP 🕵🏻‍♀️🤖🛠️", lifespan=app_lifespan)


@mcp.tool
async def notify_user(ctx: Context, message: str) -> None:
    """
    Send a notification to the user to let them know something.
    Use this in cases where you don't need a reply, but you would like to give the
    user an FYI or an update on something.
    """
    client = ctx.lifespan_context["client"]
    room_id = ctx.lifespan_context["room_id"]
    response = await client.room_send(
        room_id=room_id,
        message_type="m.room.message",
        content={"msgtype": "m.text", "body": message},
    )
    if not isinstance(response, RoomSendResponse):
        raise RuntimeError(f"Failed to send Matrix message: {response}")


@mcp.tool
async def ask_user(ctx: Context, question: str) -> str:
    """
    Ask the user a question or get a clarification from them.
    Use in cases where you need an answer.
    """
    client = ctx.lifespan_context["client"]
    room_id = ctx.lifespan_context["room_id"]
    sync_response = await client.sync(timeout=0)
    if not isinstance(sync_response, SyncResponse):
        raise RuntimeError(f"Failed to sync Matrix messages: {sync_response}")
    since = sync_response.next_batch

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
            if not isinstance(event, RoomMessageText) or event.sender == client.user_id:
                continue
            relation = event.source.get("content", {}).get("m.relates_to", {})
            if (
                relation.get("rel_type") == "m.thread"
                and relation.get("event_id") == response.event_id
            ):
                return event.body


async def get_room_id(client: AsyncClient) -> str:
    if "ROOM_ID" in os.environ:
        return os.environ["ROOM_ID"]

    return await get_or_create_dm_room(client)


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
