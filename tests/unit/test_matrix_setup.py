import asyncio
from unittest.mock import create_autospec

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from nio import (
    AsyncClient,
    JoinedRoomsError,
    JoinedRoomsResponse,
    JoinResponse,
    LoginError,
    LoginResponse,
    ProfileSetAvatarResponse,
    ProfileSetDisplayNameResponse,
    RoomCreateError,
    RoomCreateResponse,
    RoomGetStateError,
    RoomMessageText,
    RoomPreset,
    RoomSendError,
    RoomSendResponse,
    SyncError,
    SyncResponse,
    UploadResponse,
)

import matrix_bot_mcp


def make_client():
    client = create_autospec(AsyncClient, instance=True)
    client.user_id = "@bot:test"
    client.login.return_value = LoginResponse("@bot:test", "device", "token")
    client.room_send.return_value = RoomSendResponse("$message", "!room:test")
    return client


@pytest.fixture
def matrix_client(monkeypatch):
    client = make_client()
    monkeypatch.setattr(matrix_bot_mcp, "AsyncClient", lambda *_: client)
    monkeypatch.setenv("HOMESERVER", "https://matrix.test")
    monkeypatch.setenv("USER_ID", "@bot:test")
    monkeypatch.setenv("BOT_PASSWORD", "test-password")
    monkeypatch.setenv("ROOM_ID", "!room:test")
    for name in ("ACCESS_TOKEN", "MY_MATRIX_ID", "BOT_NAME", "AVATAR_URI"):
        monkeypatch.delenv(name, raising=False)
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("use_token", [False, True], ids=["password", "token"])
async def test_notify_uses_explicit_room(matrix_client, monkeypatch, use_token):
    if use_token:
        monkeypatch.setenv("ACCESS_TOKEN", "test-token")
        monkeypatch.setenv("DEVICE_ID", "test-device")

    async with Client(matrix_bot_mcp.mcp) as mcp_client:
        if use_token:
            matrix_client.restore_login.assert_called_once_with(
                user_id="@bot:test", device_id="test-device", access_token="test-token"
            )
            matrix_client.login.assert_not_awaited()
        else:
            matrix_client.login.assert_awaited_once_with("test-password")
            matrix_client.restore_login.assert_not_called()
        matrix_client.joined_rooms.assert_not_awaited()
        matrix_client.room_send.assert_not_awaited()

        await mcp_client.call_tool("notify_user", {"message": "Update"})
        matrix_client.room_send.assert_awaited_once_with(
            room_id="!room:test",
            message_type="m.room.message",
            content={"msgtype": "m.text", "body": "Update"},
        )
        matrix_client.close.assert_not_awaited()
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_closes_client_on_login_failure(matrix_client):
    matrix_client.login.return_value = LoginError("Invalid credentials", "M_FORBIDDEN")

    with pytest.raises(RuntimeError, match="Failed to log in to Matrix"):
        async with matrix_bot_mcp.app_lifespan(matrix_bot_mcp.mcp):
            pytest.fail("Lifespan started despite a failed login")

    matrix_client.sync.assert_not_awaited()
    matrix_client.room_send.assert_not_awaited()
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "response", "error"),
    [
        ("joined_rooms", JoinedRoomsError("Unavailable"), "Failed to list joined"),
        (
            "room_get_state",
            RoomGetStateError("Unavailable"),
            "Failed to read Matrix room",
        ),
        ("room_create", RoomCreateError("Forbidden"), "Failed to create Matrix DM"),
    ],
)
async def test_dm_setup_reports_matrix_error(
    matrix_client, monkeypatch, method, response, error
):
    monkeypatch.delenv("ROOM_ID")
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse(
        ["!room:test"] if method == "room_get_state" else []
    )
    getattr(matrix_client, method).return_value = response

    with pytest.raises(RuntimeError, match=error):
        async with matrix_bot_mcp.app_lifespan(matrix_bot_mcp.mcp):
            pytest.fail("Lifespan started despite a failed room lookup")

    if method != "room_create":
        matrix_client.room_create.assert_not_awaited()
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_dm_reuses_invited_and_joined_room_without_leaving_others(
    bot, fresh_bot, alice, monkeypatch
):
    monkeypatch.setenv("MY_MATRIX_ID", fresh_bot.user_id)
    group = await bot.room_create(invite=[fresh_bot.user_id, alice.user_id])
    assert isinstance(group, RoomCreateResponse), group
    group_join = await fresh_bot.join(group.room_id)
    assert isinstance(group_join, JoinResponse), group_join
    public = await bot.room_create(
        invite=[fresh_bot.user_id], preset=RoomPreset.public_chat
    )
    assert isinstance(public, RoomCreateResponse), public

    room_id = await matrix_bot_mcp.get_or_create_dm_room(bot)
    assert room_id not in {group.room_id, public.room_id}
    assert await matrix_bot_mcp.get_or_create_dm_room(bot) == room_id

    dm_join = await fresh_bot.join(room_id)
    assert isinstance(dm_join, JoinResponse), dm_join
    assert await matrix_bot_mcp.get_or_create_dm_room(bot) == room_id

    rooms = await bot.joined_rooms()
    assert isinstance(rooms, JoinedRoomsResponse), rooms
    assert {group.room_id, public.room_id, room_id} <= set(rooms.rooms)


@pytest.mark.asyncio
async def test_tools_share_password_session_and_dm(matrix_client, monkeypatch):
    monkeypatch.delenv("ROOM_ID")
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse([])
    matrix_client.room_create.return_value = RoomCreateResponse("!dm:test")
    matrix_client.room_send.return_value = RoomSendResponse("$question", "!dm:test")
    reply = RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "event_id": "$answer",
            "sender": "@operator:test",
            "origin_server_ts": 1,
            "content": {
                "msgtype": "m.text",
                "body": "Yes",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$question"},
            },
        }
    )
    initial_sync = SyncResponse.from_dict({"next_batch": "before"})
    reply_sync = SyncResponse.from_dict(
        {"next_batch": "after", "rooms": {"join": {"!dm:test": {}}}}
    )
    reply_sync.rooms.join["!dm:test"].timeline.events.append(reply)
    matrix_client.sync.side_effect = [initial_sync, reply_sync]

    async with Client(matrix_bot_mcp.mcp) as mcp_client:
        await mcp_client.call_tool("notify_user", {"message": "First update"})
        await mcp_client.call_tool("notify_user", {"message": "Second update"})
        result = await mcp_client.call_tool("ask_user", {"question": "Continue?"})
        assert result.data == "Yes"
        matrix_client.close.assert_not_awaited()

    matrix_client.login.assert_awaited_once_with("test-password")
    matrix_client.joined_rooms.assert_awaited_once()
    matrix_client.room_create.assert_awaited_once_with(
        is_direct=True, invite=["@operator:test"], preset=RoomPreset.private_chat
    )
    sends = matrix_client.room_send.await_args_list
    assert [call.kwargs["room_id"] for call in sends] == ["!dm:test"] * 3
    matrix_client.close.assert_awaited_once()
    matrix_client.sync.assert_any_await(timeout=0)
    matrix_client.sync.assert_any_await(timeout=30000, since="before")


@pytest.mark.asyncio
async def test_new_lifespan_repeats_setup(matrix_client, monkeypatch):
    second_client = make_client()
    instances = ((matrix_client, "!first:test"), (second_client, "!second:test"))
    clients = (client for client, _ in instances)
    monkeypatch.setattr(matrix_bot_mcp, "AsyncClient", lambda *_: next(clients))

    for client, room_id in instances:
        monkeypatch.setenv("ROOM_ID", room_id)
        async with Client(matrix_bot_mcp.mcp) as mcp_client:
            await mcp_client.call_tool("notify_user", {"message": "Update"})
            assert client.room_send.await_args.kwargs["room_id"] == room_id
        client.login.assert_awaited_once()
        client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["send", "sync"])
async def test_tool_failure_does_not_close_client(matrix_client, operation):
    successful_send = matrix_client.room_send.return_value
    async with Client(matrix_bot_mcp.mcp) as mcp_client:
        if operation == "send":
            matrix_client.room_send.return_value = RoomSendError("Unavailable")
            with pytest.raises(ToolError, match="Failed to send Matrix message"):
                await mcp_client.call_tool("notify_user", {"message": "Update"})
        else:
            matrix_client.sync.return_value = SyncError("Unavailable")
            with pytest.raises(ToolError, match="Failed to sync Matrix messages"):
                await mcp_client.call_tool("ask_user", {"question": "Continue?"})
        matrix_client.close.assert_not_awaited()
        matrix_client.room_send.return_value = successful_send
        await mcp_client.call_tool("notify_user", {"message": "Recovered"})
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_startup_cancellation_closes_client(matrix_client):
    starting = asyncio.Event()

    async def wait_for_login(*args):
        starting.set()
        await asyncio.Future()

    matrix_client.login.side_effect = wait_for_login

    async def start():
        async with matrix_bot_mcp.app_lifespan(matrix_bot_mcp.mcp):
            pytest.fail("Lifespan started without a completed login")

    startup = asyncio.create_task(start())
    try:
        await asyncio.wait_for(starting.wait(), timeout=2)
    finally:
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await startup
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_sets_profile_before_serving_tools(matrix_client, monkeypatch):
    monkeypatch.setenv("BOT_NAME", "Matrix test bot")
    monkeypatch.setenv("AVATAR_URI", "data:image/png;base64,YXZhdGFy")
    matrix_client.set_displayname.return_value = ProfileSetDisplayNameResponse()
    matrix_client.set_avatar.return_value = ProfileSetAvatarResponse()

    async def upload(data, *, content_type, filesize):
        assert data.read() == b"avatar"
        assert content_type == "image/png"
        assert filesize == len(b"avatar")
        return UploadResponse("mxc://test/avatar"), None

    matrix_client.upload.side_effect = upload
    async with Client(matrix_bot_mcp.mcp):
        matrix_client.set_displayname.assert_awaited_once_with("Matrix test bot")
        matrix_client.upload.assert_awaited_once()
        matrix_client.set_avatar.assert_awaited_once_with("mxc://test/avatar")
        matrix_client.close.assert_not_awaited()
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_avatar_aborts_startup(matrix_client, monkeypatch):
    monkeypatch.setenv("AVATAR_URI", "data:image/png;base64,!")
    with pytest.raises(ValueError, match="AVATAR_URI contains invalid base64 data"):
        async with matrix_bot_mcp.app_lifespan(matrix_bot_mcp.mcp):
            pytest.fail("Lifespan started with invalid avatar data")
    matrix_client.upload.assert_not_awaited()
    matrix_client.close.assert_awaited_once()
