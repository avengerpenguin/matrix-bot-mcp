from unittest.mock import create_autospec

import pytest
from nio import (
    AsyncClient,
    JoinedRoomsError,
    JoinedRoomsResponse,
    JoinResponse,
    LoginError,
    LoginResponse,
    RoomCreateError,
    RoomCreateResponse,
    RoomGetStateError,
    RoomPreset,
    RoomSendResponse,
)

import matrix_bot_mcp


@pytest.fixture
def matrix_client(monkeypatch):
    client = create_autospec(AsyncClient, instance=True)
    monkeypatch.setattr(matrix_bot_mcp, "AsyncClient", lambda *_: client)
    monkeypatch.setenv("HOMESERVER", "https://matrix.test")
    monkeypatch.setenv("USER_ID", "@bot:test")
    monkeypatch.setenv("BOT_PASSWORD", "test-password")
    monkeypatch.delenv("ACCESS_TOKEN", raising=False)
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("use_token", [False, True], ids=["password", "token"])
async def test_notify_uses_explicit_room(matrix_client, monkeypatch, use_token):
    monkeypatch.setenv("ROOM_ID", "!room:test")
    monkeypatch.delenv("MY_MATRIX_ID", raising=False)
    if use_token:
        monkeypatch.setenv("ACCESS_TOKEN", "test-token")
        monkeypatch.setenv("DEVICE_ID", "test-device")
    matrix_client.login.return_value = LoginResponse("@bot:test", "new-device", "token")
    matrix_client.room_send.return_value = RoomSendResponse("$message", "!room:test")

    await matrix_bot_mcp.notify_user("Update")

    if use_token:
        matrix_client.restore_login.assert_called_once_with(
            user_id="@bot:test", device_id="test-device", access_token="test-token"
        )
        matrix_client.login.assert_not_awaited()
    else:
        matrix_client.login.assert_awaited_once_with("test-password")
        matrix_client.restore_login.assert_not_called()
    matrix_client.joined_rooms.assert_not_awaited()
    matrix_client.room_send.assert_awaited_once_with(
        room_id="!room:test",
        message_type="m.room.message",
        content={"msgtype": "m.text", "body": "Update"},
    )
    matrix_client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [matrix_bot_mcp.notify_user, matrix_bot_mcp.ask_user])
async def test_tools_close_client_on_login_failure(matrix_client, tool):
    matrix_client.login.return_value = LoginError("Invalid credentials", "M_FORBIDDEN")

    with pytest.raises(RuntimeError, match="Failed to log in to Matrix"):
        await tool("Message")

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
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse(
        ["!room:test"] if method == "room_get_state" else []
    )
    getattr(matrix_client, method).return_value = response

    with pytest.raises(RuntimeError, match=error):
        await matrix_bot_mcp.get_or_create_dm_room(matrix_client)

    if method != "room_create":
        matrix_client.room_create.assert_not_awaited()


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
