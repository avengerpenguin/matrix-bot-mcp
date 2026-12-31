import asyncio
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
    RoomGetStateResponse,
    RoomMessageText,
    RoomPreset,
    RoomSendResponse,
    SyncResponse,
)

import matrix_bot_mcp


@pytest.fixture(autouse=True)
def setup_caches(monkeypatch):
    for name in ("_login_cache", "_login_locks", "_room_cache", "_room_locks"):
        monkeypatch.setattr(matrix_bot_mcp, name, {})


def make_client(user_id="@bot:test", homeserver="https://matrix.test"):
    client = create_autospec(AsyncClient, instance=True)
    client.homeserver = homeserver
    client.user_id = user_id
    return client


@pytest.fixture
def matrix_client(monkeypatch):
    client = make_client()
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


@pytest.mark.asyncio
async def test_tools_share_password_session_and_dm(matrix_client, monkeypatch):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    clients = [matrix_client, make_client(), make_client()]
    client_iter = iter(clients)
    monkeypatch.setattr(matrix_bot_mcp, "AsyncClient", lambda *_: next(client_iter))
    for client in clients:
        client.user_id = "@canonical-bot:test"
        client.login.return_value = LoginResponse(
            "@canonical-bot:test", "new-device", "new-token"
        )
        client.joined_rooms.return_value = JoinedRoomsResponse([])
        client.room_create.return_value = RoomCreateResponse("!dm:test")
        client.room_send.return_value = RoomSendResponse("$question", "!dm:test")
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
    clients[2].sync.side_effect = [initial_sync, reply_sync]

    await matrix_bot_mcp.notify_user("First update")
    await matrix_bot_mcp.notify_user("Second update")
    assert await matrix_bot_mcp.ask_user("Continue?") == "Yes"

    matrix_client.login.assert_awaited_once_with("test-password")
    matrix_client.joined_rooms.assert_awaited_once()
    matrix_client.room_create.assert_awaited_once_with(
        is_direct=True, invite=["@operator:test"], preset=RoomPreset.private_chat
    )
    for client in clients[1:]:
        client.login.assert_not_awaited()
        client.restore_login.assert_called_once_with(
            user_id="@canonical-bot:test",
            device_id="new-device",
            access_token="new-token",
        )
        client.joined_rooms.assert_not_awaited()
        client.room_create.assert_not_awaited()
    for client in clients:
        assert client.room_send.call_args.kwargs["room_id"] == "!dm:test"
        client.close.assert_awaited_once()
    clients[2].sync.assert_any_await(timeout=0)
    clients[2].sync.assert_any_await(timeout=30000, since="before")


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["homeserver", "user_id"])
async def test_password_session_cache_is_scoped(matrix_client, setting):
    matrix_client.login.return_value = LoginResponse("@bot:test", "device", "token")
    await matrix_bot_mcp.matrix_login(matrix_client, "@bot:test")
    other = make_client(**{setting: "other"})
    other.login.return_value = LoginResponse("@other:test", "device", "other-token")

    await matrix_bot_mcp.matrix_login(other, other.user_id)
    await matrix_bot_mcp.matrix_login(matrix_client, "@bot:test")

    other.login.assert_awaited_once()
    other.restore_login.assert_not_called()
    matrix_client.login.assert_awaited_once()
    matrix_client.restore_login.assert_called_once_with(
        user_id="@bot:test", device_id="device", access_token="token"
    )


@pytest.mark.asyncio
async def test_explicit_configuration_overrides_caches(matrix_client, monkeypatch):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.login.return_value = LoginResponse("@bot:test", "device", "token")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse([])
    matrix_client.room_create.return_value = RoomCreateResponse("!dm:test")
    await matrix_bot_mcp.matrix_login(matrix_client, "@bot:test")
    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!dm:test"
    monkeypatch.setenv("ACCESS_TOKEN", "explicit-token")
    monkeypatch.setenv("DEVICE_ID", "explicit-device")
    monkeypatch.setenv("ROOM_ID", "!explicit:test")

    await matrix_bot_mcp.matrix_login(matrix_client, "@bot:test")
    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!explicit:test"

    matrix_client.restore_login.assert_called_once_with(
        user_id="@bot:test", device_id="explicit-device", access_token="explicit-token"
    )
    matrix_client.login.assert_awaited_once()
    matrix_client.joined_rooms.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["homeserver", "user_id", "operator_id"])
async def test_dm_cache_is_scoped(matrix_client, monkeypatch, setting):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse([])
    matrix_client.room_create.side_effect = [
        RoomCreateResponse("!first:test"),
        RoomCreateResponse("!second:test"),
    ]
    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!first:test"
    with monkeypatch.context() as changed:
        if setting == "operator_id":
            changed.setenv("MY_MATRIX_ID", "@other:test")
        else:
            changed.setattr(matrix_client, setting, "other")
        assert await matrix_bot_mcp.get_room_id(matrix_client) == "!second:test"
    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!first:test"
    assert matrix_client.room_create.await_count == 2


@pytest.mark.asyncio
async def test_discovered_dm_is_cached(matrix_client, monkeypatch):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    matrix_client.joined_rooms.return_value = JoinedRoomsResponse(["!existing:test"])
    matrix_client.room_get_state.return_value = RoomGetStateResponse(
        [
            {
                "type": "m.room.join_rules",
                "state_key": "",
                "content": {"join_rule": "invite"},
            },
            *[
                {
                    "type": "m.room.member",
                    "state_key": user_id,
                    "content": {"membership": "join"},
                }
                for user_id in ("@bot:test", "@operator:test")
            ],
        ],
        "!existing:test",
    )

    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!existing:test"
    assert await matrix_bot_mcp.get_room_id(matrix_client) == "!existing:test"

    matrix_client.joined_rooms.assert_awaited_once()
    matrix_client.room_get_state.assert_awaited_once_with("!existing:test")
    matrix_client.room_create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("setup", ["login", "room"])
async def test_overlapping_setup_runs_once(matrix_client, monkeypatch, setup):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    other = make_client()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed_response(*args, **kwargs):
        entered.set()
        await release.wait()
        if setup == "login":
            return LoginResponse("@bot:test", "device", "token")
        return RoomCreateResponse("!dm:test")

    for client in (matrix_client, other):
        client.joined_rooms.return_value = JoinedRoomsResponse([])
        getattr(
            client, "login" if setup == "login" else "room_create"
        ).side_effect = delayed_response

    async def configure(client):
        if setup == "login":
            return await matrix_bot_mcp.matrix_login(client, "@bot:test")
        return await matrix_bot_mcp.get_room_id(client)

    first = asyncio.create_task(configure(matrix_client))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = asyncio.create_task(configure(other))
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
    finally:
        for task in (first, second):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *[task for task in (first, second) if task is not None],
            return_exceptions=True,
        )

    if setup == "login":
        matrix_client.login.assert_awaited_once()
        other.login.assert_not_awaited()
        other.restore_login.assert_called_once_with(
            user_id="@bot:test", device_id="device", access_token="token"
        )
    else:
        assert results == ["!dm:test", "!dm:test"]
        matrix_client.room_create.assert_awaited_once()
        other.joined_rooms.assert_not_awaited()
        other.room_create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("setup", ["login", "room"])
async def test_failed_setup_can_be_retried(matrix_client, monkeypatch, setup):
    monkeypatch.delenv("ROOM_ID", raising=False)
    monkeypatch.setenv("MY_MATRIX_ID", "@operator:test")
    if setup == "login":
        matrix_client.login.side_effect = [
            LoginError("Invalid credentials", "M_FORBIDDEN"),
            LoginResponse("@bot:test", "device", "token"),
        ]
    else:
        matrix_client.joined_rooms.return_value = JoinedRoomsResponse([])
        matrix_client.room_create.side_effect = [
            RoomCreateError("Unavailable"),
            RoomCreateResponse("!dm:test"),
        ]

    async def configure():
        if setup == "login":
            return await matrix_bot_mcp.matrix_login(matrix_client, "@bot:test")
        return await matrix_bot_mcp.get_room_id(matrix_client)

    with pytest.raises(RuntimeError, match="Failed to"):
        await configure()
    await configure()
    await configure()

    method = matrix_client.login if setup == "login" else matrix_client.room_create
    assert method.await_count == 2
