import asyncio

import pytest
import pytest_asyncio
from fastmcp import Client
from nio import RoomMessageText, RoomSendResponse, SyncResponse

from matrix_bot_mcp import mcp


async def send_text(client, room_id, body, relates_to=None):
    content = {"msgtype": "m.text", "body": body}
    if relates_to is not None:
        content["m.relates_to"] = relates_to
    response = await client.room_send(
        room_id=room_id,
        message_type="m.room.message",
        content=content,
    )
    assert isinstance(response, RoomSendResponse), response
    return response.event_id


def thread_relation(event_id):
    return {
        "rel_type": "m.thread",
        "event_id": event_id,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": event_id},
    }


@pytest_asyncio.fixture
async def mcp_client(bot, synapse_url, room_id, monkeypatch):
    monkeypatch.setenv("HOMESERVER", synapse_url)
    monkeypatch.setenv("USER_ID", bot.user_id)
    monkeypatch.setenv("ROOM_ID", room_id)
    monkeypatch.setenv("ACCESS_TOKEN", bot.access_token)
    monkeypatch.setenv("DEVICE_ID", bot.device_id)
    for name in ("BOT_NAME", "AVATAR_URI"):
        monkeypatch.delenv(name, raising=False)
    async with Client(mcp) as client:
        yield client


async def collect_messages(client, room_id, messages, count):
    async with asyncio.timeout(15):
        while len(messages) < count:
            sync_response = await client.sync(timeout=1000)
            assert isinstance(sync_response, SyncResponse), sync_response
            room = sync_response.rooms.join.get(room_id)
            if room is not None:
                messages.update(
                    (event.event_id, event)
                    for event in room.timeline.events
                    if isinstance(event, RoomMessageText)
                )


@pytest.mark.asyncio
async def test_ask_user_waits_for_matching_thread_reply(
    alice, bot, room_id, mcp_client
):
    answer_task = asyncio.create_task(
        mcp_client.call_tool("ask_user", {"question": "What is your favourite colour?"})
    )
    try:
        messages = {}
        await collect_messages(alice, room_id, messages, 1)

        assert len(messages) == 1, messages
        question = next(iter(messages.values()))
        unrelated_message_id = await send_text(alice, room_id, "Unrelated message")
        await send_text(
            alice,
            room_id,
            "Not a threaded answer",
            relates_to={"m.in_reply_to": {"event_id": question.event_id}},
        )
        await send_text(
            alice,
            room_id,
            "Another thread",
            relates_to=thread_relation(unrelated_message_id),
        )
        await send_text(
            bot,
            room_id,
            "Bot-authored thread reply",
            relates_to=thread_relation(question.event_id),
        )

        expected_message_count = 5
        await collect_messages(alice, room_id, messages, expected_message_count)
        assert len(messages) == expected_message_count, messages
        done, _ = await asyncio.wait({answer_task}, timeout=0.2)
        assert not done, "ask_user returned before Alice's threaded reply"

        await send_text(
            alice,
            room_id,
            "Rebecca purple",
            relates_to=thread_relation(question.event_id),
        )
        result = await asyncio.wait_for(answer_task, timeout=15)
        assert result.data == "Rebecca purple"
    finally:
        if not answer_task.done():
            answer_task.cancel()
        await asyncio.gather(answer_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_overlapping_questions_receive_their_own_thread_replies(
    alice, room_id, mcp_client
):
    messages = {}
    async with asyncio.timeout(15), asyncio.TaskGroup() as tasks:
        first = tasks.create_task(
            mcp_client.call_tool("ask_user", {"question": "First question?"})
        )
        await collect_messages(alice, room_id, messages, 1)
        second = tasks.create_task(
            mcp_client.call_tool("ask_user", {"question": "Second question?"})
        )
        await mcp_client.call_tool("notify_user", {"message": "An update"})
        await collect_messages(alice, room_id, messages, 3)
        event_ids = {event.body: event.event_id for event in messages.values()}
        assert set(event_ids) == {"First question?", "Second question?", "An update"}

        await send_text(
            alice,
            room_id,
            "Second answer",
            thread_relation(event_ids["Second question?"]),
        )
        assert (await second).data == "Second answer"
        assert not first.done()
        await send_text(
            alice,
            room_id,
            "First answer",
            thread_relation(event_ids["First question?"]),
        )
        assert (await first).data == "First answer"
