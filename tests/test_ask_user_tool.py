import asyncio

import pytest
from nio import RoomMessageText, RoomSendResponse, SyncResponse

from matrix_bot_mcp import ask_user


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


@pytest.mark.asyncio
async def test_ask_user_waits_for_matching_thread_reply(
    alice,
    bot,
    synapse_url,
    room_id,
    monkeypatch,
):
    monkeypatch.setenv("HOMESERVER", synapse_url)
    monkeypatch.setenv("USER_ID", bot.user_id)
    monkeypatch.setenv("ROOM_ID", room_id)
    monkeypatch.setenv("ACCESS_TOKEN", bot.access_token)
    monkeypatch.setenv("DEVICE_ID", bot.device_id)

    answer_task = asyncio.create_task(ask_user("What is your favourite colour?"))
    try:
        messages = {}
        async with asyncio.timeout(15):
            while not messages:
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages.update(
                    {
                        event.event_id: event
                        for event in sync_response.rooms.join[
                            room_id
                        ].timeline.events
                        if isinstance(event, RoomMessageText)
                    }
                )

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
        async with asyncio.timeout(15):
            while len(messages) < expected_message_count:
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages.update(
                    {
                        event.event_id: event
                        for event in sync_response.rooms.join[
                            room_id
                        ].timeline.events
                        if isinstance(event, RoomMessageText)
                    }
                )

        assert len(messages) == expected_message_count, messages
        done, _ = await asyncio.wait({answer_task}, timeout=0.2)
        assert not done, "ask_user returned before Alice's threaded reply"

        await send_text(
            alice,
            room_id,
            "Rebecca purple",
            relates_to=thread_relation(question.event_id),
        )
        assert await asyncio.wait_for(answer_task, timeout=15) == "Rebecca purple"
    finally:
        if not answer_task.done():
            answer_task.cancel()
        await asyncio.gather(answer_task, return_exceptions=True)