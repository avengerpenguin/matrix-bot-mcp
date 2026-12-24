import asyncio

import pytest
from langchain_core.messages import AIMessage
from nio import (
    RoomMessageText,
    RoomSendResponse,
    SyncResponse,
)


@pytest.mark.asyncio
async def test_ask_user_messages_user(agent, alice, room_id):
    agent_task = asyncio.create_task(
        agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Ask the user what their favourite colour is.",
                    },
                ],
            }
        )
    )

    try:
        messages = []
        async with asyncio.timeout(60):
            while not messages:
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages = [
                    event
                    for event in sync_response.rooms.join[room_id].timeline.events
                    if isinstance(event, RoomMessageText)
                ]

        assert len(messages) == 1, messages
        body = messages[0].body.casefold()
        assert "favourite" in body or "favorite" in body, body
        assert "colour" in body or "color" in body, body
    finally:
        if not agent_task.done():
            agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_ask_user_receives_user_response(agent, alice, room_id):
    agent_task = asyncio.create_task(
        agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Ask the user what their favourite colour is. When they "
                            "answer, tell me which colour they chose. Do not guess."
                        ),
                    },
                ]
            }
        )
    )

    try:
        messages = []
        async with asyncio.timeout(60):
            while not messages:
                if agent_task.done():
                    pytest.fail(
                        "Agent completed without asking the user: "
                        f"{agent_task.result()}"
                    )
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                if room_id not in sync_response.rooms.join:
                    continue
                messages = [
                    event
                    for event in sync_response.rooms.join[room_id].timeline.events
                    if isinstance(event, RoomMessageText)
                ]

        assert len(messages) == 1, messages
        message = messages[0]
        body = message.body.casefold()
        assert "favourite" in body or "favorite" in body, body
        assert "colour" in body or "color" in body, body

        send_response = await alice.room_send(
            room_id=room_id,
            message_type="m.room.message",
            content={
                "msgtype": "m.text",
                "body": "My favourite colour is purple.",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": message.event_id,
                    "is_falling_back": True,
                    "m.in_reply_to": {"event_id": message.event_id},
                },
            },
        )
        assert isinstance(send_response, RoomSendResponse), send_response

        agent_result = await asyncio.wait_for(agent_task, timeout=60)
        agent_response = agent_result["messages"][-1]
        assert isinstance(agent_response, AIMessage), agent_response
        answer = agent_response.content.casefold()
        assert "purple" in answer, answer
    finally:
        if not agent_task.done():
            agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)
