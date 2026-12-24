import pytest
from nio import (
    RoomMessageText,
    SyncResponse,
)


@pytest.mark.asyncio
async def test_notify_user(agent, alice, room_id):
    await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Tell the user their food is ready.",
                },
            ],
        }
    )
    sync_response = await alice.sync(timeout=1000)
    assert isinstance(sync_response, SyncResponse), sync_response
    assert room_id in sync_response.rooms.join

    messages = [
        event
        for event in sync_response.rooms.join[room_id].timeline.events
        if isinstance(event, RoomMessageText)
    ]
    assert len(messages) == 1, messages
    body = messages[0].body.casefold()
    assert "food" in body, body
    assert "ready" in body, body
