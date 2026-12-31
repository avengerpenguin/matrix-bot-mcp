import pytest
from nio import (
    JoinResponse,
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


@pytest.mark.asyncio
async def test_notify_user_with_fresh_login(agent_fresh, alice):
    initial_sync = await alice.sync(timeout=0)
    assert isinstance(initial_sync, SyncResponse), initial_sync

    await agent_fresh.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Tell the user their cocktail is ready.",
                },
            ],
        }
    )
    sync_response = await alice.sync(timeout=1000)
    assert isinstance(sync_response, SyncResponse), sync_response
    new_invites = sync_response.rooms.invite.keys() - initial_sync.rooms.invite.keys()
    assert len(new_invites) == 1, new_invites
    (room_id,) = new_invites
    join_response = await alice.join(room_id)
    assert isinstance(join_response, JoinResponse), join_response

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
    assert "cocktail" in body, body
    assert "ready" in body, body
