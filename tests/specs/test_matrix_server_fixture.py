"""
Check the fixture is actually working before blaming other tests.
"""

@pytest.mark.asyncio
async def test_matrix_homeserver_fixture_is_usable(alice):
    create_response: RoomCreateResponse | RoomCreateError = await alice.room_create(
        name="Fixture smoke test room",
    )
    assert isinstance(create_response, RoomCreateResponse), create_response
    assert create_response.room_id

    send_response: RoomSendResponse | RoomSendError = await alice.room_send(
        room_id=create_response.room_id,
        message_type="m.room.message",
        content={"msgtype": "m.text", "body": "Hello world!"},
    )
    assert isinstance(send_response, RoomSendResponse), send_response
    assert send_response.event_id
