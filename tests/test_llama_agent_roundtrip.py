import asyncio

import pytest
from langchain_core.messages import AIMessage
from nio import RoomMessageText, RoomSendResponse, SyncResponse


@pytest.mark.asyncio
async def test_llama_agent_uses_threaded_reply_in_final_answer(agent, alice, room_id):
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
                    }
                ]
            }
        )
    )

    try:
        questions = []
        async with asyncio.timeout(60):
            while not questions:
                if agent_task.done():
                    pytest.fail(
                        "Agent completed without asking the user: "
                        f"{agent_task.result()}"
                    )
                sync_response = await alice.sync(timeout=1000)
                assert isinstance(sync_response, SyncResponse), sync_response
                room = sync_response.rooms.join.get(room_id)
                if room is not None:
                    questions.extend(
                        event
                        for event in room.timeline.events
                        if isinstance(event, RoomMessageText)
                    )

        assert len(questions) == 1, questions
        question = questions[0]
        question_text = question.body.casefold()
        assert any(word in question_text for word in ("favourite", "favorite")), (
            question_text
        )
        assert any(word in question_text for word in ("colour", "color")), question_text

        send_response = await alice.room_send(
            room_id=room_id,
            message_type="m.room.message",
            content={
                "msgtype": "m.text",
                "body": "My favourite colour is purple.",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": question.event_id,
                    "is_falling_back": True,
                    "m.in_reply_to": {"event_id": question.event_id},
                },
            },
        )
        assert isinstance(send_response, RoomSendResponse), send_response

        result = await asyncio.wait_for(agent_task, timeout=60)
        answer = result["messages"][-1]
        assert isinstance(answer, AIMessage), answer
        assert "purple" in answer.content.casefold(), answer.content
    finally:
        if not agent_task.done():
            agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)
