import threading
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from tests.llama_chat_model import LlamaChatModel, configure_qwen_chat_template


class FakeLlama:
    def __init__(
        self,
        response: dict[str, Any] | None = None,
        error: Exception | None = None,
    ):
        self.response = response
        self.error = error
        self.call_kwargs: dict[str, Any] | None = None

    def create_chat_completion(self, **kwargs: Any) -> dict[str, Any]:
        self.call_kwargs = kwargs
        if self.error:
            raise self.error
        return self.response or {}


def make_model(
    response: dict[str, Any] | None = None,
    error: Exception | None = None,
) -> LlamaChatModel:
    return LlamaChatModel.model_construct(
        llm=FakeLlama(response=response, error=error),
        temperature=0.0,
        max_tokens=512,
        inference_lock=threading.Lock(),
    )


def test_format_messages_preserves_tool_call_and_tool_result_history():
    model = make_model()
    formatted = model._format_messages(
        [
            SystemMessage(content="System prompt"),
            HumanMessage(content="User request"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ask_user",
                        "args": {"question": "What do you need?"},
                        "id": "call-1",
                    }
                ],
            ),
            ToolMessage(
                content=[{"type": "text", "text": "The answer"}],
                tool_call_id="call-1",
            ),
        ]
    )

    assert formatted == [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "User request"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "ask_user",
                        "arguments": '{"question": "What do you need?"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "The answer"},
    ]


def test_format_messages_rejects_non_text_content():
    model = make_model()

    with pytest.raises(TypeError, match="unsupported block"):
        model._format_messages([HumanMessage(content=[{"type": "image", "url": "x"}])])


def test_generate_parses_native_qwen_tool_call_and_passes_tool_schemas():
    model = make_model(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            "I need to ask.\n<tool_call>\n"
                            '{"name":"ask_user","arguments":{"question":"What?"}}'
                            "\n</tool_call>"
                        )
                    }
                }
            ]
        }
    )
    tools = [{"type": "function", "function": {"name": "ask_user"}}]

    result = model._generate([HumanMessage(content="Ask me")], tools=tools)

    message = result.generations[0].message
    assert isinstance(message, AIMessage)
    assert message.content == "I need to ask."
    assert message.tool_calls[0]["name"] == "ask_user"
    assert message.tool_calls[0]["args"] == {"question": "What?"}
    assert model.llm.call_kwargs["tools"] == tools


def test_generate_parses_multiple_native_tool_calls():
    model = make_model(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            '<tool_call>{"name":"first","arguments":{}}</tool_call>'
                            '<tool_call>{"name":"second","arguments":{"x":1}}'
                            "</tool_call>"
                        )
                    }
                }
            ]
        }
    )

    result = model._generate([HumanMessage(content="Call both")])

    assert [call["name"] for call in result.generations[0].message.tool_calls] == [
        "first",
        "second",
    ]


def test_generate_parses_openai_style_calls_when_returned():
    model = make_model(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "ask_user",
                                    "arguments": '{"question":"What?"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
    )

    result = model._generate([HumanMessage(content="Ask me")])

    call = result.generations[0].message.tool_calls[0]
    assert call["id"] == "call-1"
    assert call["args"] == {"question": "What?"}


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("<tool_call>{broken}</tool_call>", "Malformed JSON"),
        ('<tool_call>{"name":"ask_user"}', "Malformed Qwen tool-call tags"),
        (
            '<tool_call>{"name":"ask_user","arguments":"wrong"}</tool_call>',
            "must be a JSON object",
        ),
    ],
)
def test_generate_rejects_malformed_native_calls(content: str, error: str):
    model = make_model({"choices": [{"message": {"content": content}}]})

    with pytest.raises(ValueError, match=error):
        model._generate([HumanMessage(content="Ask me")])


def test_bind_tools_converts_tool_schema_and_named_choice():
    model = make_model()

    @tool
    def ask_user(question: str) -> str:
        """Ask the user a question."""
        return question

    bound = model.bind_tools([ask_user], tool_choice="ask_user")

    assert bound.kwargs["tools"][0]["function"]["name"] == "ask_user"
    assert bound.kwargs["tool_choice"] == {
        "type": "function",
        "function": {"name": "ask_user"},
    }


def test_qwen_template_reasoning_can_be_disabled():
    captured: dict[str, Any] = {}

    def handler(**kwargs: Any) -> None:
        captured.update(kwargs)

    llm = SimpleNamespace(
        metadata={"tokenizer.chat_template": "enable_thinking is defined"},
        chat_handler=None,
        chat_format="qwen-template",
        _chat_handlers={"qwen-template": handler},
    )

    configure_qwen_chat_template(llm)
    llm.chat_handler(llama=llm)

    assert captured["enable_thinking"] is False


def test_generate_propagates_llama_cpp_errors():
    model = make_model(error=RuntimeError("native inference failed"))

    with pytest.raises(RuntimeError, match="native inference failed"):
        model._generate([HumanMessage(content="Ask me")])
