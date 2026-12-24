import json
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from llama_cpp import Llama
from pydantic import Field

QWEN_MODEL_REPO = "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
QWEN_MODEL_REVISION = "41ba88dbac95fed2528c92514c131d73eb5a174b"
QWEN_MODEL_FILENAME = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def configure_qwen_chat_template(llm: Llama) -> None:
    """Disable Qwen's optional reasoning block when its template supports it."""
    template = llm.metadata.get("tokenizer.chat_template", "")
    if "enable_thinking" not in template:
        return

    handler = llm.chat_handler or llm._chat_handlers.get(llm.chat_format)
    if handler is None:
        raise RuntimeError("The Qwen GGUF has no llama-cpp chat-template handler")
    if getattr(handler, "keywords", {}).get("enable_thinking") is False:
        return

    llm.chat_handler = partial(handler, enable_thinking=False)


class LlamaChatModel(BaseChatModel):
    llm: Llama
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    inference_lock: Any = Field(default_factory=threading.Lock, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "llama-cpp-chat-agent"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: dict[str, Any] | str | bool | None = None,
        **kwargs: Any,
    ) -> Runnable:
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]

        if tool_choice is not None:
            if isinstance(tool_choice, str) and tool_choice not in (
                "auto",
                "none",
                "required",
            ):
                tool_choice = {"type": "function", "function": {"name": tool_choice}}
            kwargs["tool_choice"] = tool_choice

        return self.bind(tools=formatted_tools, **kwargs)

    @staticmethod
    def _content(message: BaseMessage) -> str:
        if isinstance(message.content, str):
            return message.content
        if isinstance(message.content, list):
            text_blocks = []
            for block in message.content:
                if (
                    not isinstance(block, dict)
                    or block.get("type") != "text"
                    or not isinstance(block.get("text"), str)
                ):
                    raise TypeError(
                        f"{type(message).__name__} content contains an unsupported "
                        "block"
                    )
                text_blocks.append(block["text"])
            return "\n".join(text_blocks)
        raise TypeError(
            f"{type(message).__name__} content must be text, "
            f"not {type(message.content).__name__}"
        )

    def _format_messages(self, messages: list[BaseMessage]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for message in messages:
            content = self._content(message)
            if isinstance(message, SystemMessage):
                formatted.append({"role": "system", "content": content})
            elif isinstance(message, HumanMessage):
                formatted.append({"role": "user", "content": content})
            elif isinstance(message, AIMessage):
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": content or None,
                }
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["args"]),
                            },
                        }
                        for call in message.tool_calls
                    ]
                formatted.append(entry)
            elif isinstance(message, ToolMessage):
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id,
                        "content": content,
                    }
                )
            else:
                raise TypeError(f"Unsupported message type: {type(message).__name__}")
        return formatted

    @staticmethod
    def _make_tool_call(name: Any, arguments: Any) -> ToolCall:
        if not isinstance(name, str) or not name:
            raise ValueError("Tool call is missing a valid function name")
        if not isinstance(arguments, dict):
            raise ValueError(f"Tool call arguments for {name!r} must be a JSON object")
        return ToolCall(name=name, args=arguments, id=f"call_{uuid.uuid4().hex}")

    @classmethod
    def _parse_native_tool_calls(cls, content: str) -> tuple[str, list[ToolCall]]:
        matches = list(_TOOL_CALL_PATTERN.finditer(content))
        if content.count("<tool_call>") != len(matches) or content.count(
            "</tool_call>"
        ) != len(matches):
            raise ValueError("Malformed Qwen tool-call tags in model response")

        tool_calls = []
        for match in matches:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError as error:
                raise ValueError("Malformed JSON in Qwen tool call") from error
            if not isinstance(payload, dict):
                raise ValueError("Qwen tool-call payload must be a JSON object")
            tool_calls.append(
                cls._make_tool_call(payload.get("name"), payload.get("arguments", {}))
            )

        return _TOOL_CALL_PATTERN.sub("", content).strip(), tool_calls

    @classmethod
    def _parse_openai_tool_calls(cls, calls: list[dict[str, Any]]) -> list[ToolCall]:
        parsed_calls = []
        for call in calls:
            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError("Tool call is missing its function object")
            raw_arguments = function.get("arguments", "{}")
            try:
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str)
                    else raw_arguments
                )
            except json.JSONDecodeError as error:
                raise ValueError("Malformed JSON in tool-call arguments") from error
            parsed_call = cls._make_tool_call(function.get("name"), arguments)
            if call.get("id"):
                parsed_call["id"] = call["id"]
            parsed_calls.append(parsed_call)
        return parsed_calls

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        formatted_messages = self._format_messages(messages)
        call_kwargs: dict[str, Any] = {
            "messages": formatted_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stop": stop,
        }
        call_kwargs.update(kwargs)

        with self.inference_lock:
            response = self.llm.create_chat_completion(**call_kwargs)

        raw_message = response["choices"][0]["message"]
        content = raw_message.get("content") or ""
        if not isinstance(content, str):
            raise TypeError("llama-cpp returned non-text assistant content")

        content, native_calls = self._parse_native_tool_calls(content)
        openai_calls = self._parse_openai_tool_calls(raw_message.get("tool_calls", []))
        if native_calls and openai_calls:
            raise ValueError(
                "Model returned tool calls in both native and OpenAI formats"
            )

        message = AIMessage(content=content, tool_calls=openai_calls or native_calls)
        return ChatResult(generations=[ChatGeneration(message=message)])
