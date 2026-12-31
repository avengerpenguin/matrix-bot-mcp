# matrix-bot-mcp

An MCP server that lets autonomous agents keep a human informed or ask a
clarifying question over Matrix when the human is not otherwise in the loop.
`notify_user` sends a fire-and-forget update; `ask_user` waits for a reply in
the thread of its question.

## Matrix configuration

Set `HOMESERVER` and `USER_ID` for the bot account. Provide one of:

- `BOT_PASSWORD`: the server logs in as the bot when a tool is called.
- `ACCESS_TOKEN` and `DEVICE_ID`: the server restores an existing session
  instead of logging in with the password.

Set `ROOM_ID` to send messages to an existing room. If it is omitted, set
`MY_MATRIX_ID` to the operator's full Matrix user ID. The bot reuses a private
room with just the bot and operator, or creates a direct room and invites the
operator. The operator needs to accept a new invitation to see the messages.

Successful password logins and resolved DM room IDs are cached in memory while
the module is loaded, and shared by `notify_user` and `ask_user`. Sessions are
scoped to the homeserver and configured bot ID; DM rooms are scoped to the
homeserver, authenticated bot ID, and operator ID. Concurrent calls share setup,
but keep separate clients and sync state. Explicit `ACCESS_TOKEN`/`DEVICE_ID` and
`ROOM_ID` settings take precedence. Restarting clears the caches; expired tokens
and stale room IDs are not automatically refreshed.

## Development and acceptance tests

Install the development dependencies and run the test suite with:

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

The acceptance tests start Synapse in Docker and run a local GGUF model through
`llama-cpp-python`; they do not require an external OpenAI-compatible model
gateway. The test fixture downloads the pinned
`bartowski/Qwen2.5-0.5B-Instruct-GGUF` `Q4_K_M` revision from Hugging Face and
shares one CPU model instance across the suite. The first run downloads a few
hundred megabytes; set `HF_HOME` to choose where Hugging Face caches it. Docker
and a working C++ build environment may be needed when pip cannot use a
compatible `llama-cpp-python` wheel.

GitHub Actions runs the Docker/model-backed tests on Ubuntu and caches pip and
the Hugging Face model separately. The distribution build remains checked
across the supported operating systems and Python versions without installing
the test-only model dependencies in every build job.
