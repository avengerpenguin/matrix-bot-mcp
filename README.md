# matrix-bot-mcp

An MCP server that lets autonomous agents keep a human informed or ask a
clarifying question over Matrix when the human is not otherwise in the loop.
`notify_user` sends a fire-and-forget update; `ask_user` waits for a reply in
the thread of its question.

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
