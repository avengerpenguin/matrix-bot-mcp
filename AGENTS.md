# Agent guidance

## Purpose

This project provides an MCP server for autonomous AI agents that need to keep a
human informed or ask for clarification when the human is not otherwise in the
loop. `notify_user` is for fire-and-forget updates that do not need a reply;
`ask_user` is for questions whose answer the agent needs before it can continue.
The latter sends a Matrix message and waits for the user's reply in that
message's thread.

## Implementation practices

- Keep changes focused and follow the style and patterns already used in the
  surrounding Python code.
- Define MCP tools with FastMCP and use the typed, asynchronous matrix-nio APIs
  for Matrix I/O. Check response types explicitly and raise clear errors rather
  than treating error responses as successful operations.
- For `ask_user`, match only text replies from another user in the configured
  room and in the thread rooted at the question. Do not mistake unrelated
  room messages, non-thread replies, or the bot's own messages for an answer.
- Clean up Matrix clients in `finally` blocks so sessions close on success,
  errors, and cancellation. Do not add an application timeout to the reply wait
  unless the requirements call for one.
- Use the existing environment configuration for Matrix credentials and room
  selection. Never commit credentials, tokens, or other secrets.
- Avoid unnecessary fixture, dependency, or production-code changes when a
  focused change will do.

## Tests and ownership

- `tests/specs/` is reserved for human-authored, high-level acceptance specs.
  AI agents must not add, edit, move, or delete files there unless the user
  explicitly asks them to work on those specs.
- These specs represent full acceptance behavior across real project
  boundaries. Keep them integration/end-to-end tests: do not mock application
  behavior, replace real Matrix interactions with fakes, or weaken assertions
  to make a change pass.
- AI agents may add as many focused tests as useful under `tests/` outside
  `tests/specs/` to exercise individual functions and edge cases. Use real I/O
  where it provides meaningful coverage; mocks are allowed in these regular
  tests when appropriate under the existing lint configuration.
- Run only the tests relevant to a change, using the project's environment,
  for example `venv/bin/pytest -q tests/`. Run Ruff on changed Python files
  where applicable and check the diff for whitespace errors.
- Acceptance specs may require Docker/Synapse and a locally available model
  gateway. Treat those as external prerequisites; do not replace them with
  mocks or embed their credentials in the repository.
