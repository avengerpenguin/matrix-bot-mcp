import hashlib
import hmac
import sys
import threading
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.runnables import RunnableLambda
from langgraph.graph.state import CompiledStateGraph
from llama_cpp import Llama
from llama_langchain_chatmodel import LlamaChatModel
from nio import (
    AsyncClient,
    JoinResponse,
    LoginResponse,
    RoomCreateResponse,
    SyncResponse,
)
from testcontainers.core.container import DockerContainer
from testcontainers.core.waiting_utils import wait_for_logs

REGISTRATION_SHARED_SECRET = "*oU;x:ag7F,Ojyu;BdtQ8;Afdi-iMy8ax.jSEMS,rUJeaauu~X"
ALICE_USERNAME = "alice"
ALICE_PASSWORD = "password"
BOT_USERNAME = "bot"
BOT_PASSWORD = "password"
FRESH_BOT_USERNAME = "fresh_bot"

QWEN_MODEL_REPO = "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
QWEN_MODEL_REVISION = "41ba88dbac95fed2528c92514c131d73eb5a174b"
QWEN_MODEL_FILENAME = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"


def register_user(base_url: str, username: str, password: str) -> None:
    nonce_response = httpx.get(
        f"{base_url}/_synapse/admin/v1/register",
        timeout=5,
    )
    nonce_response.raise_for_status()
    nonce = nonce_response.json()["nonce"]

    mac = hmac.new(
        REGISTRATION_SHARED_SECRET.encode(),
        digestmod=hashlib.sha1,
    )
    mac.update(nonce.encode())
    mac.update(b"\x00")
    mac.update(username.encode())
    mac.update(b"\x00")
    mac.update(password.encode())
    mac.update(b"\x00")
    mac.update(b"notadmin")

    register_response = httpx.post(
        f"{base_url}/_synapse/admin/v1/register",
        json={
            "nonce": nonce,
            "username": username,
            "password": password,
            "admin": False,
            "mac": mac.hexdigest(),
        },
        timeout=5,
    )

    if register_response.status_code == 400:
        body = register_response.json()
        if body.get("errcode") == "M_USER_IN_USE":
            return

    register_response.raise_for_status()


@pytest.fixture(scope="session")
def llama_model():
    model = Llama.from_pretrained(
        repo_id=QWEN_MODEL_REPO,
        revision=QWEN_MODEL_REVISION,
        filename=QWEN_MODEL_FILENAME,
        n_ctx=4096,
        verbose=False,
    )
    try:
        yield model
    finally:
        model.close()


@pytest.fixture(scope="session")
def llama_inference_lock():
    return threading.Lock()


@pytest.fixture(scope="session")
def synapse_url() -> str:
    data_dir = Path(__file__).parent / "synapse-data"

    container = (
        DockerContainer("matrixdotorg/synapse:latest")
        .with_env("SYNAPSE_CONFIG_PATH", "/data/homeserver.yaml")
        .with_copy_into_container(
            data_dir / "homeserver.yaml",
            "/data/homeserver.yaml",
        )
        .with_copy_into_container(
            data_dir / "test.log.config",
            "/data/test.log.config",
        )
        .with_copy_into_container(
            data_dir / "test.signing.key",
            "/data/test.signing.key",
        )
        .with_exposed_ports(8008)
    )

    with container:
        wait_for_logs(
            container,
            "Synapse now listening on TCP port 8008",
            timeout=30,
        )
        host = container.get_container_host_ip()
        port = container.get_exposed_port(8008)
        base_url = f"http://{host}:{port}"
        register_user(base_url, ALICE_USERNAME, ALICE_PASSWORD)
        register_user(base_url, BOT_USERNAME, BOT_PASSWORD)
        register_user(base_url, FRESH_BOT_USERNAME, BOT_PASSWORD)
        yield base_url


@pytest.fixture
def agent_fresh(
    synapse_url,
    alice,
    llama_model,
    llama_inference_lock,
) -> RunnableLambda:
    # Startup can create the invitation; let the spec take its baseline first.
    async def invoke(request):
        async with MCPAdapter(
            {
                "mcpServers": {
                    "matrix": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-m", "matrix_bot_mcp"],
                        "cwd": str(Path(__file__).parents[1]),
                        "env": {
                            "HOMESERVER": synapse_url,
                            "USER_ID": f"@{FRESH_BOT_USERNAME}:test",
                            "MY_MATRIX_ID": alice.user_id,
                            "BOT_PASSWORD": BOT_PASSWORD,
                        },
                    }
                }
            }
        ) as adapter:
            tools = sorted(await adapter.list_tools(), key=lambda tool: tool.name)
            model = LlamaChatModel(
                llm=llama_model,
                temperature=0.0,
                inference_lock=llama_inference_lock,
            )
            agent = create_agent(
                model=model,
                tools=tools,
                system_prompt=(
                    "Use notify_user for updates when no reply is needed. Use ask_user "
                    "only when you need the user's answer before continuing."
                ),
            )
            return await agent.ainvoke(request)

    return RunnableLambda(invoke)


@pytest_asyncio.fixture
async def agent(
    synapse_url,
    room_id,
    bot,
    llama_model,
    llama_inference_lock,
) -> CompiledStateGraph:
    async with MCPAdapter(
        {
            "mcpServers": {
                "matrix": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["-m", "matrix_bot_mcp"],
                    "cwd": str(Path(__file__).parents[1]),
                    "env": {
                        "HOMESERVER": synapse_url,
                        "USER_ID": bot.user_id,
                        "ROOM_ID": room_id,
                        "ACCESS_TOKEN": bot.access_token,
                        "DEVICE_ID": bot.device_id,
                    },
                }
            }
        }
    ) as adapter:
        tools = sorted(await adapter.list_tools(), key=lambda tool: tool.name)
        model = LlamaChatModel(
            llm=llama_model,
            temperature=0.0,
            inference_lock=llama_inference_lock,
        )
        yield create_agent(
            model=model,
            tools=tools,
            system_prompt=(
                "Use notify_user for updates when no reply is needed. Use ask_user "
                "only when you need the user's answer before continuing."
            ),
        )


@pytest_asyncio.fixture
async def room_id(alice, bot) -> str:
    create_response = await alice.room_create(
        name="Ask user test room",
        invite=[bot.user_id],
    )
    assert isinstance(create_response, RoomCreateResponse), create_response
    join_response = await bot.join(create_response.room_id)
    assert isinstance(join_response, JoinResponse), join_response
    sync_response = await alice.sync()
    assert isinstance(sync_response, SyncResponse), sync_response
    return create_response.room_id


@pytest_asyncio.fixture
async def bot(synapse_url):
    c = AsyncClient(synapse_url, BOT_USERNAME)
    try:
        login = await c.login(BOT_PASSWORD)
        assert isinstance(login, LoginResponse), login
        yield c
    finally:
        await c.close()


@pytest_asyncio.fixture
async def fresh_bot(synapse_url):
    c = AsyncClient(synapse_url, FRESH_BOT_USERNAME)
    try:
        login = await c.login(BOT_PASSWORD)
        assert isinstance(login, LoginResponse), login
        yield c
    finally:
        await c.close()


@pytest_asyncio.fixture
async def alice(synapse_url):
    c = AsyncClient(synapse_url, ALICE_USERNAME)
    try:
        login = await c.login(ALICE_PASSWORD)
        assert isinstance(login, LoginResponse), login
        yield c
    finally:
        await c.close()
