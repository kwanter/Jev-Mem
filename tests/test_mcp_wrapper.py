"""Shared-worker MCP wrapper: cold start, concurrent clients, idle shutdown."""

import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "jev_mem_mcp.py"
IDLE = 2


@asynccontextmanager
async def client(env):
    params = StdioServerParameters(command=sys.executable, args=[str(ENTRY)], env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tools = await session.list_tools()
        assert {t.name for t in tools.tools} == {"jev_mem_build", "jev_mem_query"}
        yield session


async def check(cache):
    env = dict(os.environ, JEV_MEM_CACHE=str(cache), JEV_MEM_IDLE_SECONDS=str(IDLE),
               JEV_MEM_SET="jev_mock=true", OPENAI_API_KEY="", TYPESAFE_API_KEY="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-c", """
import sys
import jev_mem_mcp
heavy = {'torch', 'sentence_transformers', 'faiss', 'sklearn', 'scipy'} & set(sys.modules)
assert not heavy, heavy
"""], env=env, cwd=ENTRY.parent, check=True, timeout=30)
    runtime = cache / ".mcp"
    bad_input = subprocess.run(
        [sys.executable, str(ENTRY), "build", "alpha", "-"],
        input="[", capture_output=True, text=True, env=env, timeout=10,
    )
    assert bad_input.returncode != 0 and bad_input.stderr.strip() == "Invalid observation JSON"
    assert not runtime.exists(), "malformed input started the backend"
    query = {"project": "alpha", "question": "What are the marker colors?"}
    async with client(env) as first, client(env) as second:
        assert not runtime.exists(), "listing tools started the backend"
        print("Cold import and two MCP handshakes: no ML imports or worker", flush=True)
        sink = asyncio.to_thread(
            subprocess.run, [sys.executable, str(ENTRY), "build", "alpha", "-"],
            input=json.dumps([{"content": "The second marker is cobalt."}]),
            capture_output=True, text=True, env=env, check=True, timeout=90,
        )
        build, other, capture = await asyncio.gather(
            first.call_tool("jev_mem_build", {"project": "alpha", "observations": [
                {"content": "The first marker is amber."}]}),
            second.call_tool("jev_mem_build", {"project": "beta", "observations": [
                {"content": "Private marker: magenta."}]}), sink,
        )
        for result in (build, other):
            assert not result.is_error, result.content
            assert json.loads(result.content[0].text) == {"admitted": 1, "rejected": 0}, result
        assert json.loads(capture.stdout) == {"admitted": 1, "rejected": 0}
        endpoint, = runtime.glob("*.sock")
        assert runtime.stat().st_mode & 0o077 == 0 and endpoint.is_socket()
        invalid = await first.call_tool("jev_mem_build", {"project": "alpha", "observations": [{}]})
        assert invalid.is_error
        for restart in (False, True):
            if restart:
                await asyncio.sleep(IDLE + 1)
                assert not endpoint.exists(), "worker did not shut down while bridges stayed open"
                with socket.socket(socket.AF_UNIX) as stale:
                    stale.bind(str(endpoint))
            answer = await second.call_tool("jev_mem_query", query)
            assert not answer.is_error, answer.content
            evidence = answer.content[0].text.lower()
            assert "cobalt" in evidence and "amber" in evidence and "magenta" not in evidence, evidence
            assert endpoint.is_socket()
        print("Concurrent builds, capture, isolation, invalid input and stale-socket recovery: passed")
    await asyncio.sleep(IDLE + 1)
    assert not endpoint.exists()
    print("Idle shutdown and persisted retrieval after restart: passed")


def test_shared_worker_lifecycle(tmp_path):
    """Skipped unless the local wrapper exists; it is not part of the public export."""
    if not ENTRY.exists():
        pytest.skip("local MCP wrapper not present")
    # pytest tmp_path lives under /var/folders; keep the socket path under the
    # macOS sun_path limit like the wrapper's own fallback does.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        asyncio.run(asyncio.wait_for(check(Path(directory)), timeout=120))
