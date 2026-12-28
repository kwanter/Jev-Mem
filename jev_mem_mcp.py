"""MCP (stdio) wrapper exposing Jev-Mem build/query to coding agents.

Tools:
    jev_mem_build(project, observations)  -> {"admitted": n, "rejected": n}
    jev_mem_query(project, question)      -> answer string

One-shot sink for capture hooks (observation JSON list on stdin):
    jev_mem_mcp.py build <project> -

Config comes from .env next to this file (TYPESAFE_*, OPENAI_*, JEV_MEM_MODEL,
JEV_MEM_TOP_K evidence size, JEV_MEM_SET `key=value,...` JevMemConfig overrides,
JEV_MEM_CACHE). Stdio clients and capture hooks share a private local worker.
It starts on first use and exits after JEV_MEM_IDLE_SECONDS (default 600) idle.
Graphs live under <JEV_MEM_CACHE>/<project>/jev_mem_<config hash>,
the same layout as `python -m jev_mem --cache-dir`, so CLI and MCP share a graph.
Writers serialize on <cache>/.lock and the long-lived server reloads graph.json
when another process saved it. Decision traces go to decisions.jsonl there.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import select
import socket
import stat
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import fields as dataclass_fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from jev_mem import JevMemSystem

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Keep stderr quiet; decisions.jsonl is the audit trail.
for _name in ("jev_mem", "memory", "httpx2", "typesafe_sdk"):
    logging.getLogger(_name).setLevel(logging.WARNING)

IDLE_SECONDS = int(os.getenv("JEV_MEM_IDLE_SECONDS", "600"))
if IDLE_SECONDS <= 0:
    raise ValueError("JEV_MEM_IDLE_SECONDS must be positive")
MODEL = os.getenv("JEV_MEM_MODEL", "glm/glm-5.3")
TOP_K = int(os.getenv("JEV_MEM_TOP_K", "5"))  # evidence nodes sent to the answer model
CACHE = Path(os.getenv("JEV_MEM_CACHE", str(ROOT / "cache"))).resolve()
PROFILE = ROOT / "config" / "jev_mem.json"
MAX_REQUEST_BYTES = 64 * 1024 * 1024


def parse_overrides(text: str | None) -> dict:
    """`key=value,...` into typed JevMemConfig overrides (tuples use `+` between items)."""
    if not text:
        return {}
    from jev_mem import JevMemConfig

    types = {field.name: field.type for field in dataclass_fields(JevMemConfig)}
    parsed = {}
    for item in text.split(","):
        key, _, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if key not in types:
            raise ValueError(f"Unknown JevMemConfig setting: {key}")
        kind = types[key]
        if kind is bool:
            parsed[key] = raw.lower() in ("1", "true", "yes")
        elif kind is int:
            parsed[key] = int(raw)
        elif kind is float:
            parsed[key] = float(raw)
        elif kind is tuple:
            parsed[key] = tuple(float(part) for part in raw.split("+"))
        else:
            parsed[key] = raw
    return parsed


OVERRIDES = parse_overrides(os.getenv("JEV_MEM_SET"))

_encoder = None
_systems: dict[str, JevMemSystem] = {}
_graph_mtimes: dict[str, int] = {}


def _graph_file(system: JevMemSystem) -> Path:
    return Path(system.cache_dir) / "graph.json"


def _reload_if_stale(system: JevMemSystem) -> None:
    """Pick up graph.json saved by another process (one-shot sink, CLI)."""
    graph = _graph_file(system)
    mtime = graph.stat().st_mtime_ns if graph.exists() else 0
    if mtime != _graph_mtimes[str(system.cache_dir)]:
        if mtime:
            system.load_memory()
        _graph_mtimes[str(system.cache_dir)] = mtime


def _system(project: str) -> JevMemSystem:
    """One JevMemSystem per project, loaded once and kept in memory."""
    global _encoder
    project = project.strip().replace("/", "_") or "default"
    if project in {".", "..", ".mcp"}:
        raise ValueError("Invalid project name")
    if project not in _systems:
        from jev_mem import JevMemConfig, JevMemSystem, MemoryBuilder
        from memory.trg_memory import TemporalResonanceGraphMemory

        config = JevMemConfig.load(PROFILE, **OVERRIDES)
        # Mirror the CLI: isolate graphs per config so a profile change never
        # reads a graph built under different budgets.
        digest = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
        cache_dir = CACHE / project / ("jev_mem_" + digest)
        config = replace(config, audit_path=str(cache_dir / "decisions.jsonl"))
        # Only the encoder is shared. Graphs, indexes and audit logs stay per project.
        graph = TemporalResonanceGraphMemory(llm_model=MODEL, encoder=_encoder)
        _encoder = graph.encoder
        # Match MemoryBuilder: don't load vectors before the graph lock is held.
        graph.persist_dir = cache_dir
        graph.vector_db.persist_path = str(cache_dir / "vectors")
        builder = MemoryBuilder(str(cache_dir), llm_model=MODEL, jev_config=config, trg_memory=graph)
        _systems[project] = JevMemSystem(cache_dir=str(cache_dir), memory_builder=builder)
        _graph_mtimes[str(cache_dir)] = 0
    return _systems[project]


@contextmanager
def _writer_lock(system: JevMemSystem):
    """Serialize load+build+save across this process and one-shot sinks."""
    cache_dir = Path(system.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / ".lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _build(project: str, observations: list[dict]) -> dict:
    system = _system(project)
    with _writer_lock(system):
        _reload_if_stale(system)
        result = system.build_memory_from_conversation(observations)
        system.save_memory()
        _graph_mtimes[str(system.cache_dir)] = _graph_file(system).stat().st_mtime_ns
    return result


def jev_mem_build(project: str, observations: list[dict]) -> dict:
    """Store observations into a project's memory graph.

    observations: list of {"content": str, "timestamp"?: ISO 8601, "metadata"?: dict}
    Returns {"admitted": int, "rejected": int}.
    """
    return _request("build", project, observations)


def query_memory(system: JevMemSystem, question: str, top_k: int | None = None) -> str:
    """JevMemSystem.query with a configurable evidence size (upstream hardcodes top_k=5)."""
    context, evidence = system.query_engine.query(question, top_k=top_k or TOP_K)
    if not system.llm_controller:
        return evidence or "Information not found"
    prompt = system.answer_formatter.build_qa_prompt(evidence, question)
    response = system.llm_controller.llm.get_completion(prompt, response_format={"type": "text"}, temperature=0.0)
    system.memory_builder.jev.audit.emit("system_two_answer", query_id=context.metadata.get("query_id"), llm_calls=1)
    return system.answer_formatter.extract_answer(response, question)


def jev_mem_query(project: str, question: str) -> str:
    """Answer a question from a project's memory (Jev-controlled retrieval, LLM synthesis)."""
    return _request("query", project, question)


def _query(project: str, question: str) -> str:
    system = _system(project)
    with _writer_lock(system):
        _reload_if_stale(system)
        return query_memory(system, question)


def _endpoint() -> Path:
    # Never route a client through another provider, credentials or config.
    settings = [str(ROOT), str(CACHE), MODEL, TOP_K, OVERRIDES, IDLE_SECONDS,
                PROFILE.read_text(), *(os.getenv(k) for k in (
                    "TYPESAFE_API_KEY", "TYPESAFE_DEFAULT_MODEL", "TYPESAFE_BASE_URL",
                    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
                    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))]
    name = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:24] + ".sock"
    runtime = CACHE / ".mcp"
    if len(os.fsencode(runtime / name)) >= 104:  # macOS sockaddr_un.sun_path
        runtime = Path(f"/tmp/jev-mem-{os.getuid()}")
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = runtime.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"Expected a private, user-owned directory: {runtime}")
    return runtime / name


@contextmanager
def _startup_lock(path: Path):
    with (path.parent / "startup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _start_worker(path: Path):
    if path.is_socket():  # Stale after a crash, checked under the startup lock.
        path.unlink()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        listener.listen(64)
        # Pass an already-listening socket: concurrent clients can queue immediately.
        fd = listener.fileno()
        child = subprocess.Popen(
            [sys.executable, str(ROOT / "jev_mem_mcp.py"), "--worker", str(fd)],
            pass_fds=(fd,), start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=child.wait, daemon=True).start()


def _request(operation: str, project: str, payload):
    message = json.dumps([operation, project, payload]).encode() + b"\n"
    if len(message) > MAX_REQUEST_BYTES:
        raise ValueError("Jev-Mem request exceeds 64 MiB")
    path = _endpoint()
    with socket.socket(socket.AF_UNIX) as client:
        with _startup_lock(path):
            try:
                client.connect(str(path))
            except (FileNotFoundError, ConnectionRefusedError):
                _start_worker(path)
                client.connect(str(path))
        # Never replay a build after sending it: the graph may already be saved.
        client.sendall(message)
        with client.makefile("rb") as stream:
            reply = stream.readline()
        if not reply:
            raise RuntimeError("Jev-Mem worker exited before replying")
        try:
            response = json.loads(reply)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError("Invalid Jev-Mem worker reply") from exc
        if not isinstance(response, dict) or response.keys() not in ({"result"}, {"error"}):
            raise RuntimeError("Invalid Jev-Mem worker reply")
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]


def _handle(client: socket.socket):
    client.settimeout(30)
    with client.makefile("rb") as stream:
        line = stream.readline(MAX_REQUEST_BYTES)
    if not line:
        return
    try:
        if not line.endswith(b"\n"):
            raise ValueError("Incomplete or oversized request")
        request = json.loads(line)
        if not isinstance(request, list) or len(request) != 3:
            raise ValueError("Invalid Jev-Mem request")
        operation, project, data = request
        if not isinstance(project, str):
            raise ValueError("Invalid project")
        if operation == "build" and isinstance(data, list):
            result = _build(project, data)
        elif operation == "query" and isinstance(data, str):
            result = _query(project, data)
        else:
            raise ValueError("Invalid Jev-Mem request")
        reply = {"result": result}
    except Exception as exc:
        # Provider exceptions can include credentials. Only surface validation errors.
        reply = {"error": str(exc) if isinstance(exc, ValueError) else f"Jev-Mem {type(exc).__name__}"}
    client.sendall(json.dumps(reply).encode() + b"\n")


def _serve(fd: int):
    with socket.socket(fileno=fd) as listener:
        path = Path(listener.getsockname())
        listener.settimeout(IDLE_SECONDS)
        while True:
            try:
                client, _ = listener.accept()
            except TimeoutError:
                # A client may have queued between the timeout and taking the lock.
                with _startup_lock(path):
                    if select.select([listener], [], [], 0)[0]:
                        continue
                    path.unlink(missing_ok=True)
                    return
            with client:
                try:
                    _handle(client)
                except OSError:
                    # A disconnected bridge must not stop other clients' work.
                    continue


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _serve(int(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "build" and sys.argv[3] == "-":
        try:
            observations = json.load(sys.stdin)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise SystemExit("Invalid observation JSON") from None
        if not isinstance(observations, list):
            raise SystemExit("Expected a JSON list of observations")
        print(json.dumps(jev_mem_build(sys.argv[2], observations)))
    else:
        from mcp.server.mcpserver import MCPServer  # mcp 2.x: FastMCP renamed to MCPServer

        mcp = MCPServer("jev-mem")
        mcp.tool()(jev_mem_build)
        mcp.tool()(jev_mem_query)
        mcp.run()
