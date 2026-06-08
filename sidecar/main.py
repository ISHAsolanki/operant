"""FastAPI sidecar server for Operant."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from sidecar.agent import AgentOrchestrator, build_editor_system_prompt, parse_agent_response
from sidecar.indexer import CodeIndex, build_context
from sidecar.providers import OllamaProvider, get_provider

WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", os.getcwd())
_code_index: CodeIndex | None = None
_orchestrators: dict[str, AgentOrchestrator] = {}


def get_index() -> CodeIndex:
    global _code_index
    if _code_index is None:
        _code_index = CodeIndex(WORKSPACE_ROOT)
    return _code_index


def get_orchestrator(provider_name: str, provider) -> AgentOrchestrator:
    """One orchestrator per provider type (sessions keyed inside)."""
    key = f"{provider_name}:{provider.model_name}"
    if key not in _orchestrators:
        _orchestrators[key] = AgentOrchestrator(provider, get_index(), WORKSPACE_ROOT)
    else:
        orch = _orchestrators[key]
        orch.provider = provider
        orch.index = get_index()
    return _orchestrators[key]


def _background_index() -> None:
    try:
        result = get_index().index_workspace()
        print(f"[sidecar] Background index complete: {result}")
    except Exception as exc:
        print(f"[sidecar] Background indexing failed: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    import threading
    threading.Thread(target=_background_index, daemon=True).start()
    yield


app = FastAPI(title="Operant Sidecar", lifespan=lifespan)


class IndexRequest(BaseModel):
    file_path: str | None = None
    full: bool = False


class QueryRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = []
    open_files: list[str] = []
    session_id: str = "default"
    goal: str = ""
    provider: str = "anthropic"
    model: str = ""
    mode: str = "chat"
    api_key: str | None = None


class StepRequest(BaseModel):
    session_id: str
    step_id: str
    step_title: str
    provider: str = "anthropic"
    model: str = ""
    api_key: str | None = None


class ProviderCheckRequest(BaseModel):
    provider: str = "ollama"
    model: str = "qwen2.5-coder:7b"
    base_url: str = "http://localhost:11434"


def _extract_api_key(authorization: str | None) -> str | None:
    if not authorization:
        return None
    if authorization.startswith("Bearer "):
        return authorization[7:]
    return authorization


def _resolve_provider(provider_name: str, model_name: str, api_key: str | None):
    config: dict[str, Any] = {
        "provider": provider_name,
        "model": model_name,
    }
    if provider_name == "anthropic":
        if not api_key:
            return None
        config["api_key"] = api_key
    elif provider_name == "openai":
        if not api_key:
            return None
        config["api_key"] = api_key
    return get_provider(config)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/providers/check")
async def providers_check(req: ProviderCheckRequest) -> dict[str, Any]:
    """Check if a provider (especially Ollama) is available."""
    if req.provider == "ollama":
        ollama = OllamaProvider(model=req.model, base_url=req.base_url)
        available = await ollama.check_available()
        return {
            "provider": "ollama",
            "model": req.model,
            "available": available,
            "message": "Ready" if available else "Ollama not running or model not pulled",
        }
    return {"provider": req.provider, "available": True, "message": "OK"}


@app.post("/index")
async def index(req: IndexRequest) -> dict[str, Any]:
    """Trigger codebase indexing."""
    index_mgr = get_index()

    if req.full:
        result = index_mgr.index_workspace()
        return {"status": "done", "scope": "workspace", **result}

    if req.file_path:
        count = index_mgr.index_file(req.file_path, force=True)
        return {"status": "done", "scope": "file", "file": req.file_path, "chunks": count}

    return {"status": "noop", "message": "Provide file_path or full=true"}


@app.post("/search")
async def search(query: str, top_k: int = 10) -> dict[str, Any]:
    """Debug endpoint: semantic search over indexed chunks."""
    results = get_index().search(query, top_k=top_k)
    return {"results": results}


@app.post("/query")
async def query(
    req: QueryRequest,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    """Stream agent response with RAG context, orchestration, and structured edits."""
    api_key = req.api_key or _extract_api_key(authorization)
    provider = _resolve_provider(req.provider, req.model, api_key)

    async def generate():
        if provider is None:
            index_mgr = get_index()
            context, _ = build_context(req.message, index_mgr, open_files=req.open_files)
            stub = {
                "explanation": (
                    f"No API key for {req.provider}. "
                    "Use Operant: Set API Key, or Operant: Switch LLM Provider → Ollama. "
                    f"Retrieved {len(context)} chars of context."
                ),
                "edits": [],
            }
            text = json.dumps(stub)
            for ch in text:
                yield json.dumps({"type": "token", "token": ch}) + "\n"
            yield json.dumps({"type": "done", **stub}) + "\n"
            return

        orchestrator = get_orchestrator(req.provider, provider)
        goal = req.goal or (req.history[0]["content"] if req.history else req.message)

        async for event in orchestrator.stream_turn(
            session_id=req.session_id,
            message=req.message,
            goal=goal,
            open_files=req.open_files,
            mode=req.mode,
        ):
            yield json.dumps(event) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/execute_step")
async def execute_step(
    req: StepRequest,
    authorization: str | None = Header(default=None),
) -> StreamingResponse:
    """Stream response for executing a plan step."""
    api_key = req.api_key or _extract_api_key(authorization)
    provider = _resolve_provider(req.provider, req.model, api_key)

    async def generate():
        if provider is None:
            stub = {
                "explanation": (
                    f"No API key for {req.provider}. "
                    "Use Operant: Set API Key."
                ),
                "edits": [],
            }
            yield json.dumps({"type": "done", "mode": "agent", "edits": [], "step_id": req.step_id, "explanation": stub["explanation"]}) + "\n"
            return

        orchestrator = get_orchestrator(req.provider, provider)
        async for event in orchestrator.execute_step(
            session_id=req.session_id,
            step_id=req.step_id,
            step_title=req.step_title,
        ):
            yield json.dumps(event) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/query/sync")
async def query_sync(
    req: QueryRequest,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    """Non-streaming query fallback."""
    api_key = req.api_key or _extract_api_key(authorization)
    provider = _resolve_provider(req.provider, req.model, api_key)

    index_mgr = get_index()
    context, _ = build_context(req.message, index_mgr, open_files=req.open_files)
    system = build_editor_system_prompt(context)
    messages = list(req.history) + [{"role": "user", "content": req.message}]

    if provider is None:
        return JSONResponse(content={
            "response": f"No credentials for provider: {req.provider}",
            "explanation": "Provider not configured",
            "edits": [],
            "run_command": None,
        })

    max_retries = 3
    attempt = 0
    messages_copy = list(messages)
    parsed = None
    raw = ""

    while attempt <= max_retries:
        try:
            raw = await provider.complete(messages_copy, system=system)
            parsed = parse_agent_response(raw)
            break
        except (json.JSONDecodeError, ValueError) as exc:
            attempt += 1
            if attempt <= max_retries:
                messages_copy.append({"role": "assistant", "content": raw})
                messages_copy.append({"role": "user", "content": "your last response wasn't valid JSON, try again"})
            else:
                parsed = {
                    "explanation": raw,
                    "edits": [],
                    "run_command": None,
                }
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={"response": str(exc), "explanation": "", "edits": [], "run_command": None},
            )

    return JSONResponse(content={
        "response": parsed["explanation"],
        "explanation": parsed["explanation"],
        "edits": parsed["edits"],
        "run_command": parsed.get("run_command"),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Operant sidecar server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
