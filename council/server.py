import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from council import __version__, model_catalog
from council.algorithms import run_council
from council.history import (
    delete_api_provider,
    delete_session,
    delete_template,
    get_session,
    get_template,
    list_custom_cli_paths,
    list_saved_api_providers,
    list_sessions,
    list_templates,
    save_session,
    save_template,
    set_custom_cli_path,
    upsert_api_provider,
)
from council.providers import (
    PROVIDERS,
    check_all_providers_auth,
    check_provider_auth,
    clear_auth_cache,
    get_all_providers,
    get_api_key_for_provider,
    get_installed_providers,
    is_provider_installed,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_catalog.start_background_refresh()  # live model lists, refreshed daily
    # Warm the login-status cache (incl. the zcode probe) so the first page load is fast.
    threading.Thread(target=check_all_providers_auth, daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="YAC (Yet Another Council) REST API",
    version=__version__,
    description="Multi-LLM council on your existing AI CLIs and APIs, with templates and parameterized deliberation.",
)
STATIC_DIR = Path(__file__).parent / "static"

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _hostname_from_header(host_header: str) -> str:
    host_header = host_header.strip().lower()
    if host_header.startswith("["):  # IPv6 literal, e.g. [::1]:8765
        return host_header[1:].split("]", 1)[0]
    return host_header.rsplit(":", 1)[0] if ":" in host_header else host_header


@app.middleware("http")
async def reject_foreign_host(request: Request, call_next):
    # When bound to loopback, only answer requests addressed to loopback. This blocks
    # DNS-rebinding attacks (a website re-pointing its domain at 127.0.0.1 to reach this API).
    # LAN/Docker binds (e.g. 0.0.0.0) are left untouched so they keep working.
    if os.environ.get("COUNCIL_HOST", "127.0.0.1") in _LOOPBACK_HOSTS:
        if _hostname_from_header(request.headers.get("host", "")) not in _LOOPBACK_HOSTS:
            return PlainTextResponse("Invalid Host header", status_code=400)
    return await call_next(request)


def _mask_key(key: Optional[str]) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "••••••••"
    return f"{key[:4]}••••{key[-4:]}"


class ParticipantPayload(BaseModel):
    seat_id: Optional[str] = None
    provider_id: Optional[str] = None
    provider: Optional[str] = None
    name: str = ""
    model: Optional[str] = None
    effort: Optional[str] = None
    role_id: str = "general"
    role_title: str = ""
    role: Optional[str] = None
    persona: Optional[str] = None
    role_prompt: Optional[str] = None


class CouncilRequest(BaseModel):
    question: str
    template: Optional[str] = None
    algorithm: str = Field(
        default="debate",
        description="debate | karpathy | moa | blind_vote | red_team",
    )
    # Empty means "all installed providers"; resolved later off the event loop.
    active_providers: list[str] = Field(default_factory=list)
    participants: Optional[list[ParticipantPayload]] = None
    judge_provider: str = Field(default="claude")
    rounds: int = Field(default=2, ge=1, le=4)
    personas: Optional[dict[str, str]] = None
    models: Optional[dict[str, str]] = None
    efforts: Optional[dict[str, str]] = None


class CouncilAskRequest(BaseModel):
    question: Optional[str] = None
    prompt: Optional[str] = None
    template: Optional[str] = Field(
        default=None,
        description="Template ID (e.g. 'default', 'architecture-board', or custom template ID)",
    )
    algorithm: Optional[str] = None
    mode: Optional[str] = None
    method: Optional[str] = None
    providers: Optional[list[str]] = None
    active_providers: Optional[list[str]] = None
    participants: Optional[list[dict[str, Any]]] = None
    judge: Optional[str] = None
    judge_provider: Optional[str] = None
    rounds: Optional[int] = Field(default=None, ge=1, le=4)
    personas: Optional[dict[str, str]] = None
    models: Optional[dict[str, str]] = None
    efforts: Optional[dict[str, str]] = None
    save_history: bool = True


class ApiProviderPayload(BaseModel):
    id: str
    name: Optional[str] = None
    vendor: Optional[str] = None
    base_url: Optional[str] = None
    api_key: str = ""
    default_model: Optional[str] = None
    models: Optional[list[Any]] = None
    api_format: str = "openai"
    badge_color: Optional[str] = None
    enabled: bool = True


class TemplatePayload(BaseModel):
    id: str
    name: str
    description: str = ""
    algorithm: str = "debate"
    rounds: int = Field(default=2, ge=1, le=4)
    judge_provider: str = "claude"
    participants: list[dict[str, Any]] = Field(default_factory=list)
    active_providers: list[str] = Field(default_factory=list)
    models: dict[str, str] = Field(default_factory=dict)
    efforts: dict[str, str] = Field(default_factory=dict)
    personas: dict[str, str] = Field(default_factory=dict)


def _resolve_execution_params(req: CouncilAskRequest) -> dict[str, Any]:
    question_text = (req.question or req.prompt or "").strip()
    if not question_text:
        raise HTTPException(
            status_code=400,
            detail="Field 'question' or 'prompt' is required.",
        )

    has_explicit_params = any(
        [
            req.algorithm,
            req.mode,
            req.method,
            req.providers,
            req.active_providers,
            req.participants,
            req.judge,
            req.judge_provider,
            req.rounds is not None,
        ]
    )
    template_id = req.template
    if not template_id and not has_explicit_params:
        template_id = "default"

    tpl: Optional[dict] = None
    if template_id:
        tpl = get_template(template_id)
        if not tpl:
            raise HTTPException(
                status_code=404,
                detail=f"Template not found: '{template_id}'",
            )

    installed = get_installed_providers() or ["claude", "gemini", "glm"]
    algorithm = (
        req.algorithm
        or req.mode
        or req.method
        or (tpl.get("algorithm") if tpl else None)
        or "debate"
    )
    rounds = (
        req.rounds
        if req.rounds is not None
        else (int(tpl.get("rounds", 2)) if tpl else 2)
    )
    judge_provider = (
        req.judge
        or req.judge_provider
        or (tpl.get("judge_provider") if tpl else None)
        or installed[0]
    )

    participants = req.participants
    if participants is None and tpl and tpl.get("participants"):
        all_p = get_all_providers()
        tpl_parts = [
            p
            for p in tpl["participants"]
            if (p.get("provider_id") or p.get("provider")) in all_p
        ]
        installed_set = set(installed)
        installed_parts = [
            p
            for p in tpl_parts
            if (p.get("provider_id") or p.get("provider")) in installed_set
        ]
        participants = installed_parts if installed_parts else tpl_parts

    active_providers = (
        req.providers
        or req.active_providers
        or (tpl.get("active_providers") if tpl and tpl.get("active_providers") else None)
        or installed
    )
    models = {**(tpl.get("models") or {} if tpl else {}), **(req.models or {})}
    efforts = {**(tpl.get("efforts") or {} if tpl else {}), **(req.efforts or {})}
    personas = {**(tpl.get("personas") or {} if tpl else {}), **(req.personas or {})}

    return {
        "question": question_text,
        "template": template_id,
        "algorithm": algorithm,
        "rounds": max(1, min(int(rounds), 4)),
        "judge_provider": judge_provider,
        "participants": participants,
        "active_providers": active_providers,
        "models": models or None,
        "efforts": efforts or None,
        "personas": personas or None,
    }


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


class CliPathPayload(BaseModel):
    provider_id: str
    binary_path: str = ""


@app.get("/api/providers")
@app.get("/api/v1/providers")
async def get_providers(refresh: bool = False):
    if refresh:
        clear_auth_cache()
        await asyncio.to_thread(model_catalog.refresh_models, True)
    all_p = get_all_providers()
    saved_apis = list_saved_api_providers()
    auth_map = await asyncio.to_thread(check_all_providers_auth)
    result = {}
    for pid, spec in all_p.items():
        api_key = get_api_key_for_provider(pid) if spec.kind == "api" else None
        auth_info = auth_map.get(pid) or check_provider_auth(pid)
        result[pid] = {
            "id": spec.id,
            "name": spec.name,
            "vendor": spec.vendor,
            "badge_color": spec.badge_color,
            "default_model": spec.default_model,
            "default_effort": spec.default_effort,
            "available_models": spec.available_models,
            "available_efforts": spec.available_efforts,
            "default_persona": spec.default_persona,
            "binary": spec.binary,
            "binary_path": auth_info["binary_path"],
            "custom_binary_path": auth_info["custom_binary_path"],
            "kind": spec.kind,
            "base_url": spec.base_url,
            "env_key": spec.env_key,
            "api_format": spec.api_format,
            "installed": auth_info["ready"],
            "binary_installed": auth_info["binary_installed"],
            "logged_in": auth_info["logged_in"],
            "ready": auth_info["ready"],
            "auth_status": auth_info["auth_status"],
            "login_command": auth_info["login_command"],
            "install_command": auth_info["install_command"],
            "auth_message": auth_info["auth_message"],
            "live_test_model": auth_info.get("live_test_model", ""),
            "has_key": bool(api_key),
            "masked_key": _mask_key(api_key),
            "is_custom_api": pid in saved_apis and pid not in PROVIDERS,
        }
    return result


@app.post("/api/cli-paths")
@app.post("/api/v1/cli-paths")
async def api_set_cli_path(payload: CliPathPayload):
    pid = payload.provider_id.strip().lower()
    if pid not in PROVIDERS or PROVIDERS[pid].kind != "cli":
        raise HTTPException(status_code=400, detail=f"Invalid CLI provider: {pid}")
    paths = set_custom_cli_path(pid, payload.binary_path)
    clear_auth_cache(pid)
    auth_info = check_provider_auth(pid)
    return {
        "ok": True,
        "provider_id": pid,
        "custom_binary_path": paths.get(pid, ""),
        "auth": auth_info,
    }


# --- External API Providers Endpoints ---

@app.get("/api/api-providers")
@app.get("/api/v1/api-providers")
async def api_list_external_providers():
    all_p = get_all_providers()
    saved_apis = list_saved_api_providers()
    items = []
    for pid, spec in all_p.items():
        if spec.kind != "api":
            continue
        key = get_api_key_for_provider(pid)
        items.append(
            {
                "id": pid,
                "name": spec.name,
                "vendor": spec.vendor,
                "base_url": spec.base_url,
                "env_key": spec.env_key,
                "api_format": spec.api_format,
                "default_model": spec.default_model,
                "available_models": spec.available_models,
                "badge_color": spec.badge_color,
                "has_key": bool(key),
                "masked_key": _mask_key(key),
                "installed": is_provider_installed(pid),
                "is_preset": pid in PROVIDERS,
                "is_saved": pid in saved_apis,
            }
        )
    return items


@app.post("/api/api-providers")
@app.post("/api/v1/api-providers")
async def api_save_external_provider(payload: ApiProviderPayload):
    pid = payload.id.strip().lower().replace(" ", "_")
    pid = "".join(ch for ch in pid if ch.isalnum() or ch in {"_", "-"})
    if not pid:
        raise HTTPException(status_code=400, detail="Invalid provider ID")

    preset = PROVIDERS.get(pid)
    saved_existing = list_saved_api_providers().get(pid)

    name = (payload.name or (preset.name if preset else pid)).strip()
    vendor = (payload.vendor or (preset.vendor if preset else "OpenAI-Compatible API")).strip()
    base_url = (payload.base_url or (preset.base_url if preset else "")).strip()
    if not base_url:
        raise HTTPException(status_code=400, detail="base_url is required")

    default_model = (payload.default_model or (preset.default_model if preset else "")).strip()
    if not default_model:
        raise HTTPException(status_code=400, detail="default_model is required")

    api_key = payload.api_key.strip()
    current_url = ((saved_existing or {}).get("base_url") or (preset.base_url if preset else "")).rstrip("/")
    if not api_key and current_url and base_url.rstrip("/") != current_url:
        # Never send a stored (or env) key to a URL it wasn't saved for.
        raise HTTPException(
            status_code=400,
            detail="Please re-enter the API key when changing the base URL.",
        )
    if not api_key and saved_existing:
        api_key = saved_existing.get("api_key", "")

    models_list: list[dict] = []
    if payload.models:
        for m in payload.models:
            if isinstance(m, str) and m.strip():
                mid = m.strip()
                models_list.append({"id": mid, "label": mid})
            elif isinstance(m, dict) and m.get("id"):
                mid = m["id"].strip()
                lbl = m.get("label") or mid
                models_list.append({"id": mid, "label": lbl})
    elif preset:
        models_list = list(preset.available_models)

    if all(m["id"] != default_model for m in models_list):
        models_list.insert(
            0,
            {"id": default_model, "label": f"{default_model} (Default)"},
        )

    badge_color = payload.badge_color or (preset.badge_color if preset else "#06b6d4")
    saved = upsert_api_provider(
        provider_id=pid,
        name=name,
        vendor=vendor,
        base_url=base_url,
        api_key=api_key,
        default_model=default_model,
        available_models=models_list,
        api_format=payload.api_format or (preset.api_format if preset else "openai"),
        badge_color=badge_color,
        enabled=payload.enabled,
    )
    return {
        "ok": True,
        "provider": {
            **saved,
            "api_key": "",
            "masked_key": _mask_key(saved["api_key"]),
            "installed": is_provider_installed(pid),
        },
    }


@app.delete("/api/api-providers/{provider_id}")
@app.delete("/api/v1/api-providers/{provider_id}")
async def api_remove_external_provider(provider_id: str):
    delete_api_provider(provider_id)
    return {"ok": True, "id": provider_id}


# --- Templates Endpoints ---

@app.get("/api/templates")
@app.get("/api/v1/templates")
async def api_list_templates():
    return list_templates()


@app.get("/api/templates/{template_id}")
@app.get("/api/v1/templates/{template_id}")
async def api_get_template(template_id: str):
    tpl = get_template(template_id)
    if not tpl:
        raise HTTPException(status_code=404, detail=f"Template not found: {template_id}")
    return tpl


@app.post("/api/templates")
@app.post("/api/v1/templates")
async def api_save_template(payload: TemplatePayload):
    saved = save_template(
        template_id=payload.id,
        name=payload.name,
        description=payload.description,
        algorithm=payload.algorithm,
        rounds=payload.rounds,
        judge_provider=payload.judge_provider,
        participants=payload.participants,
        active_providers=payload.active_providers,
        models=payload.models,
        efforts=payload.efforts,
        personas=payload.personas,
    )
    return {"ok": True, "template": saved}


@app.delete("/api/templates/{template_id}")
@app.delete("/api/v1/templates/{template_id}")
async def api_delete_template(template_id: str):
    delete_template(template_id)
    return {"ok": True, "id": template_id}


# --- History Endpoints ---

@app.get("/api/history")
@app.get("/api/v1/history")
async def api_list_history(q: Optional[str] = None, limit: int = 100):
    """Saved sessions, newest first. `q` searches questions, answers and verdicts."""
    return await asyncio.to_thread(list_sessions, max(1, min(limit, 500)), q)


@app.get("/api/history/{session_id}")
@app.get("/api/v1/history/{session_id}")
async def api_get_history_item(session_id: str):
    item = get_session(session_id)
    if not item:
        raise HTTPException(status_code=404, detail="Session not found")
    return item


@app.delete("/api/history/{session_id}")
@app.delete("/api/v1/history/{session_id}")
async def api_delete_history_item(session_id: str):
    delete_session(session_id)
    return {"ok": True}


# --- Council Query API (Synchronous JSON & OpenAI-Compatible & SSE Stream) ---

@app.post("/api/ask")
@app.post("/api/v1/ask")
async def api_ask_council(req: CouncilAskRequest):
    params = await asyncio.to_thread(_resolve_execution_params, req)
    result = await run_council(
        question=params["question"],
        algorithm=params["algorithm"],
        active_providers=params["active_providers"],
        participants=params["participants"],
        judge_provider=params["judge_provider"],
        rounds=params["rounds"],
        personas=params["personas"],
        models=params["models"],
        efforts=params["efforts"],
    )
    res_dict = result.to_dict()
    res_dict["template"] = params["template"]
    if req.save_history:
        saved = save_session(res_dict)
        return {"ok": True, **saved}
    return {"ok": True, **res_dict}


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "default"
    messages: list[OpenAIMessage]
    rounds: Optional[int] = None
    judge: Optional[str] = None


@app.post("/v1/chat/completions")
async def openai_compatible_chat_completions(req: OpenAIChatRequest):
    user_msgs = [m.content for m in req.messages if m.role == "user"]
    question = user_msgs[-1] if user_msgs else (req.messages[-1].content if req.messages else "")
    tpl_id = req.model.replace("council/", "").strip() or "default"
    if not get_template(tpl_id):
        tpl_id = "default"

    ask_req = CouncilAskRequest(
        question=question,
        template=tpl_id,
        rounds=req.rounds,
        judge=req.judge,
    )
    params = await asyncio.to_thread(_resolve_execution_params, ask_req)
    result = await run_council(
        question=params["question"],
        algorithm=params["algorithm"],
        active_providers=params["active_providers"],
        participants=params["participants"],
        judge_provider=params["judge_provider"],
        rounds=params["rounds"],
        personas=params["personas"],
        models=params["models"],
        efforts=params["efforts"],
    )
    saved = save_session({**result.to_dict(), "template": tpl_id})
    return {
        "id": f"chatcmpl-{saved['id']}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": f"council/{tpl_id}",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.final_decision,
                },
                "finish_reason": "stop",
            }
        ],
        "council_metadata": {
            "session_id": saved["id"],
            "template": tpl_id,
            "algorithm": result.algorithm,
            "judge_provider": result.judge_provider,
            "active_providers": result.active_providers,
            "total_duration_sec": result.total_duration_sec,
        },
    }


@app.post("/api/stream")
async def stream_council(req: CouncilRequest):
    queue: asyncio.Queue[Optional[dict]] = asyncio.Queue()

    async def on_event(evt: dict) -> None:
        await queue.put(evt)

    async def runner() -> None:
        try:
            participants_dicts = (
                [p.model_dump(exclude_none=True) for p in req.participants]
                if req.participants
                else None
            )
            algorithm = req.algorithm
            rounds = req.rounds
            judge_provider = req.judge_provider
            active_providers = req.active_providers
            personas = req.personas
            models = req.models
            efforts = req.efforts

            if req.template and not participants_dicts:
                tpl = get_template(req.template)
                if tpl:
                    # Same precedence as /api/ask: request values override template values.
                    models = {**(tpl.get("models") or {}), **(models or {})} or None
                    efforts = {**(tpl.get("efforts") or {}), **(efforts or {})} or None
                    personas = {**(tpl.get("personas") or {}), **(personas or {})} or None
                    algorithm = tpl.get("algorithm") or algorithm
                    rounds = int(tpl.get("rounds") or rounds)
                    judge_provider = tpl.get("judge_provider") or judge_provider
                    if tpl.get("participants"):
                        participants_dicts = tpl["participants"]
                    if tpl.get("active_providers"):
                        active_providers = tpl["active_providers"]

            result = await run_council(
                question=req.question,
                algorithm=algorithm,
                active_providers=active_providers,
                participants=participants_dicts,
                judge_provider=judge_provider,
                rounds=rounds,
                personas=personas,
                models=models,
                efforts=efforts,
                on_event=on_event,
            )
            saved = save_session(result.to_dict())
            await queue.put({"type": "complete", "result": saved})
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    runner_task = asyncio.create_task(runner())

    async def event_generator():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            # Client disconnected (tab closed / stopped): cancel the run so CLI subprocesses are killed.
            if not runner_task.done():
                runner_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def start(host: Optional[str] = None, port: Optional[int] = None):
    bind_host = host or os.environ.get("COUNCIL_HOST", "127.0.0.1")
    bind_port = int(port or os.environ.get("COUNCIL_PORT", "8765"))
    os.environ["COUNCIL_HOST"] = bind_host  # read by the Host-header check
    uvicorn.run("council.server:app", host=bind_host, port=bind_port, reload=False)


if __name__ == "__main__":
    start()
