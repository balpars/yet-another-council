import asyncio
import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

from council import __version__
from council.history import list_custom_cli_paths, list_saved_api_providers

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


@dataclass
class ProviderSpec:
    id: str
    name: str
    vendor: str
    badge_color: str
    default_model: str
    binary: str = ""
    default_effort: str = "medium"
    available_models: list[dict[str, str]] = field(default_factory=list)
    available_efforts: list[dict[str, str]] = field(default_factory=list)
    default_persona: str = ""
    kind: str = "cli"  # "cli" | "api"
    base_url: str = ""
    env_key: str = ""
    api_format: str = "openai"  # "openai" | "anthropic"
    login_command: str = ""
    install_command: str = ""


@dataclass
class ParticipantSpec:
    seat_id: str
    provider_id: str
    name: str = ""
    model: Optional[str] = None
    effort: Optional[str] = None
    role_id: str = "general"
    role_title: str = ""
    persona: Optional[str] = None


STANDARD_EFFORTS = [
    {"id": "low", "label": "Low (Fast)"},
    {"id": "medium", "label": "Medium (Default)"},
    {"id": "high", "label": "High (Deep Thinking)"},
    {"id": "xhigh", "label": "XHigh (Extra Deep)"},
    {"id": "max", "label": "Max (Maximum Reasoning)"},
]

API_EFFORTS = [
    {"id": "default", "label": "Standard (Default)"},
    {"id": "low", "label": "Low (Fast)"},
    {"id": "medium", "label": "Medium (Balanced)"},
    {"id": "high", "label": "High (Deep Reasoning)"},
]

DEFAULT_PERSONA = "General expert: Analyze the question objectively, comprehensively, and with balanced depth."

PROVIDERS: dict[str, ProviderSpec] = {
    "claude": ProviderSpec(
        id="claude",
        name="Claude",
        vendor="Anthropic (Claude Code CLI)",
        badge_color="#d97757",
        # Aliases always resolve to the latest model in Claude Code, so this list never goes stale.
        default_model="sonnet",
        binary="claude",
        default_effort="medium",
        kind="cli",
        login_command="claude login",
        install_command="npm install -g @anthropic-ai/claude-code",
        available_models=[
            {"id": "sonnet", "label": "Sonnet — latest (Default)"},
            {"id": "opus", "label": "Opus — latest (Most Capable)"},
            {"id": "haiku", "label": "Haiku — latest (Fastest)"},
        ],
        available_efforts=STANDARD_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
    "gemini": ProviderSpec(
        id="gemini",
        name="Gemini Pro",
        vendor="Google Antigravity (agy CLI)",
        badge_color="#4285f4",
        default_model="gemini-4-argon-medium",
        binary="agy",
        default_effort="medium",
        kind="cli",
        login_command="agy login",
        install_command="brew install --cask antigravity-cli",
        available_models=[
            # Fallback only: replaced by the live `agy models` list (refreshed daily).
            {"id": "gemini-4-argon-medium", "label": "Gemini 4 Argon (Medium)"},
            {"id": "gemini-4-neon-medium", "label": "Gemini 4 Neon (Medium)"},
            {"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"},
            {"id": "gemini-4-carbon-medium", "label": "Gemini 4 Carbon (Medium)"},
            {"id": "gemini-4-hydrogen-high", "label": "Gemini 4 Hydrogen (High)"},
            {"id": "gemini-3.8-flash-medium", "label": "Gemini 3.8 Flash (Medium)"},
            {"id": "claude-opus-5-5-high", "label": "Claude Opus 5.5 (High)"},
            {"id": "claude-sonnet-5-5-medium", "label": "Claude Sonnet 5.5 (Medium)"},
            {"id": "gpt-oss-120b-medium", "label": "GPT-OSS 120B (Medium)"},
        ],
        available_efforts=STANDARD_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
    "glm": ProviderSpec(
        id="glm",
        name="GLM-5.3",
        vendor="Z.ai (ZCode CLI)",
        badge_color="#10b981",
        default_model="GLM-5.3",
        binary="zcode",
        default_effort="enabled",
        kind="cli",
        login_command="zcode login zai",
        install_command="npm install -g @z_ai/zcode",
        available_models=[
            {"id": "GLM-5.3", "label": "GLM-5.3 (Default - Flagship)"},
            {"id": "GLM-5.3-Flash", "label": "GLM-5.3-Flash (Ultra Fast)"},
            {"id": "GLM-5.2", "label": "GLM-5.2"},
            {"id": "GLM-5-Turbo", "label": "GLM-5-Turbo"},
        ],
        available_efforts=[
            {"id": "enabled", "label": "Reasoning Enabled (Default)"},
            {"id": "disabled", "label": "Reasoning Disabled (Fast)"},
        ],
        default_persona=DEFAULT_PERSONA,
    ),
    "codex": ProviderSpec(
        id="codex",
        name="OpenAI Codex",
        vendor="OpenAI (ChatGPT Plus/Pro CLI)",
        badge_color="#a855f7",
        default_model="o4-mini",
        binary="codex",
        default_effort="medium",
        kind="cli",
        login_command="codex login",
        install_command="npm install -g @openai/codex",
        available_models=[
            {"id": "o4-mini", "label": "o4-mini (Default)"},
            {"id": "o3", "label": "o3 (Deep Reasoning)"},
            {"id": "gpt-4.1", "label": "GPT-4.1"},
        ],
        available_efforts=[
            {"id": "low", "label": "Low (Fast)"},
            {"id": "medium", "label": "Medium (Default)"},
            {"id": "high", "label": "High (Deep)"},
        ],
        default_persona=DEFAULT_PERSONA,
    ),
    "ollama": ProviderSpec(
        id="ollama",
        name="Ollama (Local)",
        vendor="Local Open-Weights LLM",
        badge_color="#f59e0b",
        default_model="llama3.3",
        binary="ollama",
        default_effort="default",
        kind="cli",
        login_command="ollama serve && ollama pull llama3.3",
        install_command="brew install ollama",
        available_models=[
            {"id": "llama3.3", "label": "Llama 3.3 (Default)"},
            {"id": "qwen2.5:14b", "label": "Qwen 2.5 14B"},
            {"id": "deepseek-r1:14b", "label": "DeepSeek R1 14B"},
            {"id": "gemma3:12b", "label": "Gemma 3 12B"},
            {"id": "mistral", "label": "Mistral 7B"},
        ],
        available_efforts=[
            {"id": "default", "label": "Standard (Default)"},
        ],
        default_persona=DEFAULT_PERSONA,
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        name="DeepSeek API",
        vendor="DeepSeek (OpenAI-Compatible API)",
        badge_color="#06b6d4",
        default_model="deepseek-chat",
        binary="api:deepseek",
        default_effort="default",
        kind="api",
        base_url="https://api.deepseek.com/v1",
        env_key="DEEPSEEK_API_KEY",
        api_format="openai",
        login_command="export DEEPSEEK_API_KEY=sk-...",
        install_command="Add DEEPSEEK_API_KEY in UI or env",
        available_models=[
            {"id": "deepseek-chat", "label": "DeepSeek V3 (Default - Fast)"},
            {"id": "deepseek-reasoner", "label": "DeepSeek R1 (Deep Reasoning)"},
        ],
        available_efforts=API_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        name="OpenRouter",
        vendor="OpenRouter Multi-Model API",
        badge_color="#ec4899",
        default_model="deepseek/deepseek-r1",
        binary="api:openrouter",
        default_effort="default",
        kind="api",
        base_url="https://openrouter.ai/api/v1",
        env_key="OPENROUTER_API_KEY",
        api_format="openai",
        login_command="export OPENROUTER_API_KEY=sk-or-...",
        install_command="Add OPENROUTER_API_KEY in UI or env",
        available_models=[
            {"id": "deepseek/deepseek-r1", "label": "DeepSeek R1 (OpenRouter)"},
            {"id": "anthropic/claude-3.7-sonnet", "label": "Claude 3.7 Sonnet (OpenRouter)"},
            {"id": "openai/gpt-4.1", "label": "GPT-4.1 (OpenRouter)"},
            {"id": "google/gemini-2.5-pro-preview", "label": "Gemini 2.5 Pro (OpenRouter)"},
            {"id": "qwen/qwq-32b", "label": "Qwen QwQ 32B (OpenRouter)"},
        ],
        available_efforts=API_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
    "openai_api": ProviderSpec(
        id="openai_api",
        name="OpenAI API",
        vendor="OpenAI Platform REST API",
        badge_color="#14b8a6",
        default_model="gpt-4.1",
        binary="api:openai",
        default_effort="medium",
        kind="api",
        base_url="https://api.openai.com/v1",
        env_key="OPENAI_API_KEY",
        api_format="openai",
        login_command="export OPENAI_API_KEY=sk-...",
        install_command="Add OPENAI_API_KEY in UI or env",
        available_models=[
            {"id": "gpt-4.1", "label": "GPT-4.1 (Default)"},
            {"id": "o4-mini", "label": "o4-mini (Reasoning)"},
            {"id": "o3", "label": "o3 (Deep Reasoning)"},
            {"id": "gpt-4o", "label": "GPT-4o"},
        ],
        available_efforts=API_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
    "groq": ProviderSpec(
        id="groq",
        name="Groq API",
        vendor="Groq LPU Ultra-Fast API",
        badge_color="#f97316",
        default_model="llama-3.3-70b-versatile",
        binary="api:groq",
        default_effort="default",
        kind="api",
        base_url="https://api.groq.com/openai/v1",
        env_key="GROQ_API_KEY",
        api_format="openai",
        login_command="export GROQ_API_KEY=gsk_...",
        install_command="Add GROQ_API_KEY in UI or env",
        available_models=[
            {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3 70B Versatile (Default)"},
            {"id": "deepseek-r1-distill-llama-70b", "label": "DeepSeek R1 Distill Llama 70B"},
            {"id": "qwen-qwq-32b", "label": "Qwen QwQ 32B"},
        ],
        available_efforts=API_EFFORTS,
        default_persona=DEFAULT_PERSONA,
    ),
}


def get_all_providers() -> dict[str, ProviderSpec]:
    merged: dict[str, ProviderSpec] = dict(PROVIDERS)
    saved_apis = list_saved_api_providers()
    for pid, cfg in saved_apis.items():
        if pid in merged and merged[pid].kind == "api":
            base = merged[pid]
            models = cfg.get("available_models") or base.available_models
            merged[pid] = ProviderSpec(
                id=pid,
                name=cfg.get("name") or base.name,
                vendor=cfg.get("vendor") or base.vendor,
                badge_color=cfg.get("badge_color") or base.badge_color,
                default_model=cfg.get("default_model") or base.default_model,
                binary=f"api:{pid}",
                default_effort=base.default_effort,
                available_models=models,
                available_efforts=base.available_efforts,
                default_persona=base.default_persona,
                kind="api",
                base_url=cfg.get("base_url") or base.base_url,
                env_key=base.env_key,
                api_format=cfg.get("api_format") or base.api_format,
                login_command=base.login_command,
                install_command=base.install_command,
            )
        elif pid not in merged:
            models = cfg.get("available_models") or [
                {"id": cfg["default_model"], "label": cfg["default_model"]}
            ]
            merged[pid] = ProviderSpec(
                id=pid,
                name=cfg.get("name") or pid,
                vendor=cfg.get("vendor") or "Custom API Provider",
                badge_color=cfg.get("badge_color") or "#06b6d4",
                default_model=cfg["default_model"],
                binary=f"api:{pid}",
                default_effort="default",
                available_models=models,
                available_efforts=API_EFFORTS,
                default_persona=DEFAULT_PERSONA,
                kind="api",
                base_url=cfg["base_url"],
                env_key="",
                api_format=cfg.get("api_format") or "openai",
                login_command="Add API key in UI",
                install_command="Add API key in UI",
            )
    return {pid: _with_live_models(spec, user_pinned_default=pid in saved_apis) for pid, spec in merged.items()}


def _with_live_models(spec: ProviderSpec, user_pinned_default: bool) -> ProviderSpec:
    """Swap in the daily-refreshed model list (see model_catalog), if one is cached."""
    from council.model_catalog import get_cached_models

    live = get_cached_models(spec.id)
    if not live:
        return spec
    models = list(live)
    ids = {m["id"] for m in models}
    default = spec.default_model
    if default not in ids:
        if user_pinned_default:
            # The user chose this default explicitly: keep it selectable.
            models.insert(0, {"id": default, "label": f"{default} (Default)"})
        else:
            # Our built-in default was retired upstream: fall back to the first live model.
            default = models[0]["id"]
    return dataclasses.replace(spec, available_models=models, default_model=default)


def get_api_key_for_provider(provider_id: str) -> Optional[str]:
    saved = list_saved_api_providers()
    if provider_id in saved:
        entry = saved[provider_id]
        if not entry.get("enabled", True):
            return None
        if entry.get("api_key"):
            return entry["api_key"]
    spec = PROVIDERS.get(provider_id)
    if spec and spec.env_key:
        val = os.environ.get(spec.env_key, "").strip()
        if val:
            return val
    return None


def resolve_binary(binary_name: str, provider_id: Optional[str] = None) -> Optional[str]:
    if not binary_name or binary_name.startswith("api:"):
        return None

    custom_paths = list_custom_cli_paths()
    effective_pid = provider_id
    if not effective_pid:
        for pid, spec in PROVIDERS.items():
            if spec.binary == binary_name:
                effective_pid = pid
                break

    if effective_pid and effective_pid in custom_paths:
        cpath = custom_paths[effective_pid].strip()
        if cpath:
            expanded = Path(cpath).expanduser()
            if expanded.is_file() and os.access(expanded, os.X_OK):
                return str(expanded)
            found_custom = shutil.which(cpath)
            if found_custom:
                return found_custom
            return None

    expanded_bin = Path(binary_name).expanduser()
    if ("/" in binary_name or binary_name.startswith("~")) and expanded_bin.is_file() and os.access(expanded_bin, os.X_OK):
        return str(expanded_bin)

    found = shutil.which(binary_name)
    if found:
        return found
    extra_dirs = [
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path.home() / ".local" / "bin",
        Path.home() / ".nvm" / "current" / "bin",
    ]
    for d in extra_dirs:
        candidate = d / binary_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


_AUTH_CACHE: dict[str, tuple[float, bool]] = {}
_RUNTIME_INVALID_TOKENS: dict[str, str] = {}

AUTH_ERROR_PATTERNS = (
    "project_token_login_failed",
    "error: turn execution failed",
    "not logged in",
    "please run claude login",
    "please login",
    "login required",
    "oauth token has expired",
    "token_expired",
    "token has expired",
    "expired token",
    "invalid_token",
    "invalid token",
    "invalid_grant",
    "unauthenticated",
    "authentication_error",
    "authentication failed",
    "auth_unavailable",
    "credentials-unavailable",
    "invalid api key",
    "invalid_api_key",
    "http 401",
    "status 401",
    "401 unauthorized",
)


def clear_auth_cache(provider_id: Optional[str] = None) -> None:
    for key in [k for k in _live_tests if provider_id in (None, k[0])]:
        _live_tests.pop(key, None)
    if provider_id:
        _AUTH_CACHE.pop(provider_id, None)
        _RUNTIME_INVALID_TOKENS.pop(provider_id, None)
    else:
        _AUTH_CACHE.clear()
        _RUNTIME_INVALID_TOKENS.clear()


def mark_provider_token_invalid(provider_id: str, reason: str = "Token expired or invalid") -> None:
    _RUNTIME_INVALID_TOKENS[provider_id] = reason
    _AUTH_CACHE[provider_id] = (time.monotonic(), False)


# --- Login detection --------------------------------------------------------------
# Privacy rule: we never read, parse or decrypt another tool's credential files.
# We only use each CLI's own status command, env vars, or whether a login file *exists*.
# If a token turns out to be expired, the first real call fails and
# mark_provider_token_invalid() flags the provider (see ask_provider).


def _check_claude_logged_in(binary_path: str) -> bool:
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return True
    try:
        res = subprocess.run(
            [binary_path, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        data = json.loads((res.stdout or "").strip() or "{}")
        if isinstance(data, dict) and "loggedIn" in data:
            return bool(data["loggedIn"])
    except Exception:
        pass
    # Status unknown (old CLI version, timeout): let the first call decide.
    return True


def _zcode_login_file_exists() -> bool:
    # zcode has no status command; only check that a login exists (contents are never read).
    if os.environ.get("ZAI_API_KEY", "").strip():
        return True
    home = Path.home()
    return any(
        c.is_file()
        for c in (
            home / ".zcode" / "cli-standalone" / ".zcode" / "v2" / "credentials.json",
            home / ".zcode" / "v2" / "credentials.json",
        )
    )


# --- Live test ------------------------------------------------------------------
# A tiny real prompt per installed CLI, so problems show up before a council starts
# instead of after a multi-minute timeout. It answers what a status command can't:
# expired server-side logins (zcode tokens last ~1h), exhausted credits / rate limits
# (per model: agy's Gemini credits are separate from its GPT-OSS / Claude models),
# and CLIs that hang. Results are cached per (provider, model).
LIVE_TEST_PROMPT = "Reply with exactly: OK"
LIVE_TEST_TIMEOUT_SEC = 45
LIVE_TEST_OK_TTL_SEC = 20 * 60
LIVE_TEST_FAIL_TTL_SEC = 120
LIVE_TESTED_PROVIDERS = {"claude", "gemini", "glm", "codex"}  # ollama: a test would load the model; server check suffices
_live_tests: dict[tuple[str, str], dict] = {}
_live_test_locks: dict[tuple[str, str], threading.Lock] = {}
_live_test_locks_guard = threading.Lock()


def _live_tests_enabled() -> bool:
    return os.environ.get("COUNCIL_DISABLE_LIVE_TEST", "").strip().lower() not in {"1", "true", "yes"}


def _run_live_test(spec: "ProviderSpec", binary_path: str, model: str) -> dict:
    # Cheapest effort setting: we only care whether the CLI answers at all.
    # (agy ignores this when the model id already carries an effort, see _build_command.)
    effort = "disabled" if spec.id == "glm" else "low"
    started = time.monotonic()
    try:
        cmd = _build_command(spec.id, LIVE_TEST_PROMPT, model_override=model, effort_override=effort)
        with tempfile.TemporaryDirectory(prefix=f"council_livetest_{spec.id}_") as tmp_cwd:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=LIVE_TEST_TIMEOUT_SEC,
                cwd=tmp_cwd,
                env=_cli_env(spec.id, tmp_cwd, model, effort),
            )
    except subprocess.TimeoutExpired:
        return {
            "status": "not_responding",
            "message": f"{spec.name} did not answer a test prompt within {LIVE_TEST_TIMEOUT_SEC}s.",
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)[:300]}

    stdout = _clean_output(res.stdout or "")
    stderr = _clean_output(res.stderr or "")
    lower = f"{stdout}\n{stderr}".lower()
    looks_failed = res.returncode != 0 or not stdout
    duration = round(time.monotonic() - started, 1)
    if looks_failed and any(pat in lower for pat in AUTH_ERROR_PATTERNS):
        return {"status": "login_required", "message": f"Login required — Run: {spec.login_command}", "duration": duration}
    if looks_failed and any(pat in lower for pat in QUOTA_ERROR_PATTERNS):
        return {"status": "quota_limited", "message": _friendly_cli_error(spec, stderr or stdout, res.returncode), "duration": duration}
    if looks_failed:
        return {"status": "error", "message": _friendly_cli_error(spec, stderr or stdout, res.returncode), "duration": duration}
    return {"status": "ok", "message": "", "duration": duration}


def live_test(provider_id: str, model: Optional[str] = None, force: bool = False) -> dict:
    """status: ok | login_required | quota_limited | not_responding | error | skipped"""
    spec = get_all_providers().get(provider_id)
    if not _live_tests_enabled() or not spec or spec.kind != "cli" or provider_id not in LIVE_TESTED_PROVIDERS:
        return {"status": "skipped", "message": ""}
    binary_path = resolve_binary(spec.binary, provider_id=provider_id)
    if not binary_path:
        return {"status": "skipped", "message": ""}
    model = model or spec.default_model
    key = (provider_id, model)
    with _live_test_locks_guard:
        lock = _live_test_locks.setdefault(key, threading.Lock())
    with lock:  # concurrent callers share one test
        entry = _live_tests.get(key)
        if entry and not force:
            ttl = LIVE_TEST_OK_TTL_SEC if entry["status"] == "ok" else LIVE_TEST_FAIL_TTL_SEC
            if time.time() - entry["ts"] < ttl:
                return entry
        entry = {**_run_live_test(spec, binary_path, model), "model": model, "ts": time.time()}
        _live_tests[key] = entry
        return entry


def _check_codex_logged_in() -> bool:
    # Only check that a login exists; never read its contents.
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return True
    return (Path.home() / ".codex" / "auth.json").is_file()


def _check_ollama_ready() -> bool:
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.45) as resp:
            if resp.status != 200:
                return False
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return isinstance(body, dict) and "models" in body
    except Exception:
        return False


def _is_cli_logged_in(provider_id: str, binary_path: str) -> bool:
    if provider_id in _RUNTIME_INVALID_TOKENS:
        return False

    now = time.monotonic()
    cached = _AUTH_CACHE.get(provider_id)
    # "Logged in" is cached longer: a real auth failure invalidates it immediately anyway.
    # "Not logged in" is re-checked quickly so a fresh login is picked up.
    if cached and (now - cached[0]) < (300.0 if cached[1] else 12.0):
        return cached[1]

    if provider_id == "claude":
        logged_in = _check_claude_logged_in(binary_path)
    elif provider_id == "gemini":
        logged_in = True  # decided by the live test
    elif provider_id == "glm":
        logged_in = _zcode_login_file_exists()
    elif provider_id == "codex":
        logged_in = _check_codex_logged_in()
    elif provider_id == "ollama":
        logged_in = _check_ollama_ready()
    else:
        logged_in = True

    _AUTH_CACHE[provider_id] = (now, logged_in)
    return logged_in


def check_provider_auth(provider_id: str) -> dict:
    all_p = get_all_providers()
    spec = all_p.get(provider_id)
    custom_paths = list_custom_cli_paths()
    custom_path = custom_paths.get(provider_id, "")
    if not spec:
        return {
            "binary_installed": False,
            "logged_in": False,
            "ready": False,
            "auth_status": "not_installed",
            "binary_path": "",
            "custom_binary_path": custom_path,
            "login_command": "",
            "install_command": "",
            "auth_message": f"Unknown provider: {provider_id}",
        }

    if spec.kind == "api":
        raw_key = get_api_key_for_provider(provider_id)
        has_key = bool(raw_key and len(raw_key.strip()) >= 8)
        token_invalid_reason = _RUNTIME_INVALID_TOKENS.get(provider_id)
        is_valid_key = has_key and not token_invalid_reason
        return {
            "binary_installed": has_key,
            "logged_in": is_valid_key,
            "ready": is_valid_key,
            "auth_status": "ready" if is_valid_key else ("login_required" if has_key else "not_installed"),
            "binary_path": "",
            "custom_binary_path": "",
            "login_command": spec.login_command,
            "install_command": spec.install_command,
            "auth_message": (
                "API Key Ready"
                if is_valid_key
                else (
                    f"API Key Invalid/Expired ({token_invalid_reason})"
                    if token_invalid_reason
                    else f"API Key Required ({spec.env_key or 'Add key in UI'})"
                )
            ),
        }

    binary_path = resolve_binary(spec.binary, provider_id=provider_id)
    if not binary_path:
        return {
            "binary_installed": False,
            "logged_in": False,
            "ready": False,
            "auth_status": "not_installed",
            "binary_path": "",
            "custom_binary_path": custom_path,
            "login_command": spec.login_command,
            "install_command": spec.install_command,
            "auth_message": f"Not installed ({custom_path or spec.binary} not found)",
        }

    base = {
        "binary_installed": True,
        "binary_path": binary_path,
        "custom_binary_path": custom_path,
        "login_command": spec.login_command,
        "install_command": spec.install_command,
    }
    login_required = {
        **base,
        "logged_in": False,
        "ready": False,
        "auth_status": "login_required",
        "auth_message": f"Login required — Run: {spec.login_command}",
    }
    if not _is_cli_logged_in(provider_id, binary_path):
        return login_required

    # Tiny real prompt with the provider's default model (cached; see live_test).
    test = live_test(provider_id)
    status = test["status"]
    if status == "login_required":
        return login_required
    if status == "not_responding":
        return {**base, "logged_in": True, "ready": False, "auth_status": "not_responding", "auth_message": test["message"]}
    if status == "quota_limited":
        # Still selectable: limits are per model (e.g. agy's GPT-OSS works when Gemini credits are used up).
        return {
            **base,
            "logged_in": True,
            "ready": True,
            "auth_status": "quota_limited",
            "auth_message": f"{test['message']} (model: {test.get('model')})",
            "live_test_model": test.get("model", ""),
        }
    message = f"Ready ({binary_path})"
    if status == "error":
        message = f"Ready, but the test prompt failed: {test['message']}"
    return {**base, "logged_in": True, "ready": True, "auth_status": "ready", "auth_message": message}


def check_all_providers_auth() -> dict[str, dict]:
    all_p = get_all_providers()
    pids = list(all_p.keys())
    with ThreadPoolExecutor(max_workers=max(1, len(pids))) as pool:
        results = list(pool.map(check_provider_auth, pids))
    return dict(zip(pids, results))


def is_provider_installed(provider_id: str) -> bool:
    info = check_provider_auth(provider_id)
    return bool(info["ready"])


def get_installed_providers() -> list[str]:
    all_p = get_all_providers()
    return [pid for pid in all_p if is_provider_installed(pid)]


@dataclass
class ModelResponse:
    provider_id: str
    provider_name: str
    model: str
    effort: str
    content: str
    duration_sec: float
    ok: bool = True
    error: Optional[str] = None
    base_provider_id: str = ""
    role_title: str = ""
    metadata: dict = field(default_factory=dict)


def _clean_output(raw: str) -> str:
    text = ANSI_ESCAPE_RE.sub("", raw)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("ZCode Built-in "):
            continue
        if stripped.startswith("⠋") or stripped.startswith("⠙") or "Fetching available models" in stripped:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _build_command(
    base_provider_id: str,
    prompt: str,
    model_override: Optional[str] = None,
    effort_override: Optional[str] = None,
) -> list[str]:
    all_p = get_all_providers()
    spec = all_p[base_provider_id]
    binary = resolve_binary(spec.binary, provider_id=base_provider_id)
    if not binary:
        raise FileNotFoundError(
            f"CLI binary '{spec.binary}' not found. Please install {spec.name} ({spec.vendor})."
        )

    model = model_override or spec.default_model
    effort = effort_override or spec.default_effort

    if base_provider_id == "claude":
        cmd = [
            binary,
            "-p",
            prompt,
            "--tools",
            "",
            "--output-format",
            "text",
            "--model",
            model,
        ]
        if effort and effort in {"low", "medium", "high", "xhigh", "max"}:
            cmd.extend(["--effort", effort])
        return cmd

    if base_provider_id == "gemini":
        # Not --mode plan: in agy that is a planning workflow which, on longer prompts,
        # writes a plan file and waits for approval instead of answering. Print mode with
        # slash commands disabled answers directly (runs in an empty temp dir; tested to
        # write no files). Disabling slash commands also keeps prompt text from being
        # read as a command; the prefix below is a second guard.
        if prompt.lstrip().startswith("/"):
            prompt = f"Question: {prompt}"
        cmd = [
            binary,
            "--disable-slash-commands",
            "--model",
            model,
        ]
        # agy model ids usually carry the effort ("gemini-4-neon-high", "gpt-oss-120b-medium"),
        # and agy rejects a --effort that conflicts with it. Only pass --effort when it doesn't.
        efforts = ("low", "medium", "high", "xhigh", "max")
        model_has_effort = any(model.endswith(f"-{e}") for e in efforts)
        if effort in efforts and not model_has_effort:
            cmd.extend(["--effort", effort])
        cmd.extend(["-p", prompt])
        return cmd

    if base_provider_id == "glm":
        return [
            binary,
            "-p",
            prompt,
            "--mode",
            "plan",
            "--disallowed-tools",
            "Bash Edit Write Read Glob Grep WebSearch WebFetch",
            "--no-color",
        ]

    if base_provider_id == "codex":
        cmd = [
            binary,
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "-m",
            model,
        ]
        if effort and effort in {"low", "medium", "high"}:
            cmd.extend(["-c", f'model_reasoning_effort="{effort}"'])
        cmd.append(prompt)
        return cmd

    if base_provider_id == "ollama":
        return [
            binary,
            "run",
            model,
            prompt,
        ]

    raise ValueError(f"Unknown provider: {base_provider_id}")


def _cli_env(base_pid: str, tmp_cwd: str, model: str, effort: str) -> dict:
    """Environment for running a provider CLI inside tmp_cwd (shared by real calls and live tests)."""
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)
    env.pop("CLAUDE_CODE_ENTRYPOINT", None)
    if base_pid == "glm":
        # zcode picks its model from a provider config file.
        selection: dict = {"providerId": "account:zai-individual-coding-plan", "modelId": model}
        if effort in {"enabled", "disabled"}:
            selection["options"] = {"reasoningLevel": effort}
        cfg_path = Path(tmp_cwd) / "provider_config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "config": {
                        "providerOrder": [],
                        "providerConfigRules": {"providerRules": []},
                        "modelConfigRules": {"providerModelRules": [], "manualProviderModelRules": []},
                        "defaultModelSelection": selection,
                    },
                }
            ),
            encoding="utf-8",
        )
        env["ZCODE_PERSONAL_PROVIDER_CONFIG_FILE"] = str(cfg_path)
    return env


def _call_http_api_sync(
    spec: ProviderSpec,
    api_key: str,
    model: str,
    effort: str,
    prompt: str,
    system_role: Optional[str],
    timeout_sec: float,
) -> str:
    base_url = spec.base_url.rstrip("/")
    if spec.api_format == "anthropic":
        url = f"{base_url}/messages" if not base_url.endswith("/messages") else base_url
        payload: dict = {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_role:
            payload["system"] = system_role
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "User-Agent": f"YAC/{__version__}",
        }
    else:
        url = (
            f"{base_url}/chat/completions"
            if not base_url.endswith("/chat/completions")
            else base_url
        )
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "messages": messages,
        }
        if effort in {"low", "medium", "high"} and (
            model.startswith("o1") or model.startswith("o3") or model.startswith("o4")
        ):
            payload["reasoning_effort"] = effort
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": f"YAC/{__version__}",
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_body)
    except urllib.error.HTTPError as he:
        err_body = he.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            err_msg = err_json.get("error", {}).get("message") or err_body
        except Exception:
            err_msg = err_body
        raise RuntimeError(f"HTTP {he.code}: {err_msg[:400]}")
    except Exception as exc:
        raise RuntimeError(f"API connection error ({url}): {exc}")

    if spec.api_format == "anthropic":
        blocks = data.get("content", [])
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts).strip()

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"API returned empty response: {str(data)[:300]}")
    msg = choices[0].get("message") or {}
    return (msg.get("content") or "").strip()


# Framing sent to every council member. Several providers are coding agents (agy, zcode,
# codex) that like to plan, use tools or ask for approval; a debate needs a direct answer.
COUNCIL_MEMBER_INSTRUCTIONS = (
    "You are a member of an LLM debate council. Answer directly and completely in this "
    "single response. Do not ask for confirmation or clarification, do not write plans or "
    "files, and do not use tools; just give your answer."
)


# Per-call limit. Later debate rounds send long prompts (every peer's answer), and some
# CLIs (e.g. zcode with reasoning on) need well over 3 minutes for them.
# Override with COUNCIL_TIMEOUT_SEC.
DEFAULT_TIMEOUT_SEC = float(os.environ.get("COUNCIL_TIMEOUT_SEC") or 300)


QUOTA_ERROR_PATTERNS = (
    "resource_exhausted",
    "code 429",
    "http 429",
    "status 429",
    "rate limit",
    "rate_limit",
    "quota",
    "credits balance",
    "usage limit",
    "too many requests",
)


def _friendly_cli_error(spec: ProviderSpec, stderr_text: str, returncode: Optional[int]) -> str:
    """Turn raw CLI stderr into a short message a user can act on."""
    # Drop CLI warnings/noise; keep the actual error lines.
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip() and not ln.strip().lower().startswith("warning:")]
    lower = "\n".join(lines).lower()
    # The most human line: prefer one starting with "error:", else the first remaining line.
    detail = next((ln for ln in lines if ln.lower().startswith("error:")), lines[0] if lines else "")
    detail = detail.removeprefix("error:").removeprefix("Error:").strip()

    if any(pat in lower for pat in QUOTA_ERROR_PATTERNS):
        msg = f"{spec.name} usage limit reached (quota / rate limit). Try again later or pick another model."
        return f"{msg} Details: {detail[:200]}" if detail else msg
    if spec.login_command and any(
        k in lower for k in ("login", "not logged in", "auth", "unauthorized", "401", "credential", "api key")
    ):
        return f"{detail[:300]} — Run in terminal: {spec.login_command}"
    return (detail or f"Exit code: {returncode}")[:500]


async def ask_provider(
    provider_id: str,
    prompt: str,
    system_role: Optional[str] = None,
    model_override: Optional[str] = None,
    effort_override: Optional[str] = None,
    seat_id: Optional[str] = None,
    display_name: Optional[str] = None,
    role_title: str = "",
    timeout_sec: Optional[float] = None,
) -> ModelResponse:
    timeout_sec = timeout_sec or DEFAULT_TIMEOUT_SEC
    all_p = get_all_providers()
    base_pid = provider_id if provider_id in all_p else provider_id.split("__")[0]
    if base_pid not in all_p:
        return ModelResponse(
            provider_id=seat_id or provider_id,
            provider_name=display_name or provider_id,
            base_provider_id=base_pid,
            role_title=role_title,
            model=model_override or "",
            effort=effort_override or "",
            content="",
            duration_sec=0.0,
            ok=False,
            error=f"Unknown provider: {base_pid}",
        )

    spec = all_p[base_pid]
    effective_seat_id = seat_id or provider_id
    effective_name = display_name or spec.name
    effective_model = model_override or spec.default_model
    effective_effort = effort_override or spec.default_effort

    start_time = time.monotonic()

    if spec.kind == "api":
        api_key = get_api_key_for_provider(base_pid)
        if not api_key:
            return ModelResponse(
                provider_id=effective_seat_id,
                provider_name=effective_name,
                base_provider_id=base_pid,
                role_title=role_title,
                model=effective_model,
                effort=effective_effort,
                content="",
                duration_sec=0.0,
                ok=False,
                error=f"No API key configured for {spec.name}. Add it via 'API & Templates' or set {spec.env_key or 'API_KEY'}.",
            )
        try:
            content = await asyncio.to_thread(
                _call_http_api_sync,
                spec,
                api_key,
                effective_model,
                effective_effort,
                prompt,
                f"{COUNCIL_MEMBER_INSTRUCTIONS}\n\n{system_role}" if system_role else COUNCIL_MEMBER_INSTRUCTIONS,
                timeout_sec,
            )
            elapsed = round(time.monotonic() - start_time, 2)
            return ModelResponse(
                provider_id=effective_seat_id,
                provider_name=effective_name,
                base_provider_id=base_pid,
                role_title=role_title,
                model=effective_model,
                effort=effective_effort,
                content=content,
                duration_sec=elapsed,
                ok=True,
            )
        except Exception as exc:
            elapsed = round(time.monotonic() - start_time, 2)
            err_str = str(exc)
            lower_err = err_str.lower()
            if any(
                k in lower_err
                for k in ("http 401", "http 403", "invalid_api_key", "invalid api key", "unauthorized", "authentication", "expired")
            ):
                mark_provider_token_invalid(base_pid, err_str[:120])
            return ModelResponse(
                provider_id=effective_seat_id,
                provider_name=effective_name,
                base_provider_id=base_pid,
                role_title=role_title,
                model=effective_model,
                effort=effective_effort,
                content="",
                duration_sec=elapsed,
                ok=False,
                error=err_str,
            )

    # Runs CLI auth probes (subprocesses with multi-second timeouts); keep them off the event loop.
    auth_info = await asyncio.to_thread(check_provider_auth, base_pid)
    if not auth_info["binary_installed"]:
        cmd_hint = (
            f"{spec.install_command} && {spec.login_command}"
            if spec.install_command and spec.login_command
            else (spec.install_command or spec.login_command)
        )
        return ModelResponse(
            provider_id=effective_seat_id,
            provider_name=effective_name,
            base_provider_id=base_pid,
            role_title=role_title,
            model=effective_model,
            effort=effective_effort,
            content="",
            duration_sec=0.0,
            ok=False,
            error=f"CLI '{spec.binary}' is not installed. Run in terminal: {cmd_hint}",
        )

    if auth_info["logged_in"] and auth_info.get("auth_status") != "not_responding":
        # Pre-flight with the seat's own model, so a dead login, used-up credits or a hanging
        # CLI fails in seconds here instead of after the full timeout below.
        test = await asyncio.to_thread(live_test, base_pid, effective_model)
        if test["status"] in {"login_required", "quota_limited", "not_responding"}:
            if test["status"] == "login_required":
                mark_provider_token_invalid(base_pid, test["message"][:120])
            return ModelResponse(
                provider_id=effective_seat_id,
                provider_name=effective_name,
                base_provider_id=base_pid,
                role_title=role_title,
                model=effective_model,
                effort=effective_effort,
                content="",
                duration_sec=0.0,
                ok=False,
                error=f"⚠️ {test['message']}",
            )
    if auth_info.get("auth_status") == "not_responding":
        return ModelResponse(
            provider_id=effective_seat_id,
            provider_name=effective_name,
            base_provider_id=base_pid,
            role_title=role_title,
            model=effective_model,
            effort=effective_effort,
            content="",
            duration_sec=0.0,
            ok=False,
            error=f"⚠️ {auth_info['auth_message']}",
        )

    if not auth_info["logged_in"]:
        return ModelResponse(
            provider_id=effective_seat_id,
            provider_name=effective_name,
            base_provider_id=base_pid,
            role_title=role_title,
            model=effective_model,
            effort=effective_effort,
            content="",
            duration_sec=0.0,
            ok=False,
            error=f"⚠️ {spec.name} is not logged in. Run in terminal: {spec.login_command}",
        )

    full_prompt = f"[Council Instructions: {COUNCIL_MEMBER_INSTRUCTIONS}]\n"
    if system_role:
        full_prompt += f"[System Role / Persona: {system_role}]\n"
    full_prompt += f"\n{prompt}"

    try:
        cmd = _build_command(
            base_pid,
            full_prompt,
            model_override=effective_model,
            effort_override=effective_effort,
        )
    except Exception as exc:
        return ModelResponse(
            provider_id=effective_seat_id,
            provider_name=effective_name,
            base_provider_id=base_pid,
            role_title=role_title,
            model=effective_model,
            effort=effective_effort,
            content="",
            duration_sec=0.0,
            ok=False,
            error=str(exc),
        )

    try:
        with tempfile.TemporaryDirectory(prefix=f"council_{effective_seat_id}_") as tmp_cwd:
            env = _cli_env(base_pid, tmp_cwd, effective_model, effective_effort)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmp_cwd,
                env=env,
            )
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_sec
                )
            except asyncio.CancelledError:
                # Client went away / run was cancelled: don't leave the CLI burning quota.
                proc.kill()
                await proc.wait()
                raise
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                elapsed = round(time.monotonic() - start_time, 2)
                return ModelResponse(
                    provider_id=effective_seat_id,
                    provider_name=effective_name,
                    base_provider_id=base_pid,
                    role_title=role_title,
                    model=effective_model,
                    effort=effective_effort,
                    content="",
                    duration_sec=elapsed,
                    ok=False,
                    error=f"Timeout ({timeout_sec}s)",
                )

            elapsed = round(time.monotonic() - start_time, 2)
            stdout_text = _clean_output(stdout_bytes.decode("utf-8", errors="replace"))
            stderr_text = _clean_output(stderr_bytes.decode("utf-8", errors="replace"))
            combined_out = f"{stdout_text}\n{stderr_text}"
            # Only treat auth-error phrases as a login failure when the run failed or produced
            # almost nothing. A real answer may legitimately discuss "401 Unauthorized",
            # "invalid token", etc. (and debate rounds quote peers' answers verbatim).
            looks_failed = proc.returncode != 0 or len(stdout_text) < 200
            if looks_failed and any(pat in combined_out.lower() for pat in AUTH_ERROR_PATTERNS):
                mark_provider_token_invalid(base_pid, combined_out.strip()[:120])
                return ModelResponse(
                    provider_id=effective_seat_id,
                    provider_name=effective_name,
                    base_provider_id=base_pid,
                    role_title=role_title,
                    model=effective_model,
                    effort=effective_effort,
                    content="",
                    duration_sec=elapsed,
                    ok=False,
                    error=f"⚠️ {spec.name} token is invalid or expired. Run in terminal: {spec.login_command}",
                )

            if proc.returncode != 0 and not stdout_text:
                err_msg = _friendly_cli_error(spec, stderr_text, proc.returncode)
                return ModelResponse(
                    provider_id=effective_seat_id,
                    provider_name=effective_name,
                    base_provider_id=base_pid,
                    role_title=role_title,
                    model=effective_model,
                    effort=effective_effort,
                    content="",
                    duration_sec=elapsed,
                    ok=False,
                    error=err_msg[:500],
                )

            return ModelResponse(
                provider_id=effective_seat_id,
                provider_name=effective_name,
                base_provider_id=base_pid,
                role_title=role_title,
                model=effective_model,
                effort=effective_effort,
                content=stdout_text or stderr_text,
                duration_sec=elapsed,
                ok=True,
            )
    except Exception as exc:
        elapsed = round(time.monotonic() - start_time, 2)
        return ModelResponse(
            provider_id=effective_seat_id,
            provider_name=effective_name,
            base_provider_id=base_pid,
            role_title=role_title,
            model=effective_model,
            effort=effective_effort,
            content="",
            duration_sec=elapsed,
            ok=False,
            error=str(exc),
        )


EventCallback = Optional[Callable[[dict], Awaitable[None]]]


def normalize_participants(
    active_providers: Optional[list[str]] = None,
    participants: Optional[list[dict | ParticipantSpec]] = None,
    personas: Optional[dict[str, str]] = None,
    models: Optional[dict[str, str]] = None,
    efforts: Optional[dict[str, str]] = None,
) -> list[ParticipantSpec]:
    all_p = get_all_providers()
    personas = personas or {}
    models = models or {}
    efforts = efforts or {}

    if participants:
        specs: list[ParticipantSpec] = []
        counts_by_pid: dict[str, int] = {}
        for idx, item in enumerate(participants, start=1):
            if isinstance(item, ParticipantSpec):
                p = item
            else:
                pid = item.get("provider_id") or item.get("provider") or "claude"
                sid = item.get("seat_id") or f"{pid}_{idx}"
                p = ParticipantSpec(
                    seat_id=sid,
                    provider_id=pid,
                    name=item.get("name", ""),
                    model=item.get("model"),
                    effort=item.get("effort"),
                    role_id=item.get("role_id", "general"),
                    role_title=item.get("role_title") or item.get("role", ""),
                    persona=item.get("persona") or item.get("role_prompt"),
                )
            if p.provider_id not in all_p:
                continue
            counts_by_pid[p.provider_id] = counts_by_pid.get(p.provider_id, 0) + 1
            specs.append(p)

        idx_tracker: dict[str, int] = {}
        for p in specs:
            base = all_p[p.provider_id]
            idx_tracker[p.provider_id] = idx_tracker.get(p.provider_id, 0) + 1
            if not p.model:
                p.model = models.get(p.seat_id) or models.get(p.provider_id) or base.default_model
            if not p.effort:
                p.effort = efforts.get(p.seat_id) or efforts.get(p.provider_id) or base.default_effort
            if p.persona is None:
                p.persona = personas.get(p.seat_id) or personas.get(p.provider_id) or base.default_persona
            if not p.name:
                if counts_by_pid[p.provider_id] > 1:
                    suffix = f" #{idx_tracker[p.provider_id]}"
                    role_part = f" ({p.role_title})" if p.role_title else ""
                    p.name = f"{base.name}{suffix}{role_part}"
                else:
                    role_part = f" ({p.role_title})" if p.role_title and p.role_id != "general" else ""
                    p.name = f"{base.name}{role_part}"
        if specs:
            return specs

    pids = [pid for pid in (active_providers or get_installed_providers() or ["claude", "gemini", "glm"]) if pid in all_p]
    result: list[ParticipantSpec] = []
    counts: dict[str, int] = {}
    for pid in pids:
        counts[pid] = counts.get(pid, 0) + 1
    seen: dict[str, int] = {}
    for pid in pids:
        seen[pid] = seen.get(pid, 0) + 1
        base = all_p[pid]
        seat_id = pid if counts[pid] == 1 else f"{pid}_{seen[pid]}"
        display = base.name if counts[pid] == 1 else f"{base.name} #{seen[pid]}"
        result.append(
            ParticipantSpec(
                seat_id=seat_id,
                provider_id=pid,
                name=display,
                model=models.get(seat_id) or models.get(pid) or base.default_model,
                effort=efforts.get(seat_id) or efforts.get(pid) or base.default_effort,
                persona=personas.get(seat_id) or personas.get(pid) or base.default_persona,
            )
        )
    return result


async def ask_participants_parallel(
    participants: list[ParticipantSpec],
    prompts_by_seat: dict[str, str],
    stage_id: str = "round_1",
    stage_title: str = "Round 1",
    on_event: EventCallback = None,
) -> dict[str, ModelResponse]:
    all_p = get_all_providers()
    seat_map = {p.seat_id: p for p in participants}

    async def _run_single(seat_id: str, prompt_text: str) -> tuple[str, ModelResponse]:
        pspec = seat_map[seat_id]
        base = all_p[pspec.provider_id]
        chosen_model = pspec.model or base.default_model
        chosen_effort = pspec.effort or base.default_effort
        display_name = pspec.name or base.name

        if on_event:
            await on_event(
                {
                    "type": "provider_start",
                    "stage_id": stage_id,
                    "stage_title": stage_title,
                    "provider_id": seat_id,
                    "base_provider_id": pspec.provider_id,
                    "provider_name": display_name,
                    "role_title": pspec.role_title,
                    "model": chosen_model,
                    "effort": chosen_effort,
                }
            )
        resp = await ask_provider(
            provider_id=pspec.provider_id,
            seat_id=seat_id,
            display_name=display_name,
            role_title=pspec.role_title,
            prompt=prompt_text,
            system_role=pspec.persona,
            model_override=chosen_model,
            effort_override=chosen_effort,
        )
        if on_event:
            await on_event(
                {
                    "type": "provider_done",
                    "stage_id": stage_id,
                    "stage_title": stage_title,
                    "provider_id": seat_id,
                    "base_provider_id": pspec.provider_id,
                    "provider_name": resp.provider_name,
                    "role_title": pspec.role_title,
                    "model": resp.model,
                    "effort": resp.effort,
                    "content": resp.content,
                    "duration_sec": resp.duration_sec,
                    "ok": resp.ok,
                    "error": resp.error,
                    "metadata": resp.metadata,
                }
            )
        return seat_id, resp

    tasks = [_run_single(sid, ptext) for sid, ptext in prompts_by_seat.items()]
    results = await asyncio.gather(*tasks)
    return dict(results)


async def ask_providers_parallel(
    provider_prompts: dict[str, str],
    personas: Optional[dict[str, str]] = None,
    models: Optional[dict[str, str]] = None,
    efforts: Optional[dict[str, str]] = None,
    stage_id: str = "round_1",
    stage_title: str = "Round 1",
    on_event: EventCallback = None,
) -> dict[str, ModelResponse]:
    specs = normalize_participants(
        active_providers=list(provider_prompts.keys()),
        personas=personas,
        models=models,
        efforts=efforts,
    )
    return await ask_participants_parallel(
        participants=specs,
        prompts_by_seat=provider_prompts,
        stage_id=stage_id,
        stage_title=stage_title,
        on_event=on_event,
    )
