"""Live model lists, refreshed at most once a day.

Sources (only where the provider offers a way to list models):
  - gemini (agy CLI):      `agy models`
  - ollama:                local models from http://127.0.0.1:11434/api/tags
  - API providers:         GET {base_url}/models with the configured key

Claude uses CLI aliases (sonnet/opus/haiku) that always point to the latest model,
so it needs no fetching. zcode and codex have no list command and keep their static
lists (any model id can still be typed in the UI).

Results are cached in ~/.yac/models_cache.json. Reads never block on the
network: callers get the cached list (or None -> static fallback) immediately.
"""

import json
import os
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from council import __version__
from council.history import APP_DATA_DIR

CACHE_FILE = APP_DATA_DIR / "models_cache.json"
REFRESH_INTERVAL_SEC = 24 * 3600
RETRY_AFTER_FAILURE_SEC = 3600
MAX_MODELS = 300

# Model ids that can't be used for chat (OpenAI's /models lists everything).
_NON_CHAT_MARKERS = (
    "embedding", "tts", "whisper", "dall-e", "moderation", "transcribe",
    "image", "audio", "realtime", "davinci", "babbage", "computer-use",
)

_lock = threading.Lock()
_cache: Optional[dict] = None
_background_started = False


def _load() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if not isinstance(_cache, dict):
                _cache = {}
        except Exception:
            _cache = {}
    return _cache


def _save(cache: dict) -> None:
    tmp = CACHE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, CACHE_FILE)


def get_cached_models(provider_id: str) -> Optional[list[dict[str, str]]]:
    """Last successfully fetched list (even if older than a day), or None."""
    with _lock:
        entry = _load().get(provider_id) or {}
    models = entry.get("models")
    return models if isinstance(models, list) and models else None


def _fetch_agy(binary: str) -> list[dict[str, str]]:
    res = subprocess.run([binary, "models"], capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"agy models exited with {res.returncode}")
    models = []
    for line in res.stdout.splitlines():
        if "\t" not in line:
            continue  # skips "Fetching available models..." and spinner lines
        mid, label = (part.strip() for part in line.split("\t", 1))
        if mid:
            models.append({"id": mid, "label": label or mid})
    return models


def _fetch_ollama() -> list[dict[str, str]]:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    return [
        {"id": m["name"], "label": m["name"]}
        for m in body.get("models", [])
        if isinstance(m, dict) and m.get("name")
    ]


def _fetch_http_models(base_url: str, api_key: str, api_format: str) -> list[dict[str, str]]:
    url = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/messages"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    headers = {"User-Agent": f"YAC/{__version__}"}
    if api_format == "anthropic":
        headers.update({"x-api-key": api_key, "anthropic-version": "2023-06-01"})
    else:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{url}/models", headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))

    items = body.get("data") if isinstance(body, dict) else body
    if not isinstance(items, list):
        raise RuntimeError("Unexpected /models response")
    items = [m for m in items if isinstance(m, dict) and m.get("id")]
    if any("created" in m for m in items):  # newest first when the API tells us
        items.sort(key=lambda m: m.get("created") or 0, reverse=True)

    models = []
    for m in items:
        mid = str(m["id"])
        if any(marker in mid.lower() for marker in _NON_CHAT_MARKERS):
            continue
        label = m.get("display_name") or m.get("name") or mid
        models.append({"id": mid, "label": str(label)})
    return models[:MAX_MODELS]


def fetch_models(provider_id: str) -> Optional[list[dict[str, str]]]:
    """Fetch the live list for one provider. None = this provider can't be listed."""
    from council.providers import get_all_providers, get_api_key_for_provider, resolve_binary

    spec = get_all_providers().get(provider_id)
    if not spec:
        return None
    if spec.kind == "api":
        key = get_api_key_for_provider(provider_id)
        if not key or not spec.base_url:
            return None
        return _fetch_http_models(spec.base_url, key, spec.api_format)
    if provider_id not in ("gemini", "ollama"):
        return None  # no way to list models for this CLI
    binary = resolve_binary(spec.binary, provider_id=provider_id)
    if not binary:
        return None  # not installed
    return _fetch_agy(binary) if provider_id == "gemini" else _fetch_ollama()


def _refresh_one(provider_id: str, force: bool) -> None:
    now = time.time()
    with _lock:
        entry = dict(_load().get(provider_id) or {})
    if not force:
        if now - entry.get("fetched_at", 0) < REFRESH_INTERVAL_SEC:
            return
        if now - entry.get("last_attempt", 0) < RETRY_AFTER_FAILURE_SEC:
            return

    entry["last_attempt"] = now
    try:
        models = fetch_models(provider_id)
    except Exception as exc:
        models = None
        entry["last_error"] = str(exc)[:200]
    if models:
        entry.update({"models": models, "fetched_at": now, "last_error": ""})
    elif models is None and "last_error" not in entry:
        return  # not listable (no key / not installed): don't record anything

    with _lock:
        cache = _load()
        cache[provider_id] = entry
        _save(cache)


def refresh_models(force: bool = False) -> None:
    """Refresh every listable provider whose list is older than a day (or all, if force)."""
    from council.providers import get_all_providers

    pids = list(get_all_providers().keys())
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(pids)))) as pool:
        list(pool.map(lambda pid: _refresh_one(pid, force), pids))


def start_background_refresh() -> None:
    """Refresh stale lists now and then hourly-check staleness, without blocking the caller."""
    global _background_started
    if _background_started:
        return
    _background_started = True

    def loop() -> None:
        while True:
            try:
                refresh_models()
            except Exception:
                pass
            time.sleep(3600)

    threading.Thread(target=loop, name="model-catalog-refresh", daemon=True).start()
