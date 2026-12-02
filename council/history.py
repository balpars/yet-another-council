import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# COUNCIL_DATA_DIR lets tests (or users) keep data somewhere other than ~/.yac.
APP_DATA_DIR = Path(os.environ.get("COUNCIL_DATA_DIR") or (Path.home() / ".yac")).expanduser()
OLD_DATA_DIR = Path.home() / ".llm-council"  # name before the YAC rename


def _migrate_old_data_dir() -> None:
    # One-time copy (not move) from ~/.llm-council, so the old folder stays as a backup.
    if "COUNCIL_DATA_DIR" in os.environ or APP_DATA_DIR.exists() or not OLD_DATA_DIR.is_dir():
        return
    try:
        shutil.copytree(OLD_DATA_DIR, APP_DATA_DIR)
    except OSError:
        pass  # start fresh rather than block startup


_migrate_old_data_dir()
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = APP_DATA_DIR / "council_history.db"


def _restrict_permissions() -> None:
    # The DB stores API keys in plain text: keep it readable by the owner only.
    try:
        os.chmod(APP_DATA_DIR, 0o700)
        DB_PATH.touch(exist_ok=True)
        os.chmod(DB_PATH, 0o600)
    except OSError:
        pass  # e.g. filesystems without POSIX permissions; never block startup


_restrict_permissions()
LEGACY_DIR = Path(__file__).resolve().parent.parent / ".council_history"

BUILTIN_TEMPLATES: list[dict] = [
    {
        "id": "default",
        "name": "Default Council",
        "description": "2-round cross-examination debate across all installed providers with judge synthesis.",
        "algorithm": "debate",
        "rounds": 2,
        "judge_provider": "claude",
        "participants": [],
        "builtin": True,
    },
    {
        "id": "architecture-board",
        "name": "Architecture Review Board",
        "description": "Technical design council with System Architect, Pragmatic Engineer, and Security roles.",
        "algorithm": "debate",
        "rounds": 2,
        "judge_provider": "claude",
        "participants": [
            {
                "seat_id": "claude",
                "provider_id": "claude",
                "role_id": "architect",
                "role_title": "🏗️ System Architect",
                "persona": "Principal System Architect: Focus on scalability, modularity, long-term maintainability, distributed system boundaries, and clean architecture.",
            },
            {
                "seat_id": "gemini",
                "provider_id": "gemini",
                "role_id": "pragmatist",
                "role_title": "⚡ Pragmatic Engineer",
                "persona": "Pragmatic Senior Engineer: Avoid over-engineering. Advocate for the simplest, lowest-complexity, production-ready solution that ships fast.",
            },
            {
                "seat_id": "glm",
                "provider_id": "glm",
                "role_id": "security",
                "role_title": "🛡️ Security & Risk",
                "persona": "Security & Reliability Auditor (SecOps/SRE): Focus on data integrity, authorization flaws, fault tolerance, and operational risks.",
            },
        ],
        "builtin": True,
    },
    {
        "id": "red-team-audit",
        "name": "Devil's Advocate & Stress Test",
        "description": "Adversarial Red-Team and First-Principles stress test to uncover blind spots.",
        "algorithm": "red_team",
        "rounds": 2,
        "judge_provider": "claude",
        "participants": [
            {
                "seat_id": "claude",
                "provider_id": "claude",
                "role_id": "first_principles",
                "role_title": "🔬 First-Principles",
                "persona": "First-Principles Analyst: Question every assumption from scratch and deconstruct the problem down to its fundamental mathematical and logical truths.",
            },
            {
                "seat_id": "gemini",
                "provider_id": "gemini",
                "role_id": "devil",
                "role_title": "😈 Devil's Advocate",
                "persona": "Devil's Advocate: Challenge popular assumptions, expose how proposed ideas will fail in production, and uncover hidden bottlenecks and worst-case scenarios.",
            },
            {
                "seat_id": "glm",
                "provider_id": "glm",
                "role_id": "product",
                "role_title": "💰 Product & Cost",
                "persona": "Product & Cost Strategist (PM/FinOps): Focus on user value, unit economics (ROI), time-to-market, and operational costs.",
            },
        ],
        "builtin": True,
    },
]


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            judge_provider TEXT NOT NULL,
            active_providers TEXT NOT NULL,
            total_duration_sec REAL NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS api_providers (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            vendor TEXT NOT NULL,
            base_url TEXT NOT NULL,
            api_key TEXT NOT NULL,
            api_format TEXT NOT NULL DEFAULT 'openai',
            default_model TEXT NOT NULL,
            available_models_json TEXT NOT NULL,
            badge_color TEXT NOT NULL DEFAULT '#06b6d4',
            enabled INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS templates (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            algorithm TEXT NOT NULL DEFAULT 'debate',
            rounds INTEGER NOT NULL DEFAULT 2,
            judge_provider TEXT NOT NULL DEFAULT 'claude',
            participants_json TEXT NOT NULL DEFAULT '[]',
            active_providers_json TEXT NOT NULL DEFAULT '[]',
            models_json TEXT NOT NULL DEFAULT '{}',
            efforts_json TEXT NOT NULL DEFAULT '{}',
            personas_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cli_paths (
            provider_id TEXT PRIMARY KEY,
            binary_path TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    return conn


def migrate_legacy_json_files() -> None:
    if not LEGACY_DIR.is_dir():
        return
    with _get_conn() as conn:
        for f in LEGACY_DIR.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                sid = data.get("id", f.stem)
                created_at = data.get("created_at") or datetime.now(timezone.utc).isoformat()
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions
                    (id, created_at, question, algorithm, judge_provider, active_providers, total_duration_sec, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        created_at,
                        data.get("question", ""),
                        data.get("algorithm", "debate"),
                        data.get("judge_provider", ""),
                        json.dumps(data.get("active_providers", [])),
                        float(data.get("total_duration_sec", 0.0)),
                        json.dumps(data, ensure_ascii=False),
                    ),
                )
            except Exception:
                continue


def save_session(result_dict: dict) -> dict:
    session_id = result_dict.get("id") or f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    created_at = result_dict.get("created_at") or datetime.now(timezone.utc).isoformat()
    payload = {
        "id": session_id,
        "created_at": created_at,
        **result_dict,
    }
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions
            (id, created_at, question, algorithm, judge_provider, active_providers, total_duration_sec, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                created_at,
                payload.get("question", ""),
                payload.get("algorithm", "debate"),
                payload.get("judge_provider", ""),
                json.dumps(payload.get("active_providers", [])),
                float(payload.get("total_duration_sec", 0.0)),
                json.dumps(payload, ensure_ascii=False),
            ),
        )
    return payload


SEARCH_SCAN_LIMIT = 5000  # newest sessions scanned by a search


def _session_texts(payload: dict) -> list[tuple[str, str]]:
    """(where, text) pairs a search looks in: the question, every answer and the verdict."""
    texts = [("Question", payload.get("question") or "")]
    for stage in payload.get("stages") or []:
        for resp in (stage.get("responses") or {}).values():
            if resp.get("content"):
                texts.append((resp.get("provider_name") or "Answer", resp["content"]))
    if payload.get("final_decision"):
        texts.append(("Verdict", payload["final_decision"]))
    return texts


def _snippet(text: str, start: int, length: int, width: int = 70) -> str:
    a = max(0, start - width)
    b = min(len(text), start + length + width)
    # Plain text for a one-line preview: drop Markdown emphasis/heading/quote marks.
    snip = " ".join(re.sub(r"[*_`#>|]+", "", text[a:b]).split())
    return ("…" if a > 0 else "") + snip + ("…" if b < len(text) else "")


def list_sessions(limit: int = 100, query: Optional[str] = None) -> list[dict]:
    """Newest sessions first. With `query`, only sessions whose question, answers or
    verdict contain it (case-insensitive), each with a `match` showing where."""
    migrate_legacy_json_files()
    query = (query or "").strip()
    with _get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT id, created_at, question, algorithm, judge_provider, active_providers, total_duration_sec
                   {", payload_json" if query else ""}
            FROM sessions
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (SEARCH_SCAN_LIMIT if query else limit,),
        ).fetchall()

    results = []
    needle = query.casefold()
    for r in rows:
        item = {
            "id": r["id"],
            "created_at": r["created_at"],
            "question": r["question"],
            "algorithm": r["algorithm"],
            "judge_provider": r["judge_provider"],
            "active_providers": json.loads(r["active_providers"]),
            "total_duration_sec": r["total_duration_sec"],
        }
        if query:
            try:
                payload = json.loads(r["payload_json"])
            except Exception:
                payload = {"question": r["question"]}
            match = None
            for where, text in _session_texts(payload):
                pos = text.casefold().find(needle)
                if pos >= 0:
                    match = {"where": where, "snippet": _snippet(text, pos, len(query))}
                    break
            if not match:
                continue
            item["match"] = match
        results.append(item)
        if len(results) >= limit:
            break
    return results


def get_session(session_id: str) -> Optional[dict]:
    migrate_legacy_json_files()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT payload_json FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if not row:
        return None
    return json.loads(row["payload_json"])


def delete_session(session_id: str) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    legacy_file = LEGACY_DIR / f"{Path(session_id).name}.json"
    if legacy_file.is_file():
        legacy_file.unlink()


# --- External API Providers Storage ---

def list_saved_api_providers() -> dict[str, dict]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM api_providers").fetchall()
    result: dict[str, dict] = {}
    for r in rows:
        result[r["id"]] = {
            "id": r["id"],
            "name": r["name"],
            "vendor": r["vendor"],
            "base_url": r["base_url"],
            "api_key": r["api_key"],
            "api_format": r["api_format"],
            "default_model": r["default_model"],
            "available_models": json.loads(r["available_models_json"]),
            "badge_color": r["badge_color"],
            "enabled": bool(r["enabled"]),
            "updated_at": r["updated_at"],
        }
    return result


def upsert_api_provider(
    provider_id: str,
    name: str,
    vendor: str,
    base_url: str,
    api_key: str,
    default_model: str,
    available_models: list[dict],
    api_format: str = "openai",
    badge_color: str = "#06b6d4",
    enabled: bool = True,
) -> dict:
    updated_at = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO api_providers
            (id, name, vendor, base_url, api_key, api_format, default_model, available_models_json, badge_color, enabled, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                provider_id,
                name,
                vendor,
                base_url.rstrip("/"),
                api_key.strip(),
                api_format,
                default_model.strip(),
                json.dumps(available_models, ensure_ascii=False),
                badge_color,
                1 if enabled else 0,
                updated_at,
            ),
        )
    return list_saved_api_providers()[provider_id]


def delete_api_provider(provider_id: str) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM api_providers WHERE id = ?", (provider_id,))


# --- Council Templates Storage ---

def list_templates() -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM templates ORDER BY updated_at DESC"
        ).fetchall()

    custom_by_id: dict[str, dict] = {}
    for r in rows:
        custom_by_id[r["id"]] = {
            "id": r["id"],
            "name": r["name"],
            "description": r["description"],
            "algorithm": r["algorithm"],
            "rounds": int(r["rounds"]),
            "judge_provider": r["judge_provider"],
            "participants": json.loads(r["participants_json"]),
            "active_providers": json.loads(r["active_providers_json"]),
            "models": json.loads(r["models_json"]),
            "efforts": json.loads(r["efforts_json"]),
            "personas": json.loads(r["personas_json"]),
            "builtin": False,
            "updated_at": r["updated_at"],
        }

    output: list[dict] = []
    for b in BUILTIN_TEMPLATES:
        if b["id"] in custom_by_id:
            merged = {**b, **custom_by_id.pop(b["id"]), "builtin": True}
            output.append(merged)
        else:
            output.append(dict(b))

    for c in custom_by_id.values():
        output.append(c)

    return output


def get_template(template_id: str) -> Optional[dict]:
    for t in list_templates():
        if t["id"] == template_id:
            return t
    return None


def save_template(
    template_id: str,
    name: str,
    description: str = "",
    algorithm: str = "debate",
    rounds: int = 2,
    judge_provider: str = "claude",
    participants: Optional[list[dict]] = None,
    active_providers: Optional[list[str]] = None,
    models: Optional[dict[str, str]] = None,
    efforts: Optional[dict[str, str]] = None,
    personas: Optional[dict[str, str]] = None,
) -> dict:
    slug = (
        template_id.strip()
        .lower()
        .replace(" ", "-")
    )
    slug = "".join(ch for ch in slug if ch.isalnum() or ch in {"-", "_"}) or f"tpl-{uuid.uuid4().hex[:6]}"
    updated_at = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO templates
            (id, name, description, algorithm, rounds, judge_provider, participants_json, active_providers_json, models_json, efforts_json, personas_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                slug,
                name.strip() or slug,
                description.strip(),
                algorithm,
                int(rounds),
                judge_provider,
                json.dumps(participants or [], ensure_ascii=False),
                json.dumps(active_providers or [], ensure_ascii=False),
                json.dumps(models or {}, ensure_ascii=False),
                json.dumps(efforts or {}, ensure_ascii=False),
                json.dumps(personas or {}, ensure_ascii=False),
                updated_at,
            ),
        )
    return get_template(slug) or {}


def delete_template(template_id: str) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM templates WHERE id = ?", (template_id,))


def list_custom_cli_paths() -> dict[str, str]:
    with _get_conn() as conn:
        rows = conn.execute("SELECT provider_id, binary_path FROM cli_paths").fetchall()
    return {r["provider_id"]: r["binary_path"] for r in rows if r["binary_path"].strip()}


def set_custom_cli_path(provider_id: str, binary_path: str) -> dict[str, str]:
    cleaned = binary_path.strip()
    updated_at = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        if cleaned:
            conn.execute(
                """
                INSERT OR REPLACE INTO cli_paths (provider_id, binary_path, updated_at)
                VALUES (?, ?, ?)
                """,
                (provider_id, cleaned, updated_at),
            )
        else:
            conn.execute("DELETE FROM cli_paths WHERE provider_id = ?", (provider_id,))
    return list_custom_cli_paths()
