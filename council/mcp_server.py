import asyncio
import json
import sys
from typing import Any

from council import __version__
from council.algorithms import run_council
from council.history import get_template, list_templates, save_session
from council.providers import get_all_providers, get_installed_providers, is_provider_installed


MCP_TOOLS = [
    {
        "name": "ask_council",
        "description": (
            "Convene a YAC multi-LLM council (Claude, Gemini Pro, GLM-5.3, Codex, Ollama, DeepSeek, etc.) "
            "in parallel to debate a complex architectural question, review code, or stress-test a design. "
            "Returns the synthesized Supreme Verdict and deliberation summary."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question, architectural trade-off, or code diff to deliberate on.",
                },
                "template": {
                    "type": "string",
                    "description": "Optional template ID: 'default', 'architecture-board', 'red-team-audit', or a custom template ID.",
                    "default": "default",
                },
                "algorithm": {
                    "type": "string",
                    "enum": ["debate", "karpathy", "moa", "blind_vote", "red_team"],
                    "description": "Deliberation topology (overrides template if provided).",
                },
                "rounds": {
                    "type": "integer",
                    "description": "Number of debate rounds (1-3, default 2).",
                    "default": 2,
                },
            },
            "required": ["question"],
        },
    },
    {
        "name": "list_council_templates",
        "description": "List all available YAC council templates (default, architecture-board, red-team-audit, and custom templates).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "list_council_providers",
        "description": "List all CLI and API LLM providers available to the YAC council and their installation/configuration status.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


async def _handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "list_council_templates":
        templates = list_templates()
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(templates, ensure_ascii=False, indent=2),
                }
            ]
        }

    if name == "list_council_providers":
        all_p = get_all_providers()
        info = {
            pid: {
                "name": spec.name,
                "kind": spec.kind,
                "default_model": spec.default_model,
                "installed": is_provider_installed(pid),
            }
            for pid, spec in all_p.items()
        }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(info, ensure_ascii=False, indent=2),
                }
            ]
        }

    if name == "ask_council":
        question = (arguments.get("question") or "").strip()
        if not question:
            return {
                "isError": True,
                "content": [{"type": "text", "text": "Error: 'question' is required."}],
            }

        tpl_id = arguments.get("template") or "default"
        tpl = get_template(tpl_id) or get_template("default")
        installed = get_installed_providers() or ["claude", "gemini", "glm"]

        algorithm = arguments.get("algorithm") or (tpl.get("algorithm") if tpl else "debate") or "debate"
        rounds = int(arguments.get("rounds") or (tpl.get("rounds") if tpl else 2) or 2)
        judge_provider = (tpl.get("judge_provider") if tpl else None) or installed[0]
        participants = tpl.get("participants") if tpl and tpl.get("participants") else None

        result = await run_council(
            question=question,
            algorithm=algorithm,
            active_providers=installed,
            participants=participants,
            judge_provider=judge_provider,
            rounds=max(1, min(rounds, 4)),
        )
        saved = save_session({**result.to_dict(), "template": tpl_id})

        summary_text = (
            f"# 🏛️ YAC Council Verdict (Session `{saved['id']}`)\n"
            f"- **Algorithm:** `{result.algorithm}` | **Judge:** `{result.judge_provider}` | **Duration:** `{result.total_duration_sec}s`\n"
            f"- **Members:** {', '.join(result.active_providers)}\n\n"
            f"{result.final_decision}"
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": summary_text,
                }
            ]
        }

    return {
        "isError": True,
        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
    }


def _send_response(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


async def _run_tool_call(req_id: Any, t_name: str, t_args: dict[str, Any]) -> None:
    try:
        res = await _handle_tool_call(t_name, t_args)
        _send_response({"jsonrpc": "2.0", "id": req_id, "result": res})
    except Exception as exc:
        _send_response(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            }
        )


async def run_mcp_stdio() -> None:
    pending_calls: set[asyncio.Task] = set()
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    while True:
        line_bytes = await reader.readline()
        if not line_bytes:
            # stdin closed: let in-flight calls finish and reply before exiting.
            if pending_calls:
                await asyncio.gather(*pending_calls, return_exceptions=True)
            break
        line = line_bytes.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue

        method = req.get("method")
        req_id = req.get("id")

        if method == "initialize":
            _send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "yac",
                            "version": __version__,
                        },
                    },
                }
            )
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            _send_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": MCP_TOOLS},
                }
            )
        elif method == "tools/call":
            params = req.get("params") or {}
            # Run each call as its own task so a multi-minute council run
            # doesn't block pings or other requests on this connection.
            task = asyncio.create_task(
                _run_tool_call(req_id, params.get("name", ""), params.get("arguments") or {})
            )
            pending_calls.add(task)
            task.add_done_callback(pending_calls.discard)
        elif req_id is not None:
            _send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


def main() -> None:
    from council.model_catalog import start_background_refresh

    start_background_refresh()  # live model lists, refreshed daily
    asyncio.run(run_mcp_stdio())


if __name__ == "__main__":
    main()
