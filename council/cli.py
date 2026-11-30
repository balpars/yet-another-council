import argparse
import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from council.algorithms import run_council
from council.history import get_template, list_sessions, list_templates, save_session
from council.providers import (
    check_provider_auth,
    get_all_providers,
    get_api_key_for_provider,
    get_installed_providers,
    resolve_binary,
)

console = Console()

COLOR_MAP = {
    "claude": "dark_orange",
    "gemini": "dodger_blue1",
    "glm": "spring_green3",
    "codex": "medium_purple1",
    "ollama": "gold1",
    "deepseek": "cyan1",
    "openrouter": "hot_pink",
    "openai_api": "turquoise2",
    "groq": "orange1",
}


async def _run_cli(args: argparse.Namespace) -> None:
    all_p = get_all_providers()
    installed = get_installed_providers() or ["claude", "gemini", "glm"]

    algorithm = args.mode or "debate"
    rounds = args.rounds if args.rounds is not None else 2
    judge = args.judge or installed[0]
    providers = args.providers or installed
    participants = None
    tpl_models: dict[str, str] = {}
    tpl_efforts: dict[str, str] = {}
    tpl_personas: dict[str, str] = {}

    if args.template:
        tpl = get_template(args.template)
        if not tpl:
            console.print(f"[bold red]Error: Template '{args.template}' not found. (Use --templates to list)[/bold red]")
            sys.exit(1)
        if not args.mode:
            algorithm = tpl.get("algorithm") or algorithm
        if args.rounds is None:
            rounds = int(tpl.get("rounds") or rounds)
        if not args.judge:
            judge = tpl.get("judge_provider") or judge
        if not args.providers:
            if tpl.get("participants"):
                participants = tpl["participants"]
            elif tpl.get("active_providers"):
                providers = tpl["active_providers"]
        tpl_models = tpl.get("models") or {}
        tpl_efforts = tpl.get("efforts") or {}
        tpl_personas = tpl.get("personas") or {}

    member_summary = (
        ", ".join(p.get("name") or p.get("provider_id") or p.get("provider", "") for p in participants)
        if participants
        else ", ".join(providers)
    )
    tpl_badge = f"  |  [dim]Template:[/dim] [bold green]{args.template}[/bold green]" if args.template else ""

    console.print(
        Panel.fit(
            f"[bold white]Prompt:[/bold white] {args.question}\n"
            f"[dim]Algorithm:[/dim] [bold cyan]{algorithm}[/bold cyan]  |  "
            f"[dim]Members:[/dim] {member_summary}  |  "
            f"[dim]Judge:[/dim] [bold yellow]{judge}[/bold yellow]{tpl_badge}",
            title="[bold magenta]⚡ YAC · YET ANOTHER COUNCIL[/bold magenta]",
            border_style="magenta",
        )
    )

    async def on_event(evt: dict) -> None:
        etype = evt.get("type")
        if etype == "stage_start":
            console.print()
            console.print(Rule(f"[bold cyan]{evt['stage_title']}[/bold cyan]", style="cyan"))
        elif etype == "provider_start":
            pid = evt.get("base_provider_id") or evt["provider_id"]
            color = COLOR_MAP.get(pid, "white")
            eff = evt.get("effort")
            eff_str = f" • {eff}" if eff else ""
            console.print(
                f"  ⏳ [{color}]{evt['provider_name']}[/{color}] [dim]({evt['model']}{eff_str}) thinking...[/dim]"
            )
        elif etype == "provider_done":
            pid = evt.get("base_provider_id") or evt["provider_id"]
            color = COLOR_MAP.get(pid, "white")
            eff = evt.get("effort")
            eff_str = f" • {eff}" if eff else ""
            if evt.get("ok"):
                console.print(
                    Panel(
                        Markdown(evt["content"]),
                        title=f"[bold {color}]{evt['provider_name']}[/bold {color}] [dim]({evt['model']}{eff_str} • {evt['duration_sec']}s)[/dim]",
                        border_style=color,
                    )
                )
            else:
                console.print(
                    Panel(
                        f"[red]Error: {evt.get('error')}[/red]",
                        title=f"[bold red]{evt['provider_name']}[/bold red]",
                        border_style="red",
                    )
                )
        elif etype == "scoreboard":
            sb = evt["scoreboard"]
            table = Table(title="🏆 Blind Peer-Review Leaderboard", border_style="yellow")
            table.add_column("Rank", justify="center", style="bold")
            table.add_column("Member", style="bold")
            table.add_column("Anonymous ID", justify="center")
            table.add_column("Avg Score", justify="right", style="green")
            table.add_column("1st Votes", justify="right", style="cyan")
            for idx, row in enumerate(sb.get("ranking", []), start=1):
                table.add_row(
                    str(idx),
                    row["provider_name"],
                    row["anonymous_label"],
                    f"{row['avg_score']} / 10",
                    str(row["first_place_votes"]),
                )
            console.print()
            console.print(table)

    models_override = dict(tpl_models)
    if args.ollama_model:
        models_override["ollama"] = args.ollama_model
    if args.gemini_model:
        models_override["gemini"] = args.gemini_model
    if args.claude_model:
        models_override["claude"] = args.claude_model
    if args.glm_model:
        models_override["glm"] = args.glm_model
    if args.codex_model:
        models_override["codex"] = args.codex_model
    if args.deepseek_model:
        models_override["deepseek"] = args.deepseek_model

    efforts_override = dict(tpl_efforts)
    if args.effort:
        for pid in all_p:
            efforts_override[pid] = args.effort

    result = await run_council(
        question=args.question,
        algorithm=algorithm,
        active_providers=providers,
        participants=participants,
        judge_provider=judge,
        rounds=rounds,
        personas=tpl_personas or None,
        models=models_override or None,
        efforts=efforts_override or None,
        on_event=on_event,
    )

    saved = save_session({**result.to_dict(), "template": args.template or "default"})
    telem = saved.get("telemetry") or {}
    est_tokens = telem.get("estimated_tokens", 0)
    total_calls = telem.get("total_calls", 0)

    console.print()
    console.print(
        Panel(
            Markdown(result.final_decision),
            title=(
                f"[bold gold1]🏛️ SUPREME COUNCIL VERDICT "
                f"(Time: {result.total_duration_sec}s • {total_calls} calls • ~{est_tokens} tokens • "
                f"ID: {saved['id']})[/bold gold1]"
            ),
            border_style="gold1",
        )
    )

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(result.final_decision, encoding="utf-8")
        console.print(f"[green]✓ Final verdict saved to: {out_path}[/green]")


def _print_doctor() -> None:
    all_p = get_all_providers()
    table = Table(title="🩺 YAC CLI & API Provider Status", border_style="cyan")
    table.add_column("ID", style="bold")
    table.add_column("Kind")
    table.add_column("Provider")
    table.add_column("Command / Endpoint", style="cyan")
    table.add_column("Default Model")
    table.add_column("Status & Login Command")

    for pid, spec in all_p.items():
        auth_info = check_provider_auth(pid)
        if spec.kind == "api":
            has_key = auth_info["ready"]
            status = (
                "[green]✓ API Key Ready[/green]"
                if has_key
                else f"[dim yellow]○ No Key ({spec.login_command})[/dim yellow]"
            )
            endpoint = spec.base_url
            kind_badge = "[magenta]API[/magenta]"
        else:
            path = resolve_binary(spec.binary)
            if auth_info["ready"]:
                status = f"[green]✓ Ready & Logged In ({path})[/green]"
            elif auth_info["binary_installed"]:
                status = f"[bold yellow]⚠️ Login Required → Run: {spec.login_command}[/bold yellow]"
            else:
                status = f"[dim red]✗ Not Installed → Run: {spec.install_command} && {spec.login_command}[/dim red]"
            endpoint = spec.binary
            kind_badge = "[cyan]CLI[/cyan]"

        table.add_row(
            pid,
            kind_badge,
            f"{spec.name} ({spec.vendor})",
            endpoint,
            spec.default_model,
            status,
        )
    console.print(table)


def _print_templates() -> None:
    templates = list_templates()
    table = Table(title="📋 Council Templates", border_style="green")
    table.add_column("Template ID (-t)", style="bold cyan")
    table.add_column("Name", style="bold")
    table.add_column("Algorithm")
    table.add_column("Rounds", justify="center")
    table.add_column("Judge")
    table.add_column("Description")
    for t in templates:
        table.add_row(
            t["id"],
            t["name"],
            t["algorithm"],
            str(t.get("rounds", 2)),
            t.get("judge_provider", "claude"),
            t.get("description", ""),
        )
    console.print(table)


def _print_history() -> None:
    items = list_sessions(limit=25)
    table = Table(title="🗂️ Saved Council Sessions (~/.yac/council_history.db)", border_style="magenta")
    table.add_column("ID", style="cyan")
    table.add_column("Algorithm", style="bold")
    table.add_column("Members")
    table.add_column("Duration", justify="right")
    table.add_column("Question")
    for item in items:
        table.add_row(
            item["id"],
            item["algorithm"],
            ", ".join(item.get("active_providers", [])),
            f"{item['total_duration_sec']}s",
            (item["question"][:60] + "...") if len(item["question"]) > 60 else item["question"],
        )
    console.print(table)


def main() -> None:
    all_p = get_all_providers()
    parser = argparse.ArgumentParser(
        description="YAC (Yet Another Council) — multi-LLM debates on the AI CLIs you already have (no API keys needed)"
    )
    from council import __version__

    parser.add_argument("--version", action="version", version=f"YAC (Yet Another Council) {__version__}")
    parser.add_argument("question", nargs="?", help="Question or problem to ask the council")
    parser.add_argument(
        "-t",
        "--template",
        help="Council template ID (e.g. default, architecture-board, red-team-audit, or custom ID)",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["debate", "karpathy", "moa", "blind_vote", "red_team"],
        default=None,
        help="Deliberation algorithm: debate, karpathy, moa, blind_vote, red_team",
    )
    parser.add_argument(
        "-r",
        "--rounds",
        type=int,
        default=None,
        help="Number of debate rounds (default: 2)",
    )
    parser.add_argument(
        "-j",
        "--judge",
        choices=list(all_p.keys()),
        default=None,
        help="Judge provider to synthesize the final verdict",
    )
    parser.add_argument(
        "-p",
        "--providers",
        nargs="+",
        choices=list(all_p.keys()),
        default=None,
        help="Participating providers (default: all installed/configured providers)",
    )
    parser.add_argument(
        "-e",
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max", "enabled", "disabled", "default"],
        help="Reasoning effort level across providers",
    )
    parser.add_argument("--claude-model", help="Model override for Claude CLI")
    parser.add_argument("--gemini-model", help="Model override for Gemini CLI (agy)")
    parser.add_argument("--glm-model", help="Model override for GLM CLI (zcode)")
    parser.add_argument("--codex-model", help="Model override for OpenAI Codex CLI")
    parser.add_argument("--ollama-model", help="Model override for Ollama")
    parser.add_argument("--deepseek-model", help="Model override for DeepSeek API (deepseek-chat, deepseek-reasoner)")
    parser.add_argument("-o", "--output", help="Save the final verdict to a Markdown file")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Start the stdio MCP Server for Claude Code, Cursor, Antigravity, or Windsurf",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Check status of installed CLI and external API providers",
    )
    parser.add_argument(
        "--templates",
        action="store_true",
        help="List available council templates",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="List saved council sessions from SQLite history",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Start the Web UI and REST API server (default: http://127.0.0.1:8765)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address for --web server (use 0.0.0.0 for LAN/Docker deployment)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for --web server (default: 8765)",
    )

    args = parser.parse_args()

    # Refresh stale model lists in the background (daemon thread; never delays the run).
    from council.model_catalog import start_background_refresh

    start_background_refresh()
    if args.mcp:
        from council.mcp_server import main as mcp_main

        mcp_main()
        return

    if args.doctor:
        _print_doctor()
        return

    if args.templates:
        _print_templates()
        return

    if args.history:
        _print_history()
        return

    if args.web or not args.question:
        # Bare `yac` = start the Web UI and open it in the browser.
        # Explicit `--web` (servers, Docker) never opens a browser.
        from council.server import start

        url = f"http://{args.host}:{args.port}"
        console.print(f"[bold green]🌐 Starting YAC Web UI & REST API: {url}[/bold green]")
        if not args.web:
            import threading
            import webbrowser

            threading.Timer(1.5, lambda: webbrowser.open(url)).start()
        start(host=args.host, port=args.port)
        return

    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
