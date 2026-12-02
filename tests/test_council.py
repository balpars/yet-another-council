import asyncio
import os
import tempfile
import unittest

# Keep tests away from the user's real ~/.yac database (must run before council imports).
os.environ["COUNCIL_DATA_DIR"] = tempfile.mkdtemp(prefix="council_test_")
# Never send real prompts to the user's CLIs from the suite (live tests are mocked where tested).
os.environ["COUNCIL_DISABLE_LIVE_TEST"] = "1"

from council.history import (
    delete_api_provider,
    delete_template,
    get_template,
    list_templates,
    save_template,
    upsert_api_provider,
)
from council.mcp_server import MCP_TOOLS, _handle_tool_call
from council.providers import (
    ask_provider,
    check_provider_auth,
    clear_auth_cache,
    get_all_providers,
    is_provider_installed,
    mark_provider_token_invalid,
    normalize_participants,
)


class TestLLMCouncil(unittest.TestCase):
    def test_builtin_templates_exist(self):
        templates = list_templates()
        ids = {t["id"] for t in templates}
        self.assertIn("default", ids)
        self.assertIn("architecture-board", ids)
        self.assertIn("red-team-audit", ids)

    def test_custom_template_crud(self):
        saved = save_template(
            template_id="unit-test-tpl",
            name="Unit Test Council",
            description="Test description",
            algorithm="karpathy",
            rounds=2,
            judge_provider="claude",
            participants=[
                {"seat_id": "claude_1", "provider_id": "claude", "role_id": "architect"},
                {"seat_id": "gemini_1", "provider_id": "gemini", "role_id": "devil"},
            ],
        )
        self.assertEqual(saved["id"], "unit-test-tpl")
        self.assertEqual(saved["algorithm"], "karpathy")
        fetched = get_template("unit-test-tpl")
        self.assertIsNotNone(fetched)
        delete_template("unit-test-tpl")
        self.assertIsNone(get_template("unit-test-tpl"))

    def test_external_api_provider_crud(self):
        upsert_api_provider(
            provider_id="test_deepseek",
            name="Test DeepSeek",
            vendor="DeepSeek",
            base_url="https://api.deepseek.com/v1",
            api_key="sk-test1234567890",
            default_model="deepseek-chat",
            available_models=[{"id": "deepseek-chat", "label": "DeepSeek Chat"}],
        )
        all_p = get_all_providers()
        self.assertIn("test_deepseek", all_p)
        self.assertTrue(is_provider_installed("test_deepseek"))
        delete_api_provider("test_deepseek")

    def test_multi_seat_normalization(self):
        seats = normalize_participants(
            participants=[
                {"seat_id": "claude_1", "provider_id": "claude", "role_title": "Architect"},
                {"seat_id": "claude_2", "provider_id": "claude", "model": "haiku", "role_title": "Critic"},
            ]
        )
        self.assertEqual(len(seats), 2)
        self.assertIn("#1", seats[0].name)
        self.assertIn("#2", seats[1].name)
        self.assertEqual(seats[1].model, "haiku")

    def test_mcp_tools_list_and_call(self):
        tool_names = {t["name"] for t in MCP_TOOLS}
        self.assertIn("ask_council", tool_names)
        self.assertIn("list_council_templates", tool_names)
        self.assertIn("list_council_providers", tool_names)

        res = asyncio.run(_handle_tool_call("list_council_templates", {}))
        self.assertFalse(res.get("isError", False))
        self.assertIn("default", res["content"][0]["text"])

    def test_provider_auth_and_fast_fail_commands(self):
        for pid in ("claude", "gemini", "glm", "codex", "ollama"):
            info = check_provider_auth(pid)
            self.assertIn("binary_installed", info)
            self.assertIn("logged_in", info)
            self.assertIn("ready", info)
            self.assertTrue(len(info.get("login_command", "")) > 0)
            if not info["ready"]:
                resp = asyncio.run(ask_provider(pid, "test prompt", timeout_sec=2.0))
                self.assertFalse(resp.ok)
                self.assertIn(info["login_command"], resp.error or "")

    def test_runtime_token_invalidation(self):
        mark_provider_token_invalid("claude", "OAuth token expired")
        info = check_provider_auth("claude")
        self.assertFalse(info["logged_in"])
        self.assertFalse(info["ready"])
        clear_auth_cache("claude")


class TestFakeCliExecution(unittest.TestCase):
    """Runs ask_provider against a fake CLI (python -c ...) instead of a real provider."""

    def _run_fake(self, script: str, timeout_sec: float = 10.0):
        import sys
        from unittest import mock

        import council.providers as prov

        ready = {"binary_installed": True, "logged_in": True}
        with mock.patch.object(prov, "check_provider_auth", return_value=ready), mock.patch.object(
            prov, "_build_command", return_value=[sys.executable, "-c", script]
        ):
            return asyncio.run(prov.ask_provider("claude", "q", timeout_sec=timeout_sec))

    def tearDown(self):
        clear_auth_cache("claude")

    def test_answer_mentioning_auth_errors_is_kept(self):
        answer = "When an API returns 401 Unauthorized or an invalid token, retry after refresh. " * 5
        resp = self._run_fake(f"print({answer!r})")
        self.assertTrue(resp.ok, resp.error)
        self.assertIn("401 Unauthorized", resp.content)

    def test_real_auth_failure_is_detected(self):
        resp = self._run_fake("import sys; print('Error: not logged in', file=sys.stderr); sys.exit(1)")
        self.assertFalse(resp.ok)
        self.assertIn("token is invalid or expired", resp.error)

    def test_cancel_kills_cli_subprocess(self):
        import sys
        import time
        from unittest import mock

        import council.providers as prov

        pid_file = os.path.join(tempfile.mkdtemp(), "pid")
        script = f"import os,time; open({pid_file!r},'w').write(str(os.getpid())); time.sleep(60)"
        ready = {"binary_installed": True, "logged_in": True}

        async def scenario():
            task = asyncio.create_task(prov.ask_provider("claude", "q", timeout_sec=60))
            for _ in range(100):
                if os.path.exists(pid_file) and open(pid_file).read():
                    break
                await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with mock.patch.object(prov, "check_provider_auth", return_value=ready), mock.patch.object(
            prov, "_build_command", return_value=[sys.executable, "-c", script]
        ):
            asyncio.run(scenario())

        pid = int(open(pid_file).read())
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()


class TestModelCatalog(unittest.TestCase):
    def setUp(self):
        import council.model_catalog as mc

        self.mc = mc
        mc._cache = {}
        mc.CACHE_FILE.unlink(missing_ok=True)

    def tearDown(self):
        self.mc._cache = {}
        self.mc.CACHE_FILE.unlink(missing_ok=True)

    def test_parse_agy_models(self):
        from unittest import mock

        out = "Fetching available models...\ngemini-9-pro-high\tGemini 9 Pro (High)\nclaude-x\tClaude X\n"
        fake = mock.Mock(returncode=0, stdout=out, stderr="")
        with mock.patch.object(self.mc.subprocess, "run", return_value=fake):
            models = self.mc._fetch_agy("/bin/agy")
        self.assertEqual(
            models,
            [{"id": "gemini-9-pro-high", "label": "Gemini 9 Pro (High)"}, {"id": "claude-x", "label": "Claude X"}],
        )

    def test_http_models_filters_non_chat_and_sorts_newest_first(self):
        import io
        import json
        from unittest import mock

        body = {"data": [
            {"id": "old-chat", "created": 1},
            {"id": "text-embedding-3", "created": 9},
            {"id": "new-chat", "created": 5},
        ]}
        resp = mock.MagicMock()
        resp.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        with mock.patch.object(self.mc.urllib.request, "urlopen", return_value=resp) as uo:
            models = self.mc._fetch_http_models("https://api.example/v1/chat/completions", "k", "openai")
        self.assertEqual([m["id"] for m in models], ["new-chat", "old-chat"])
        self.assertEqual(uo.call_args[0][0].full_url, "https://api.example/v1/models")

    def test_live_models_replace_static_and_fix_retired_default(self):
        from unittest import mock

        live = [{"id": "gemini-9-pro-high", "label": "Gemini 9 Pro"}]
        with mock.patch.object(self.mc, "get_cached_models", side_effect=lambda pid: live if pid == "gemini" else None):
            spec = get_all_providers()["gemini"]
        self.assertEqual(spec.available_models, live)
        self.assertEqual(spec.default_model, "gemini-9-pro-high")

    def test_refresh_runs_at_most_once_a_day(self):
        from unittest import mock

        live = [{"id": "m1", "label": "m1"}]
        with mock.patch.object(self.mc, "fetch_models", return_value=live) as fm:
            self.mc._refresh_one("gemini", force=False)
            self.mc._refresh_one("gemini", force=False)
            self.assertEqual(fm.call_count, 1)
            self.mc._refresh_one("gemini", force=True)
            self.assertEqual(fm.call_count, 2)
        self.assertEqual(self.mc.get_cached_models("gemini"), live)


class TestLiveTest(unittest.TestCase):
    """The pre-flight 'mini test' each CLI gets, with subprocess mocked."""

    def setUp(self):
        clear_auth_cache()

    def tearDown(self):
        clear_auth_cache()

    def _live(self, run_result, model=None, calls=1):
        from unittest import mock

        import council.providers as prov

        side = run_result if isinstance(run_result, Exception) else None
        with mock.patch.dict(os.environ, {"COUNCIL_DISABLE_LIVE_TEST": "0"}), mock.patch.object(
            prov, "resolve_binary", return_value="/bin/fake"
        ), mock.patch.object(prov.subprocess, "run", side_effect=side, return_value=run_result) as run:
            results = [prov.live_test("glm", model) for _ in range(calls)]
        return results, run.call_count

    def test_ok_is_cached(self):
        from unittest import mock

        (first, second), calls = self._live(mock.Mock(returncode=0, stdout="OK", stderr=""), calls=2)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")
        self.assertEqual(calls, 1)

    def test_expired_login(self):
        from unittest import mock

        (res,), _ = self._live(mock.Mock(returncode=1, stdout="", stderr="{ code: 'project_token_login_failed' }"))
        self.assertEqual(res["status"], "login_required")
        self.assertIn("zcode login zai", res["message"])

    def test_quota_is_reported_per_model(self):
        from unittest import mock

        quota = mock.Mock(returncode=1, stdout="", stderr="error: Your AI credits balance is too low. RESOURCE_EXHAUSTED (code 429)")
        (res,), _ = self._live(quota, model="model-a")
        self.assertEqual(res["status"], "quota_limited")
        self.assertEqual(res["model"], "model-a")
        (other,), calls = self._live(mock.Mock(returncode=0, stdout="OK", stderr=""), model="model-b")
        self.assertEqual(other["status"], "ok")  # a different model is tested separately
        self.assertEqual(calls, 1)

    def test_hanging_cli_is_not_responding(self):
        import subprocess

        (res,), _ = self._live(subprocess.TimeoutExpired(cmd="zcode", timeout=45))
        self.assertEqual(res["status"], "not_responding")

    def test_disabled_by_env(self):
        import council.providers as prov

        self.assertEqual(prov.live_test("glm")["status"], "skipped")


class TestFriendlyCliErrors(unittest.TestCase):
    def test_quota_error_is_readable_and_drops_warnings(self):
        from council.providers import PROVIDERS, _friendly_cli_error

        raw = (
            "warning: --mode plan has no effect\n"
            "error: Your AI credits balance is too low to continue.\n"
            'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429)"}'
        )
        msg = _friendly_cli_error(PROVIDERS["gemini"], raw, 1)
        self.assertIn("usage limit reached", msg)
        self.assertIn("credits balance is too low", msg)
        self.assertNotIn("warning", msg.lower())
        self.assertNotIn("AGY_ERROR", msg)

    def test_gemini_command_answers_directly(self):
        from unittest import mock

        import council.providers as prov

        with mock.patch.object(prov, "resolve_binary", return_value="/bin/agy"):
            cmd = prov._build_command("gemini", "/delete everything")
        self.assertNotIn("--mode", cmd)  # agy's plan mode writes a plan file instead of answering
        self.assertIn("--disable-slash-commands", cmd)
        self.assertFalse(cmd[-1].startswith("/"))  # prompt can't be read as a slash command

    def test_gemini_effort_not_sent_when_model_carries_one(self):
        from unittest import mock

        import council.providers as prov

        with mock.patch.object(prov, "resolve_binary", return_value="/bin/agy"):
            with_suffix = prov._build_command("gemini", "q", model_override="gemini-4-neon-high", effort_override="low")
            without = prov._build_command("gemini", "q", model_override="gemini-pro-orchestrator", effort_override="low")
        self.assertNotIn("--effort", with_suffix)  # agy rejects conflicting efforts
        self.assertIn("--effort", without)


class TestHistorySearch(unittest.TestCase):
    def setUp(self):
        from council.history import delete_session, save_session

        self.delete = delete_session
        self.ids = []
        for sid, question, answer, verdict in [
            ("search_t1", "Postgres or MongoDB for an MVP?", "Pick PostgreSQL for relational billing data.", "Use Postgres."),
            ("search_t2", "Should agents merge their own PRs?", "Only behind branch protection and CI.", "Not by default; gate by risk tier."),
        ]:
            save_session({
                "id": sid, "question": question, "algorithm": "debate", "judge_provider": "Claude",
                "active_providers": ["Claude", "GLM-5.3"], "total_duration_sec": 1.0,
                "stages": [{"stage_id": "round_1", "responses": {"glm": {"provider_name": "GLM-5.3", "content": answer, "ok": True}}}],
                "final_decision": verdict,
            })
            self.ids.append(sid)

    def tearDown(self):
        for sid in self.ids:
            self.delete(sid)

    def _search(self, q):
        from council.history import list_sessions

        return {r["id"]: r for r in list_sessions(query=q) if r["id"] in self.ids}

    def test_matches_question_case_insensitive(self):
        res = self._search("mongodb")
        self.assertEqual(list(res), ["search_t1"])
        self.assertEqual(res["search_t1"]["match"]["where"], "Question")

    def test_matches_inside_an_answer(self):
        res = self._search("branch protection")
        self.assertEqual(list(res), ["search_t2"])
        self.assertEqual(res["search_t2"]["match"]["where"], "GLM-5.3")
        self.assertIn("branch protection", res["search_t2"]["match"]["snippet"])

    def test_matches_the_verdict(self):
        self.assertEqual(self._search("risk tier")["search_t2"]["match"]["where"], "Verdict")

    def test_json_keys_and_misses_do_not_match(self):
        self.assertEqual(self._search("content"), {})  # a JSON key, not text
        self.assertEqual(self._search("kubernetes"), {})

    def test_no_query_lists_everything(self):
        from council.history import list_sessions

        ids = {r["id"] for r in list_sessions()}
        self.assertTrue(set(self.ids) <= ids)
        self.assertNotIn("match", next(r for r in list_sessions() if r["id"] == "search_t1"))
