"""Dashboard readiness and Goose context recovery, with no engine or Goose executable."""

import base64
import sys
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from attachments import MAX_ATTACHMENT_BYTES, data_url, media_urls
from catalog import Catalog, integrated_adapter
from dashboard import (WELCOME_DOCUMENTS, CompletionMetrics, Dashboard, Server, build_id, client_api_key, context_overflow,
                       desktop_control, download_time, model_file, user_dir, welcome_document, working_folder)
from goose_chat import GooseChat, GooseError, Session
from history import History
from updates import Updates
from user_data import UserData, load_json, store_json


class ReadinessTests(unittest.TestCase):
    def dashboard(self, observe):
        options = SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None,
                                  observe=18111 if observe else None, engine_port=18111,
                                  goose="missing-goose-acp.exe", port=18110)
        app = Dashboard(options)
        if not observe:
            app.process = SimpleNamespace(running=lambda: True)
            app.stage = "starting"
        return app

    def test_loading_and_other_non_serving_models_stay_out_of_chat(self):
        for observe in (False, True):
            app = self.dashboard(observe)
            for state, expected in (("loading", "loading"), ("cold", "not_ready"),
                                    ("parked", "not_ready"), ("closing", "not_ready"), ("failed", "failed")):
                with self.subTest(observe=observe, state=state):
                    app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": state}]})
                    status = app.status()
                    self.assertEqual(status["stage"], expected)
                    self.assertFalse(status["ready"])
                    self.assertEqual(status["models"], [])
                    with self.assertRaisesRegex(ValueError, "no longer loaded"):
                        app.chat_session("tiny")
            app.read_engine = Mock(return_value={"data": [{"id": "tiny", "state": "resident"},
                                                         {"id": "slow", "state": "loading"}]})
            self.assertEqual(app.status()["models"], ["tiny"])

    def test_connection_and_key_failures_have_distinct_stages(self):
        app = self.dashboard(True)
        for error, stage in ((PermissionError("set the key"), "unauthorized"),
                             (ValueError("check the port"), "unavailable")):
            app.read_engine = Mock(side_effect=error)
            status = app.status()
            self.assertEqual((status["stage"], status["message"], status["ready"]), (stage, str(error), False))

    def test_failed_update_reopens_sandbox_after_scheduler_stops(self):
        for drained in (True, False):
            with self.subTest(drained=drained):
                app = self.dashboard(False)
                app.process = None
                app.scheduler = Mock()
                app.scheduler.drain.return_value = drained
                offered = {"confirmation": "fixture"}
                app.updates.read_offer = Mock(return_value={"outcome": "available", "candidate": offered})
                app.updates.install_package = Mock(return_value=subprocess.CompletedProcess([], 1, "", "failed"))
                app.updates.install(offered, True)
                self.assertFalse(app.closing)
                self.assertFalse(app.recipe_runs.closed)
                self.assertIsNone(app.chat.composer.current(None))
                self.assertEqual(app.updates.phase, "idle")
                self.assertTrue(app.updates.error)
                if drained:
                    app.updates.install_package.assert_called_once_with("fixture")
                    app.scheduler.start.assert_called_once_with()
                else:
                    app.updates.install_package.assert_not_called()
                    app.scheduler.start.assert_not_called()

    def test_engine_probe_keeps_original_endpoint_across_switch(self):
        app = self.dashboard(False)
        app.key = "fixture"
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200

        def switched(_size):
            app.engine_port, app.key = 18112, "replacement"
            app.advance_engine_generation()
            return b'{"data":[{"id":"old","state":"ready"}]}'

        response.read.side_effect = switched
        with patch("dashboard.http.client.HTTPConnection", return_value=connection) as connect:
            status = app.status()
        self.assertFalse(status["ready"])
        self.assertEqual(status["engine_port"], 18112)
        self.assertTrue(connect.called)
        self.assertTrue(all(call.args[1] == 18111 for call in connect.call_args_list))

    def test_stop_completes_during_status_without_generation_change(self):
        app = self.dashboard(False)
        app.stage = "stopping"

        def stopped():
            if app.refresh.call_count == 2:
                app.process, app.stage, app.message = None, "idle", "Model stopped."

        app.refresh = Mock(side_effect=stopped)
        status = app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertTrue(status["can_start"])
        self.assertIsNone(status["active"])

    def test_malformed_model_list_is_unavailable_not_loading(self):
        app = self.dashboard(True)
        with patch("dashboard.http.client.HTTPConnection") as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            for payload in (b'{}', b'{"data":{}}', b'not json', b'\xff'):
                response.read.return_value = payload
                status = app.status()
                self.assertEqual(status["stage"], "unavailable")
                self.assertIn("invalid model list", status["message"])
            response.read.return_value = b'{"data":[]}'
            self.assertEqual(app.status()["stage"], "not_ready")

    def test_private_and_client_keys_are_redacted(self):
        app = self.dashboard(False)
        app.generation = 3
        for enabled, key in ((False, "dashboard-private-fixture"), (True, "user-owned-fixture")):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as scratch:
                app.api_enabled, app.key = enabled, key
                log = Path(scratch) / "server.log"
                log.write_text(f"Diagnostic {key}", encoding="utf-8")
                app.logs = (log,)
                app.read_engine = Mock(return_value={"data": [{"id": "exact-model-id", "state": "resident"}]})
                status = app.status()
                self.assertNotIn(key, repr(status))
                self.assertIn("[redacted]", status["log"])
                self.assertEqual(status["client_api"], {
                    "base_url": "http://127.0.0.1:18111/v1", "model": "exact-model-id"
                } if enabled else None)

    def test_running_server_reports_actual_placement_and_monitor_access(self):
        app = self.dashboard(False)
        app.profile_name, app.profile_model, app.profile_title = "tiny-1card", "tiny", "Tiny Chat"
        app.generation, app.requested_buses, app.key = 5, [3], "temporary-monitor-fixture"
        card = {"card": 0, "name": "Radeon fixture", "bdf": "0000:03:00.0",
                "integrated": False, "vram_bytes": 32 << 30}
        responses = {
            "/v1/models": {"data": [{"id": "tiny", "state": "resident", "capabilities": {"chat": True}}]},
            "/admin/fleet": {"models": [{"id": "tiny", "cards": [0], "vram_bytes_by_card": {"0": 14 << 30}}],
                             "cards": [card]},
        }
        app.read_engine = Mock(side_effect=lambda route, _key, _port: responses[route])
        active = app.status()["active"]
        self.assertEqual((active["profile"], active["title"], active["chat_model"]),
                         ("tiny-1card", "Tiny Chat", "tiny"))
        self.assertEqual((active["devices"], active["model_vram"]), ([card], {"0": 14 << 30}))
        self.assertNotIn(app.key, repr(active))
        notice = "Reading experts from disk can make responses much slower."
        responses["/v1/models"]["data"][0]["capabilities"]["vram_fit_notice"] = notice
        self.assertIn(notice, app.status()["message"])
        with patch("dashboard.webbrowser.open", return_value=True) as browser:
            with self.assertRaisesRegex(ValueError, "server changed"):
                app.live_monitor({"action": "open", "generation": 4})
            browser.assert_not_called()
            app.live_monitor({"action": "open", "generation": 5, "url": "https://example.invalid"})
            browser.assert_called_once_with("http://127.0.0.1:18111/dashboard")
        with self.assertRaisesRegex(ValueError, "server changed"):
            app.stop(expected_generation=4)
        self.assertEqual(app.live_monitor({"action": "copy-key", "generation": 5}), {"key": app.key})
        app.api_enabled = True
        with self.assertRaisesRegex(ValueError, "key you configured"):
            app.live_monitor({"action": "copy-key", "generation": 5})

    def test_switch_checks_before_stop_without_loading_or_reserving_the_current_port(self):
        app = self.dashboard(False)
        with tempfile.TemporaryDirectory() as scratch, patch("dashboard.subprocess.run") as check, \
                patch("dashboard.host_memory") as memory:
            root = Path(scratch)
            model = root / "other model.rad"
            model.touch()
            profile = root / "profiles/other.yaml"
            profile.parent.mkdir()
            profile.write_text("server:\n  process-per-card: true\nmodels:\n  other:\n    model: other.rad\n"
                               "    tp: 2\n    host-pool-mib: 2048\n    expert-ram-mib: 1024\n"
                               "    prefix-cache-mib: 1024\n    host-headroom-mib: 7168\n", encoding="utf-8")
            app.root = root / "state"
            app.catalog = Catalog(root, root / "user")
            current = app.process
            body = {"profile": "other", "model_path": str(model), "buses": "3,9", "context": 4096,
                    "expected_generation": app.generation, "engine_port": app.engine_port, "drafting": "off"}
            with self.assertRaisesRegex(ValueError, "server changed"):
                app.check_switch({**body, "expected_generation": -1})
            with self.assertRaisesRegex(ValueError, "existing local"):
                app.check_switch({**body, "model_path": str(root / "missing.rad")})
            with socket.socket() as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen()
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    app.check_switch({**body, "engine_port": occupied.getsockname()[1]})
            check.assert_not_called()
            check.return_value = SimpleNamespace(returncode=1, stdout=b"")
            with self.assertRaisesRegex(ValueError, "validation"):
                app.check_switch(body)
            check.return_value = SimpleNamespace(returncode=0, stdout=b"serve: WARNING: sidecar is missing: x")
            with self.assertRaisesRegex(ValueError, "missing"):
                app.check_switch(body)
            check.return_value = SimpleNamespace(returncode=0, stdout=b"")
            memory.return_value = {"available": (21 << 30) - 1}
            with self.assertRaisesRegex(ValueError, "21.0 GiB"):
                app.check_switch(body)
            memory.return_value = {"available": 21 << 30}
            with patch("dashboard.check_engine_port") as probe:
                app.check_switch(body)
                probe.assert_not_called()
            args = check.call_args.args[0]
            self.assertEqual(Path(args[args.index("-File") + 1]).name, "serve.ps1")
            self.assertIn("-Check", args)
            self.assertNotIn("-Bus", args)
            self.assertNotIn("-Fetch", args)
            self.assertIn(str(model), args)
            self.assertFalse(Path(args[args.index("-Profile") + 1]).exists())
            self.assertIs(app.process, current)
            self.assertEqual(app.generation, body["expected_generation"])
            self.assertEqual(app.stage, "starting")

    def test_user_managed_key_sources(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            key_file = root / "api key.txt"
            key_file.write_bytes(b"\xef\xbb\xbfmy-test-key\r\n")
            self.assertEqual(client_api_key(root, f"file:{key_file}"), "my-test-key")
            with patch.dict(os.environ, {"TEST_DASHBOARD_CLIENT_KEY": "other-user-key"}):
                (root / "settings.json").write_text('{"api_key":"env:TEST_DASHBOARD_CLIENT_KEY"}', encoding="utf-8")
                self.assertEqual(client_api_key(root, ""), "other-user-key")
            key_file.write_text("first\nsecond", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "single nonempty line"):
                client_api_key(root, f"file:{key_file}")
            with self.assertRaisesRegex(ValueError, "user-managed key"):
                client_api_key(root, "off")

    def test_renderer_http_never_contains_managed_engine_credential(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            app = self.dashboard(False)
            app.key = "known-fixture-generated-private-key"
            app.logs = (root / "server.log",)
            app.logs[0].write_text(f"Engine trace {app.key}", encoding="utf-8")
            app.read_engine = Mock(return_value={"data": [{"id": "fixture-model", "state": "resident"}]})
            # Give every renderer-side store a disposable root.
            app.data = UserData(root / "dashboard")
            app.desktop = True
            app.model_scan.start = Mock()
            app.chat.history = History(root / "dashboard")
            app.benchmarks.root = root / "dashboard/benchmarks"
            with Server(0, app) as server:
                background = threading.Thread(target=server.serve_forever, daemon=True)
                background.start()
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
                try:
                    for path in ("/", "/api/status", "/api/chat", "/api/catalog", "/api/preferences",
                                 "/api/update", "/api/benchmarks", "/api/chat/history", *WELCOME_DOCUMENTS):
                        conn.request("GET", path, headers={"X-Brilliance-Dashboard": "1"})
                        result = conn.getresponse()
                        payload = result.read()
                        self.assertEqual(result.status, 200, path)
                        self.assertNotIn(app.key.encode(), payload, path)
                        if path == "/api/status":
                            self.assertIn(b"[redacted]", payload)
                        if path in WELCOME_DOCUMENTS:
                            self.assertEqual(payload, welcome_document(path).read_bytes())
                        if path == "/api/guide/agent":
                            self.assertIn(b"# Operate Brilliance with a local agent", payload)
                        if path == "/api/guide/server":
                            self.assertIn(b"# Brilliance Server", payload)
                    app.model_scan.start.assert_not_called()
                    conn.request("POST", "/api/live-monitor", b'{"action":"copy-key","generation":0}',
                                 headers={"Content-Type": "application/json", "X-Brilliance-Dashboard": "1",
                                          "Origin": "https://example.invalid"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 403)
                    self.assertNotIn(app.key.encode(), reply.read())
                finally:
                    conn.close()
                    server.shutdown()
                    background.join()


class FakeEngine:
    """A model server process that leaves when told to: stands in for an engine still draining."""

    def __init__(self):
        self.pid = 4242
        self.left = threading.Event()
        self.closed = 0

    def running(self):
        return not self.left.is_set()

    def close(self):
        self.closed += 1


class StopLifecycleTests(unittest.TestCase):
    """dpol-lifecycle (B1): a stop that outlasts stop-server.ps1's wait (exit 3) stays "stopping" with its
    elapsed time, Stop isn't offered again, and no second Ctrl-Break is sent, not even on close. The stop
    script is faked: no engine is wedged."""

    def setUp(self):
        options = SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None, observe=None,
                                  engine_port=18111, goose="missing-goose-acp.exe", port=18110)
        self.app = Dashboard(options)
        self.engine = FakeEngine()
        self.app.process, self.app.stage = self.engine, "starting"
        for name, value in (("STOP_POLL_S", 0.01), ("STOP_WAIT_S", 0.2)):
            patcher = patch(f"dashboard.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.engine.left.set)

    def stop_script(self, code):
        result = SimpleNamespace(returncode=code, stdout=b"stop: 4242 still running after 120 s. Not killed; ask the user.",
                                 stderr=b"")
        patcher = patch("dashboard.subprocess.run", return_value=result)
        run = patcher.start()
        self.addCleanup(patcher.stop)
        return run

    def wait_for(self, check, what):
        deadline = time.monotonic() + 5
        while not check():
            if time.monotonic() > deadline:
                self.fail(f"timed out waiting for {what}")
            time.sleep(0.01)

    def test_a_timed_out_stop_keeps_waiting_with_no_second_ctrl_break(self):
        run = self.stop_script(3)
        self.app.stop()
        self.wait_for(lambda: self.app.stop_waiting, "the stop to time out")
        status = self.app.status()
        self.assertEqual(status["stage"], "stopping")
        self.assertTrue(status["stop_waiting"])
        self.assertIsInstance(status["stop_elapsed"], int)
        self.assertEqual(status["message"], "The engine is finishing its work and freeing the cards.")
        self.assertFalse(status["can_stop"])
        self.assertFalse(status["can_start"])
        self.assertIsNone(status["load_elapsed"])
        with self.assertRaisesRegex(ValueError, "no running dashboard-managed model"):
            self.app.stop()
        time.sleep(0.1)
        self.assertEqual(self.app.stage, "stopping")
        self.engine.left.set()
        self.app.worker.join(5)
        status = self.app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertTrue(status["can_start"])
        self.assertIsNone(status["stop_elapsed"])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.engine.closed, 1)
        self.assertIn("stop-server.ps1", " ".join(run.call_args.args[0]))

    def test_close_during_a_timed_out_stop_sends_nothing_more(self):
        run = self.stop_script(3)
        self.app.stop()
        self.wait_for(lambda: self.app.stop_waiting, "the stop to time out")
        self.assertFalse(self.app.start_drain())    # the engine is still draining: the close gives up
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.app.stage, "stopping")
        self.engine.left.set()
        self.app.resume_after_failed_update()
        status = self.app.status()
        self.assertEqual((status["stage"], status["message"]), ("idle", "Model stopped."))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.engine.closed, 1)

    def test_a_stop_that_never_reached_the_engine_can_be_retried(self):
        run = self.stop_script(1)
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual(self.app.stage, "starting")
        self.assertIn("You can retry Stop", self.app.message)
        self.assertIsNone(self.app.break_sent)
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual(run.call_count, 2)

    def test_a_prompt_stop_finishes(self):
        run = self.stop_script(0)
        result = run.return_value
        run.side_effect = lambda *args, **kwargs: (self.engine.left.set(), result)[1]   # the engine leaves in time
        self.app.stop()
        self.app.worker.join(5)
        self.assertEqual((self.app.stage, self.app.message, self.app.process), ("idle", "Model stopped.", None))
        self.assertEqual(run.call_count, 1)


class FirstBuildStartTests(unittest.TestCase):
    """dpol-lifecycle (B2): the first model start of a build on this PC is noted once."""

    def test_first_start_is_once_per_build(self):
        with tempfile.TemporaryDirectory() as folder:
            data = UserData(Path(folder))
            self.assertTrue(data.first_start_of_build("2026.12.13+abc"))
            self.assertFalse(data.first_start_of_build("2026.12.13+abc"))
            self.assertTrue(UserData(Path(folder)).first_start_of_build("2026.12.14+def"))
            self.assertFalse(data.first_start_of_build(""))
            self.assertEqual(data.read()["preferences"]["started_build"], "2026.12.14+def")

    def test_build_id(self):
        self.assertEqual(build_id({"kind": "package", "version": "2026.12.13", "commit": "abc", "dirty": False}),
                         "2026.12.13+abc")
        for identity in ({"kind": "unavailable"}, {"kind": "checkout", "version": "", "commit": "abc"}, None):
            self.assertEqual(build_id(identity), "")

    def test_status_reports_the_note_only_while_loading(self):
        options = SimpleNamespace(model_dir=[], state_dir=Path("unused"), exe=None, observe=None,
                                  engine_port=18111, goose="missing-goose-acp.exe", port=18110)
        app = Dashboard(options)
        app.first_build_start, app.stage, app.launch_started = True, "launching", time.monotonic()
        self.assertTrue(app.status()["first_build_start"])
        app.stage = "idle"
        self.assertFalse(app.status()["first_build_start"])


class ContextRecoveryTests(unittest.TestCase):
    def test_usage_chunk_preserves_reported_decode_rate(self):
        metrics = CompletionMetrics(True)
        metrics.feed(b'data: {"choices":[{"delta":{"content":"usage"}}]}\n\ndata: {"usage":')
        self.assertIsNone(metrics.latest)
        metrics.feed(b'{"prompt_tokens":45,"completion_tokens":9},"timings":{"predicted_per_second":88.9}}\n\n')
        self.assertEqual(metrics.latest, {"prompt": 45, "completion": 9, "decode": 88.9})

    def test_cancel_and_provider_error_retire_acp_and_its_credential(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                app = GooseChat(["stub"], Path("unused"), "http://localhost:18110")
                session = app.current = Session(app, "tiny", "key", 4096)
                session.acp = acp = Mock()
                if cancelled:
                    acp.reply.return_value = {"stopReason": "cancelled"}
                else:
                    acp.reply.side_effect = GooseError("fixture rejected this prompt")
                app.worker = Mock()
                session.turn = threading.Event()
                session.state = "ready"
                session.busy = True
                session.cancelling = cancelled
                session.user_message = {"id": "user", "role": "user", "text": "visible instruction"}
                session.messages.append(session.user_message)
                if not cancelled:
                    session.reply = {"id": "reply", "role": "goose", "text": "fixture rejected this prompt"}
                    session.messages.append(session.reply)
                old_relay = session.token
                session.run_prompt((1, None))
                self.assertEqual(session.messages[-1]["text"], "visible instruction")
                self.assertEqual(session.messages[-1]["status"], "cancelled" if cancelled else "failed")
                self.assertTrue(session.context_reset)
                self.assertFalse(session.busy)
                self.assertEqual(session.state, "starting")
                self.assertIsNone(app.provider_session(old_relay))
                app.worker.assert_called_once_with(session.reopen, acp)


OVERFLOW_BODY = json.dumps({"error": {
    "message": "This model's maximum context length is 8192 tokens: the request (8573 tokens) exceeds the available "
               "context size (8192 tokens) and leaves nothing to generate into; shorten the prompt by at least 382 tokens",
    "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
    "n_prompt_tokens": 8573, "n_ctx": 8192}})


class ContextOverflowTests(unittest.TestCase):
    def test_small_context_names_the_setting_and_keeps_the_agent_phrase(self):
        error = context_overflow(OVERFLOW_BODY)
        self.assertEqual(error["code"], "context_length_exceeded")
        self.assertEqual((error["n_ctx"], error["n_prompt_tokens"]), (8192, 8573))
        message = error["message"]
        self.assertIn("maximum context length is 8192 tokens", message)
        self.assertIn("8,192 tokens of context", message)
        self.assertIn("This request needs 8,573 tokens.", message)
        self.assertIn("Open Local Models, then Advanced", message)
        self.assertIn("16,384 or more", message)
        # Goose HTML-escapes the text it shows.
        self.assertFalse(set("{<>&") & set(message), message)

    def test_large_context_suggests_a_new_chat_not_16k(self):
        body = json.loads(OVERFLOW_BODY)
        body["error"].update(n_ctx=32768, n_prompt_tokens=33000)
        message = context_overflow(json.dumps(body))["message"]
        self.assertIn("maximum context length is 32768 tokens", message)
        self.assertIn("Start a new chat", message)
        self.assertNotIn("16,384", message)

    def test_other_errors_pass_through(self):
        for raw in ("", "not json", "[]", json.dumps({"error": "plain"}),
                    json.dumps({"error": {"code": "invalid_value", "message": "x"}}),
                    json.dumps({"error": {"code": "context_length_exceeded", "message": "x"}})):
            self.assertIsNone(context_overflow(raw), raw)

    def test_relay_replaces_engine_overflow_body_and_logs_max_tokens(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import dashboard as dashboard_module
        received = []

        class Engine(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                payload = OVERFLOW_BODY.encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        self.addCleanup(engine.server_close)
        self.addCleanup(engine.shutdown)
        app = ReadinessTests.dashboard(None, True)
        app.engine_port = engine.server_port
        session = SimpleNamespace(model="tiny", context=8192, engine_key="engine-secret", connections=set(),
                                  inference_active=lambda: True, forward_attachments=lambda _messages: None,
                                  cleaned=lambda value, limit=None: value[:limit])
        app.chat.provider_session = lambda token, _generation: session if token == "relay-token" else None
        dashboard_module._logged_max_tokens.clear()
        with Server(0, app) as server, patch("sys.stderr") as stderr:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for _ in range(2):
                    body = json.dumps({"model": "tiny", "max_tokens": 4096, "stream": True,
                                       "messages": [{"role": "user", "content": "hello"}]})
                    conn.request("POST", "/goose/v1/chat/completions", body,
                                 {"Authorization": "Bearer relay-token", "Content-Type": "application/json"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 400)
                    error = json.loads(reply.read())["error"]
                    self.assertEqual(error["code"], "context_length_exceeded")
                    self.assertIn("maximum context length is 8192 tokens", error["message"])
                    self.assertIn("16,384 or more", error["message"])
                    self.assertNotIn("Server HTTP", error["message"])
            finally:
                conn.close()
                server.shutdown()
                background.join()
        self.assertEqual(len(received), 2)
        logged = "".join(str(call.args[0]) for call in stderr.write.call_args_list)
        self.assertEqual(logged.count("Goose request max_tokens: 4096"), 1, logged)
        self.assertNotIn("hello", logged)


class ChatModeTests(unittest.TestCase):
    def test_mode_defaults_and_saved_chats(self):
        chat = GooseChat(["stub"], Path("unused"), "http://localhost:18110")
        self.assertEqual(Session(chat, "tiny", "key", 4096).mode, "agent")  # recipes and schedules
        self.assertEqual(Session(chat, "tiny", "key", 4096, mode="chat").mode, "chat")
        # A saved chat keeps its mode; one saved before modes existed was an Agent chat.
        def record(letter, **mode):
            return {"id": letter * 32, "title": "t", "messages": [], **mode}

        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("a", mode="chat"), mode="agent").mode, "chat")
        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("b"), mode="chat").mode, "agent")
        self.assertEqual(Session(chat, "tiny", "key", 4096, record=record("c", mode="bogus")).mode, "agent")
        session = Session(chat, "tiny", "key", 4096, mode="chat")
        self.assertEqual(session.snapshot(1)["mode"], "chat")

    def test_mode_is_saved_with_the_chat(self):
        with tempfile.TemporaryDirectory() as temp:
            chat = GooseChat(["stub"], Path(temp) / "goose", "http://localhost:18110", History(Path(temp)))
            session = chat.current = Session(chat, "tiny", "key", 4096, mode="chat")
            session.messages.append({"id": "user", "role": "user", "text": "hello"})
            session.archive()
            record = chat.saved(session.id)
            self.assertEqual(record["mode"], "chat")
            self.assertEqual(Session(chat, "tiny", "key", 4096, record=record).mode, "chat")

    def test_drop_removes_developer_and_verifies(self):
        from goose_extensions import CHAT_MODE_DROPS, GooseExtensions
        self.assertEqual(CHAT_MODE_DROPS, ("developer", "summon", "tom", "extensionmanager"))
        extensions = GooseExtensions()
        live = {"developer": {"key": "developer"}, "summon": {"key": "summon"}, "fixture-mcp": {"key": "fixture-mcp"}}
        calls = []

        def request(_acp, method, params=None, timeout=12):
            calls.append((method, params))
            return {}

        extensions.request = request
        extensions.session_entries = lambda _acp, _id, _timeout=12: {"fixture-mcp": {"key": "fixture-mcp"}}
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        # Only the loaded defaults are removed; an extension the user added stays.
        self.assertEqual((list(kept), error), (["fixture-mcp"], ""))
        self.assertEqual(calls, [("session/extensions/remove", {"sessionId": "s1", "extensionKey": key})
                                 for key in ("developer", "summon")])
        extensions.session_entries = lambda _acp, _id, _timeout=12: live
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        self.assertIn("kept some tools", error)

        def refuse(*_args, **_kwargs):
            raise GooseError("fixture")

        extensions.request = refuse
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live)
        self.assertIs(kept, live)
        self.assertIn("could not turn off", error)

    def test_drop_keeps_setups_and_restore_adds_them_back(self):
        from goose_extensions import CHAT_MODE_DROPS, GooseExtensions
        extensions = GooseExtensions()
        developer = {"type": "platform", "name": "developer", "timeout": 30}
        live = {"developer": {"key": "developer"}, "fixture-mcp": {"key": "fixture-mcp"}}
        calls = []

        def request(_acp, method, params=None, timeout=12):
            calls.append((method, params, timeout))
            if method == "session/extensions/list":
                return {"extensions": [{"extensionKey": "developer", "extension": developer},
                                       {"extensionKey": "fixture-mcp", "extension": {"type": "mcp"}}]}
            return {}

        extensions.request = request
        extensions.session_entries = lambda _acp, _id, _timeout=12: {"fixture-mcp": {"key": "fixture-mcp"}}
        saved = {}
        kept, error = extensions.drop(None, "s1", CHAT_MODE_DROPS, live, saved)
        self.assertEqual((list(kept), error, saved), (["fixture-mcp"], "", {"developer": developer}))
        # Agent: the saved setup comes back; a default without one uses Goose's enabled entry or its platform
        # extension; a default the user turned off in Goose's settings stays off.
        calls.clear()
        installed = {"summon": {"enabled": True, "extension": {"type": "platform", "name": "summon", "description": "s"}},
                     "tom": {"enabled": False, "extension": {"type": "platform", "name": "tom"}}}
        everything = {key: {"key": key} for key in ("developer", "summon", "extensionmanager", "fixture-mcp")}
        extensions.session_entries = lambda _acp, _id, _timeout=12: everything
        kept, error = extensions.restore(None, "s1", CHAT_MODE_DROPS, {"fixture-mcp": {}}, saved, installed)
        self.assertEqual((kept, error), (everything, ""))
        self.assertEqual(calls, [
            ("session/extensions/add", {"sessionId": "s1", "extension": developer}, 35),
            ("session/extensions/add", {"sessionId": "s1", "extension": installed["summon"]["extension"]}, 305),
            ("session/extensions/add", {"sessionId": "s1", "extension": {"type": "platform", "name": "extensionmanager"}}, 305)])
        extensions.session_entries = lambda _acp, _id, _timeout=12: {}
        self.assertIn("did not turn all", extensions.restore(None, "s1", CHAT_MODE_DROPS, {}, saved, installed)[1])

        def refuse(*_args, **_kwargs):
            raise GooseError("fixture")

        extensions.request = refuse
        self.assertIn("could not turn the tools back on",
                      extensions.restore(None, "s1", CHAT_MODE_DROPS, {}, saved, installed)[1])

    def mode_session(self, temp, mode):
        chat = GooseChat(["stub"], Path(temp) / "goose", "http://localhost:18110", History(Path(temp)))
        session = chat.current = Session(chat, "tiny", "key", 4096, mode=mode)
        session.acp, session.session_id, session.state = Mock(), "acp-fixture", "ready"
        session.messages.append({"id": "user", "role": "user", "text": "hello"})
        session.archive()
        fake = Mock()
        fake.request.return_value = {"tools": [], "availableCommands": []}
        chat.settings = SimpleNamespace(extensions=fake)
        return chat, session, fake

    def test_switch_mode_changes_extensions_and_history(self):
        with tempfile.TemporaryDirectory() as temp:
            chat, session, fake = self.mode_session(temp, "chat")
            fake.session_entries.return_value = {}
            fake.restore.return_value = ({"developer": {"key": "developer"}}, "")
            session.mode_restore = {"developer": {"type": "platform", "name": "developer"}}
            session.switch_mode("agent", {"tom": {}})
            self.assertEqual(session.mode, "agent")
            self.assertEqual(fake.restore.call_args.args[2:],
                             (("developer", "summon", "tom", "extensionmanager"), {}, session.mode_restore, {"tom": {}}))
            self.assertEqual(list(session.live_extensions), ["developer"])
            self.assertEqual(chat.saved(session.id)["mode"], "agent")  # History remembers the latest mode.
            fake.session_entries.return_value = {"developer": {"key": "developer"}}
            fake.drop.return_value = ({}, "")
            session.switch_mode("chat", {})
            self.assertIs(fake.drop.call_args.args[4], session.mode_restore)
            self.assertEqual((session.mode, session.live_extensions, chat.saved(session.id)["mode"]), ("chat", {}, "chat"))
            revision = session.extension_revision
            session.switch_mode("chat", {})  # already Chat: nothing to do
            self.assertEqual(session.extension_revision, revision)
            # A refused change keeps the mode, shows the error and leaves History as it was.
            fake.restore.return_value = ({}, "Goose could not turn the tools back on for this chat. Open Extensions to add them.")
            with self.assertRaises(GooseError):
                session.switch_mode("agent", {})
            self.assertEqual((session.mode, chat.saved(session.id)["mode"]), ("chat", "chat"))
            self.assertIn("could not turn the tools back on", session.snapshot(1)["extension_error"])
            with self.assertRaises(ValueError):
                session.switch_mode("plain", {})
            session.launch_setup = object()
            with self.assertRaisesRegex(ValueError, "recipe chat"):
                session.switch_mode("agent", {})

    def test_set_mode_waits_for_an_idle_chat_and_reads_settings_for_agent(self):
        with tempfile.TemporaryDirectory() as temp:
            chat, session, fake = self.mode_session(temp, "chat")
            session.switch_mode = Mock()
            installed = {"developer": {"enabled": True}}
            fake.config_entries.return_value = (installed, {})
            client = Mock()
            client.return_value.__enter__ = Mock(return_value="settings-acp")
            client.return_value.__exit__ = Mock(return_value=False)
            chat.settings.client = client
            self.assertEqual(chat.action({"session": session.id, "mode": "agent"}, "mode"), {"ok": True, "mode": "chat"})
            session.switch_mode.assert_called_once_with("agent", installed)
            session.switch_mode.reset_mock()
            chat.set_mode(session.id, "chat")
            session.switch_mode.assert_called_once_with("chat", {})
            session.busy = True
            with self.assertRaisesRegex(GooseError, "ready"):
                chat.set_mode(session.id, "agent")
            with self.assertRaises(GooseError):
                chat.set_mode("not-a-chat", "agent")

    def test_mode_route_reaches_the_chat(self):
        app = ReadinessTests().dashboard(False)
        app.chat_action = Mock(return_value={"ok": True, "mode": "agent"})
        with Server(0, app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                conn.request("POST", "/api/chat/mode", json.dumps({"session": "a" * 32, "mode": "agent"}),
                             {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"})
                reply = conn.getresponse()
                self.assertEqual((reply.status, json.loads(reply.read())), (202, {"ok": True, "mode": "agent"}))
                self.assertEqual(app.chat_action.call_args.args, ({"session": "a" * 32, "mode": "agent"}, "mode"))
            finally:
                conn.close()
                server.shutdown()
                background.join()

    def test_session_route_takes_chat_agent_or_nothing(self):
        app = ReadinessTests().dashboard(False)
        app.chat_session = Mock()
        with Server(0, app) as server:
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                for body, status, mode in (({"model": "tiny"}, 202, "chat"), ({"model": "tiny", "mode": "agent"}, 202, "agent"),
                                           ({"model": "tiny", "mode": "chat"}, 202, "chat"),
                                           ({"model": "tiny", "mode": "plain"}, 400, None)):
                    app.chat_session.reset_mock()
                    conn.request("POST", "/api/chat/session", json.dumps(body),
                                 {"Content-Type": "application/json", "X-Brilliance-Dashboard": "1"})
                    reply = conn.getresponse()
                    reply.read()
                    self.assertEqual(reply.status, status, body)
                    if mode:
                        self.assertEqual(app.chat_session.call_args.kwargs["mode"], mode)
                    else:
                        app.chat_session.assert_not_called()
            finally:
                conn.close()
                server.shutdown()
                background.join()


class AttachmentTests(unittest.TestCase):
    def session(self, folder, vision=True, media=()):
        chat = GooseChat(["stub"], folder / "goose", "http://127.0.0.1:18110", History(folder))
        session = chat.current = Session(chat, "qwen", "key", 4096, vision=vision, media=media)
        session.acp = Mock()
        session.session_id = "acp-fixture"
        session.state = "ready"
        session.accepts_images = vision
        session.accepts_text_files = True
        chat.worker = Mock()
        return chat, session

    def test_prompt_sends_acp_image_and_saves_only_attachment_metadata(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            encoded = base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
            image = {"mimeType": "image/png", "data": encoded, "name": r"C:\photos\sample.png"}
            chat.action({"session": session.id, "text": "  Describe this.  ", "images": [image]}, "prompt")
            session.acp.begin.assert_called_once_with("session/prompt", {"sessionId": "acp-fixture", "prompt": [
                {"type": "text", "text": "Describe this."},
                {"type": "image", "mimeType": "image/png", "data": encoded},
            ]})
            with self.assertRaisesRegex(GooseError, "did not forward"):
                session.check_images([{"role": "user", "content": "Describe this."}])
            session.check_images([{"role": "user", "content": [{"type": "image_url",
                                  "image_url": {"url": f"data:image/png;base64,{encoded}"}}]}])
            session.acp.reply.return_value = {"stopReason": "end_turn"}
            session.run_prompt((1, None))
            saved = chat.saved(session.id)
            self.assertEqual(saved["messages"][0]["images"], [{"name": "sample.png", "mimeType": "image/png"}])
            self.assertEqual(saved["locator"], {"store_id": session.id, "session_id": "acp-fixture"})
            self.assertNotIn(encoded, json.dumps(saved))

    def test_input_limits_and_model_capability(self):
        encoded = base64.b64encode(b"GIF89a" + b"0" * (MAX_ATTACHMENT_BYTES // 2)).decode()
        valid = {"name": "one.gif", "mimeType": "image/gif", "data": encoded}
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            for images, error in (([valid] * 5, "4 files"), ([valid] * 2, "4 MiB"),
                                  ([{**valid, "data": "invalid"}], "supported image"),
                                  ([{**valid, "mimeType": "image/jpeg"}], "supported image"),
                                  ([{"mimeType": "text/plain", "data": "/w=="}], "Save text attachments as UTF-8"),
                                  ([{"mimeType": "application/pdf", "data": "eA=="}], "supported image")):
                with self.subTest(error=error), self.assertRaisesRegex(GooseError, error):
                    chat.action({"session": session.id, "text": "", "images": images}, "prompt")
            session.accepts_images = False
            with self.assertRaisesRegex(GooseError, "cannot accept image"):
                chat.action({"session": session.id, "text": "Image?", "images": [valid]}, "prompt")
            with self.assertRaisesRegex(GooseError, "cannot accept video"):
                chat.action({"session": session.id, "text": "", "attachments": [
                    {"mimeType": "video/mp4", "data": "eA=="}]}, "prompt")
            session.acp.begin.assert_not_called()
            self.assertEqual(session.messages, [])

    def test_image_only_turn_has_a_history_title(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch))
            image = {"name": "fixture.webp", "mimeType": "image/webp",
                     "data": base64.b64encode(b"RIFF\x00\x00\x00\x00WEBPfixture").decode()}
            chat.action({"session": session.id, "text": "", "images": [image]}, "prompt")
            self.assertEqual(session.acp.begin.call_args.args[1]["prompt"], [
                {"type": "image", "mimeType": image["mimeType"], "data": image["data"]}])
            self.assertEqual(chat.saved(session.id)["title"], "Image attachment")

    def test_media_references_are_restored_across_chat_resume_and_removed_by_history(self):
        with tempfile.TemporaryDirectory() as scratch:
            chat, session = self.session(Path(scratch), media=("video", "audio"))
            video = b"\x00\x00\x00\x18ftypmp42fixture"
            audio = b"RIFF\x00\x00\x00\x00WAVEfixture"
            files = [{"name": "clip.mp4", "mimeType": "video/mp4", "data": base64.b64encode(video).decode()},
                     {"name": "tone.wav", "mimeType": "audio/wav", "data": base64.b64encode(audio).decode()},
                     {"name": "notes.txt", "mimeType": "text/plain", "data": "Zml4dHVyZSBub3Rlcw=="}]
            chat.action({"session": session.id, "text": "Summarize.", "attachments": files}, "prompt")
            parts = session.acp.begin.call_args.args[1]["prompt"]
            self.assertEqual(parts[-1], {"type": "resource", "resource": {
                "uri": "attachment:///notes.txt", "mimeType": "text/plain", "text": "fixture notes",
            }})
            wire_text = "\n".join(part["text"] for part in parts[:-1])
            fake = [{"role": "user", "content": "Goose dropped the marker"}]
            with self.assertRaisesRegex(GooseError, "did not forward"):
                session.forward_attachments(fake)
            messages = [{"role": "user", "content": wire_text}]
            session.forward_attachments(messages)
            self.assertEqual(list(media_urls(messages[0], "video")), [data_url("video/mp4", video)])
            self.assertEqual(list(media_urls(messages[0], "audio")), [data_url("audio/wav", audio)])
            self.assertNotIn("brilliance-media", json.dumps(messages))
            session.acp.reply.return_value = {"stopReason": "end_turn"}
            session.run_prompt((1, None))
            record = chat.saved(session.id)
            self.assertNotIn(base64.b64encode(video).decode(), json.dumps(record))
            resumed = Session(chat, "qwen", "key", 4096, record=record, media=("video", "audio"))
            messages = [{"role": "user", "content": wire_text}, {"role": "user", "content": "Another question."}]
            resumed.forward_attachments(messages)
            self.assertEqual(list(media_urls(messages[0], "video")), [data_url("video/mp4", video)])
            self.assertEqual(messages[1]["content"], "Another question.")
            owned = session.media_folder / record["messages"][0]["attachments"][0]["ref"]
            owned.write_bytes(video[:-1] + b"z")
            with self.assertRaisesRegex(GooseError, "saved media attachment is invalid"):
                resumed.forward_attachments([{"role": "user", "content": wire_text}])
            chat.current = None
            chat.delete_native = Mock()
            chat.delete(session.id)
            chat.collect()
            self.assertFalse(session.media_folder.exists())

    def test_status_trusts_only_explicit_capabilities_of_served_chat_models(self):
        app = ReadinessTests().dashboard(True)
        app.read_engine = Mock(side_effect=lambda path, *_: {"data": [
            {"id": "vision", "state": "resident", "capabilities": {"chat": True, "image": True, "video": True}},
            {"id": "text", "state": "resident", "capabilities": {"chat": True, "image": False}},
            {"id": "generator", "state": "ready", "capabilities": {"chat": False, "image": True}},
            {"id": "loading", "state": "loading", "capabilities": {"chat": True, "image": True}},
            {"id": "unknown", "state": "resident"},
        ]} if path == "/v1/models" else None)
        self.assertEqual(app.status()["attachment_models"], {"vision": ["image", "video"], "text": [],
                                                             "generator": [], "unknown": []})


class DesktopProtocolTests(unittest.TestCase):
    def test_welcome_has_desktop_agent_and_server_actions(self):
        welcome = (Path(__file__).resolve().parents[1] / "dashboard/index.html").read_text(encoding="utf-8")
        brand = '<span class="brand-word">Brilliance<span aria-hidden="true">!</span></span>'
        self.assertIn(f"<h2>{brand} Desktop App</h2>", welcome)
        self.assertIn("<h2>Agent-driven</h2>", welcome)
        self.assertIn(f"<h2>{brand} Server</h2>", welcome)
        self.assertIn('"Brilliance Server.cmd" &lt;profile&gt;', welcome)
        self.assertIn('id="welcome-hide" type="checkbox"', welcome)

    def test_tray_request_reports_the_native_outcome(self):
        app = ReadinessTests().dashboard(False)
        server = Mock(dashboard=app)
        app.shutdown = Mock(return_value=True)

        def native_host(request):
            command, enabled, token = request.split()
            self.assertEqual((command, enabled), ("TRAY", "1"))
            # A private desktop can reject the icon. A late reply for another request is ignored.
            desktop_control(server, [f"TRAY_RESULT {'0' * 16} 1\n",
                                     f"TRAY_RESULT {token} 0\n", "QUIT\n"], Mock())

        with patch("dashboard.desktop_report", side_effect=native_host):
            self.assertFalse(app.set_tray(True))
        self.assertEqual(app.tray_results, {})

    def test_rejected_drain_keeps_companion_alive_for_retry(self):
        server = Mock()
        server.dashboard.download_pending.return_value = False
        server.dashboard.shutdown.side_effect = [False, True]
        report = Mock()
        desktop_control(server, ["ignored\n", "QUIT\n", "QUIT\n"], report)
        report.assert_called_once_with("DRAIN_FAILED")
        server.shutdown.assert_called_once_with()

    def test_close_requires_confirmation_during_a_download(self):
        server = Mock()
        server.dashboard.download_pending.return_value = True
        report = Mock()

        def commands():
            yield "QUIT\n"
            server.dashboard.shutdown.assert_not_called()
            report.assert_called_once_with("CONFIRM_DOWNLOAD_CANCEL")
            yield "QUIT_CANCEL_DOWNLOAD\n"

        desktop_control(server, commands(), report)
        server.dashboard.shutdown.assert_called_once_with()
        server.shutdown.assert_called_once_with()

    def test_parent_eof_drains(self):
        server = Mock()
        server.dashboard.shutdown.return_value = False
        report = Mock()
        desktop_control(server, [], report)
        report.assert_called_once_with("DRAIN_FAILED")
        server.shutdown.assert_not_called()

    def test_desktop_start_binds_ephemeral_port_and_exits_after_quit_or_eof(self):
        script = Path(__file__).resolve().parents[1] / "dashboard/dashboard.py"
        for command in ("QUIT\n", ""):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as scratch:
                result = subprocess.run([sys.executable, "-B", str(script), "--desktop", "--port", "0",
                                         "--user-dir", scratch, "--observe", "18111"],
                                        input=command, capture_output=True, text=True, timeout=12)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stdout, r"^READY [1-9][0-9]+\s+$")


class HistoryTests(unittest.TestCase):
    def test_damaged_legacy_history_does_not_block_current_chats(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            history = History(folder)
            history.legacy.write_bytes(b"damaged SQLite database")
            chat_id = "f" * 32
            messages = [{"role": "user", "text": "Still usable"}]
            history.save(chat_id, "tiny", None, None, messages)
            self.assertEqual(history.read(chat_id)[0]["messages"], messages)
            self.assertEqual(history.legacy.read_bytes(), b"damaged SQLite database")

    def test_damaged_choices_recover_and_future_schema_is_preserved(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            data = UserData(folder)
            path = folder / "models.json"
            for raw in (b'{"selected":', b'{"schema":1,"recent":null}'):
                path.write_bytes(raw)
                choice = {"profile": "tiny", "path": "tiny.rad"}
                data.remember("models", choice)
                self.assertEqual(data.read()["models"]["recent"], [choice])
                backups = [p.read_bytes() for p in folder.glob("models.json.*.corrupt.bak")]
                self.assertIn(raw, backups)
            future = b'{"schema":2,"recent":[]}'
            path.write_bytes(future)
            with self.assertRaisesRegex(ValueError, "unsupported data schema"):
                data.remember("models", choice)
            self.assertEqual(path.read_bytes(), future)

    def test_reopen_delete_and_retention(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            history = History(folder)
            history.limit = 2
            messages = [{"id": "one", "role": "user", "text": "Saved title\nsecond line"}]
            ids = [f"{i:032x}" for i in range(4)]
            for item in ids[:2]:
                history.save(item, "tiny", "example", "goose-capsule", messages)
            # Age this chat independently from the capacity window.
            path = history.path(ids[0])
            store_json(path, {**history.record(path), "updated": 0})
            self.assertEqual(history.save(ids[2], "tiny", None, "capsule", messages), ids[:1])
            path = history.path(ids[1])
            record = history.record(path)
            store_json(path, {**record, "updated": record["updated"] - 1000})
            self.assertEqual(history.save(ids[3], "tiny", None, "capsule", messages), ids[1:2])
            reopened = History(folder)
            record, _ = reopened.read(ids[3])
            self.assertEqual((record["title"], record["messages"], record["locator"]),
                             ("Saved title", messages, {"store_id": ids[3], "session_id": "capsule"}))
            reopened.save(ids[3], "tiny", None, None, messages, events=[{"kind": "permission_decision"}])
            self.assertIsNone(reopened.read(ids[3])[0]["locator"])
            self.assertEqual(reopened.read(ids[3])[0]["events"], [{"kind": "permission_decision"}])
            reopened.delete(ids[3])
            self.assertIsNone(reopened.read(ids[3])[0])
            self.assertEqual([row["id"] for row in reopened.list()[0]], ids[2:3])
            with self.assertRaisesRegex(ValueError, "saved chat"):
                reopened.read("../outside")

    def test_preferences_migrate_and_back_up_old_data(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            preferences = folder / "preferences.json"
            original = b'{"view":"models","welcome_seen":true}'
            preferences.write_bytes(original)
            data = UserData(folder)
            self.assertEqual(data.read()["preferences"],
                             {"schema": 1, "view": "models", "welcome_seen": True, "welcome_hidden": False,
                              "theme": "dark", "model_scan": {}, "discover_hidden": False})
            self.assertEqual(preferences.with_suffix(".json.schema-0.bak").read_bytes(), original)
            self.assertFalse((folder / "contacts.json").exists())
            data.set_welcome_hidden(True)
            data.theme("light")
            UserData(folder).view("monitor")
            self.assertTrue(UserData(folder).read()["preferences"]["welcome_hidden"])
            self.assertEqual(UserData(folder).read()["preferences"]["theme"], "light")
            with self.assertRaisesRegex(ValueError, "hide the welcome screen"):
                data.set_welcome_hidden("false")
            UserData(folder).set_welcome_hidden(False)
            self.assertFalse(data.read()["preferences"]["welcome_hidden"])
            data.remember("workspaces", "test")
            data.remember("workspaces", "")
            self.assertEqual(data.read()["workspaces"], {"schema": 1, "selected": "", "recent": ["test"]})

    def test_navigation_view_writes_skip_repeats_and_stale_sequences(self):
        # Code review 0.4.4, finding 4: every hash change rewrote and flushed preferences.json, and
        # requests racing through the threaded companion could store an earlier view last.
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            data = UserData(folder)
            data.read()
            saved = lambda: json.loads((folder / "preferences.json").read_text(encoding="utf-8"))["view"]
            with patch("user_data.store_json", wraps=store_json) as stores:
                self.assertTrue(data.view("models", "a1", 1))
                self.assertFalse(data.view("models", "a1", 2), "the saved page is not rewritten")
                self.assertTrue(data.view("recipes", "a1", 4))
                self.assertFalse(data.view("chat", "a1", 3), "an older navigation arriving late is ignored")
                self.assertFalse(data.view("chat", "a1", 4), "a repeated sequence is ignored")
                self.assertTrue(data.view("chat", "b2", 1), "another page has its own sequence")
                self.assertTrue(data.view("models"), "requests without a sequence still work")
            self.assertEqual(stores.call_count, 4)
            self.assertEqual(saved(), "models")
            for client, sequence in (("a1", None), (None, 3), ("a/1", 5), ("a1", True), ("a1", -1),
                                     ("x" * 65, 9), (7, 9)):
                with self.subTest(client=client, sequence=sequence), \
                        self.assertRaisesRegex(ValueError, "Dashboard page"):
                    data.view("chat", client, sequence)
            self.assertEqual(saved(), "models")


class UpdateStatusTests(unittest.TestCase):
    def test_idle_reads_spawn_updater_only_when_cache_or_preferences_change(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            app = SimpleNamespace(user=root / "user", lock=threading.Lock(), refresh=Mock(), process=None, stage="idle")
            updates = Updates(app, root, True)
            updates.identity = {"kind": "package", "version": "0.4.2"}
            updates.read_offer = Mock(return_value={"kind": "flat", "automatic": True})
            for _ in range(4):
                updates.snapshot()
            updates.read_offer.assert_called_once_with("-DashboardStatus")
            updates.preferences({"channel": "prerelease", "automatic": False})
            for _ in range(4):
                updates.snapshot()
            self.assertEqual(updates.read_offer.call_count, 2)
            settings = json.loads(updates.settings_file.read_bytes())
            self.assertEqual(settings, {"schema": 1, "update_channel": "prerelease", "update_check": False})
            updates.cache_file.parent.mkdir(parents=True)
            updates.cache_file.write_text("{}", encoding="utf-8")
            updates.snapshot()
            self.assertEqual(updates.read_offer.call_count, 3)


class AdapterKindTests(unittest.TestCase):
    def test_integrated_graphics_is_never_a_card(self):
        gib = 1 << 30
        cases = [("AMD Radeon AI PRO R9700", 32 * gib, True, False),
                 ("AMD Radeon RX 9060 XT", 16 * gib, True, False),
                 ("AMD Radeon RX 7600M XT", 8 * gib, True, False),
                 # An APU whose firmware carve-out is exactly 2 GiB.
                 ("AMD Radeon(TM) Graphics", 2 * gib, True, True),
                 ("Some AMD adapter", 2 * gib, True, True),
                 ("Some AMD adapter", 512 << 20, True, True),
                 ("AMD Radeon 890M Graphics", 4 * gib, True, True),
                 ("AMD Radeon Vega 8", 4 * gib, True, True),
                 # Shared system memory only: no dedicated size recorded.
                 ("Some AMD adapter", None, True, True),
                 # The driver key couldn't be read: don't hide what may be a card.
                 ("AMD Radeon RX 9070", None, False, False)]
        for name, memory, known, integrated in cases:
            with self.subTest(name=name, memory=memory, known=known):
                self.assertIs(integrated_adapter(name, memory, known), integrated)

    def test_estimate_refuses_integrated_graphics(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        app = Dashboard(SimpleNamespace(desktop=True, user_dir=Path(scratch.name) / "user", state_dir=None,
                                        observe=None, engine_port=8001, port=1, exe=None, goose=None, model_dir=[]))
        igpu = {"bus": 33, "name": "AMD Radeon(TM) Graphics", "bytes": 2 << 30,
                "integrated": integrated_adapter("AMD Radeon(TM) Graphics", 2 << 30)}
        with patch("dashboard.windows_adapters", return_value=[igpu]), \
                self.assertRaisesRegex(ValueError, "discrete GPU"):
            app.run_estimate("tiny", None, "Built-in", Path("tiny.rad"), 33, None, None, "off", 0)


class MemoryEstimateTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.profile = root / "profiles/tiny.yaml"
        self.profile.parent.mkdir()
        self.model = root / "tiny.rad"
        self.model.write_bytes(b"RAD1")
        self.profile.write_text(f"models:\n  tiny:\n    model: {self.model.as_posix()}\n"
                                "    tp: 1\n    max-model-len: 32768\n    max-num-seqs: 8\n", encoding="utf-8")
        package = patch("dashboard.WIN", root)
        package.start()
        self.addCleanup(package.stop)
        self.app = Dashboard(SimpleNamespace(desktop=True, user_dir=root / "user", state_dir=root / "runs",
                                             observe=None, engine_port=8001, port=1, exe=None, goose=None,
                                             model_dir=[]))
        self.app.powershell = Mock(side_effect=lambda _path, args: args)
        self.app.benchmarks = Mock()
        self.app.benchmarks.active.return_value = False
        self.body = {"profile": "tiny", "generation": 0, "buses": "0x03", "drafting": "off",
                     "context": 16384, "parallel": 4}
        self.adapters = [{"bus": 3, "name": "fixture", "bytes": 32 << 30, "integrated": False}]
        self.rank = {"rank": 0, "bdf": "0000:03:00.0", "integrated": False,
                     "weights_pool_bytes": 2 << 30, "kv_budget_bytes": 3 << 30,
                     "arena_and_scratch_bytes": 128 << 20, "batch_and_tier_staging_bytes": 4 << 20,
                     "expert_prefetch_bytes": 0}

    def launcher(self, args, **kwargs):
        run = Path(args[args.index("-EstimateDir") + 1])
        self.assertEqual(args[args.index("-Model") + 1], str(self.model))
        self.assertEqual(args[args.index("-Bus") + 1], "3")
        self.assertEqual(args[args.index("-Draft") + 1], "off")
        self.assertFalse(set(args) & {"-Background", "-Fetch", "-Port", "-ApiKey"})
        config = Path(args[args.index("-Profile") + 1])
        self.assertEqual(config.parent, run)
        tuned = config.read_text(encoding="utf-8")
        self.assertIn("max-model-len: 16384", tuned)
        self.assertIn("max-num-seqs: 4", tuned)
        self.assertTrue(self.app.estimating)
        budget = {"version": 1, "max_model_len": 16384, "max_num_seqs": 4, "ranks": [self.rank]}
        plan = {"admitted": True, "world": 1, "shape": "one", "device_budgets": budget}
        (run / "plan.rank0.json").write_text(json.dumps(plan), encoding="utf-8")
        return Mock(**{"wait.return_value": 0})

    def run_with_fixture(self, launcher):
        with patch("dashboard.windows_adapters", return_value=self.adapters), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.Popen", side_effect=launcher) as popen:
            result = self.app.estimate(self.body)
            popen.assert_called_once()
            return result

    def test_real_launch_options_reach_one_private_plan_command(self):
        result = self.run_with_fixture(self.launcher)
        self.assertEqual(result["ranks"], [self.rank])
        self.assertEqual(result["generation"], 0)
        self.assertFalse(self.app.estimating)

    def test_replaced_file_and_wrong_runtime_bus_are_rejected(self):
        self.rank["bdf"] = "0000:09:00.0"
        with self.assertRaisesRegex(ValueError, "selected discrete PCI bus"):
            self.run_with_fixture(self.launcher)
        self.rank["bdf"] = "0000:03:00.0"

        def replace_file(*args, **kwargs):
            process = self.launcher(*args, **kwargs)
            self.model.write_bytes(b"RAD1 replacement")
            return process

        with self.assertRaisesRegex(ValueError, "model file.*changed"):
            self.run_with_fixture(replace_file)
        self.assertFalse(self.app.estimating)

    def test_refusals_do_not_start_a_process(self):
        with patch.object(self.app, "run_estimate") as run:
            for overrides, message in (
                ({"context": True}, "Context tokens"),
                ({"parallel": 0}, "Parallel requests"),
                ({"buses": ""}, "explicitly"),
                ({"buses": "3,9"}, "runs on 1 GPU"),
                ({"generation": 1}, "generation changed"),
                ({"confirmation": "download"}, "only local"),
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                    self.app.estimate({**self.body, **overrides})
            self.app.process = Mock(**{"running.return_value": True})
            with self.assertRaisesRegex(ValueError, "Stop the running model"):
                self.app.estimate(self.body)
            self.app.process = None
            self.app.benchmarks.active.return_value = True
            with self.assertRaisesRegex(ValueError, "BetterBench"):
                self.app.estimate(self.body)
            run.assert_not_called()

    def test_timeout_holds_the_operation_slot_until_the_launcher_exits(self):
        process = Mock(**{"wait.side_effect": subprocess.TimeoutExpired("estimate", 145),
                          "poll.return_value": None})
        with self.assertRaisesRegex(ValueError, "waiting for the driver"):
            self.run_with_fixture(lambda *_a, **_kw: process)
        with self.assertRaisesRegex(ValueError, "estimate to finish"):
            self.app.queue_benchmark({})
        with self.assertRaisesRegex(ValueError, "estimate to finish"):
            self.app.start({"profile": "tiny"})
        self.app.benchmarks.enqueue.assert_not_called()
        process.poll.return_value = 124
        with self.app.lock:
            self.assertFalse(self.app.estimate_running())


class LocalPathTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_archived_fetch_whatif_refuses_before_listing(self):
        win = Path(__file__).resolve().parents[1]
        env = dict(os.environ, BRILLIANCE_NO_UPDATE_CHECK="1", BRILLIANCE_SERVE_TEST_NO_START="1",
                   BRILLIANCE_SERVE_TEST_DEVICES="0:33:1,1:6:0,2:3:0,3:9:0,4:32:0", ROCR_VISIBLE_DEVICES="99",
                   HF_ENDPOINT="http://127.0.0.1:1", HF_TOKEN="")
        env.pop("HIP_VISIBLE_DEVICES", None)
        for name in ("gemma4-12b-1card", "gemma4-31b-1card"):
            with self.subTest(profile=name), tempfile.TemporaryDirectory() as store:
                result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                         "-File", win / "serve.ps1", name, "-Fetch", "-WhatIf", "-NoPrompt",
                                         "-ModelDir", store, "-Exe", sys.executable], env=env, capture_output=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                output = b" ".join((result.stdout + result.stderr).split())
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(b"Not downloadable: the source repository is archived. Use a local copy.", output)
                self.assertNotIn(b"serve: -Fetch: keptn/", output)
                self.assertEqual(list(Path(store).iterdir()), [])

    def test_download_sizes_sum_shared_files_once_and_report_unknown_sources(self):
        app = ReadinessTests().dashboard(False)
        sources = [
            {"repo": "org/tiny", "revision": "pinned", "file": "tiny.rad"},
            {"repo": "org/tiny", "revision": "pinned", "file": "SHA256SUMS"},
            {"repo": "org/extra", "revision": "pinned", "file": "draft.rad"},
            {"repo": "org/private", "revision": "pinned", "file": "template.jinja"},
        ]

        def listing(args, **_):
            name = args[-2]
            if name == "template.jinja":
                raise subprocess.CalledProcessError(3, args, stderr=b"fixture private listing failure")
            files = ([{"path": "tiny.rad.part-00", "bytes": 100}, {"path": "SHA256SUMS", "bytes": 7}]
                     if name == "tiny.rad" else [{"path": name, "bytes": 7 if name == "SHA256SUMS" else 50}])
            return SimpleNamespace(stdout=b"hfget-json: " + json.dumps({"files": files}).encode("ascii"))

        destination = Path("unused")
        with patch("dashboard.os.name", "nt"), patch.object(app, "powershell", side_effect=lambda _path, args: args), \
             patch("dashboard.subprocess.CREATE_NO_WINDOW", 0, create=True), \
             patch("dashboard.subprocess.run", side_effect=listing):
            sizes = app.download_sizes(sources, destination)
        self.assertEqual((sizes["known_bytes"], sizes["unknown_sources"]), (157, 1))
        self.assertEqual([file["bytes"] for file in sizes["files"]], [107, 7, 50, None])

    def test_builtin_model_downloads_are_pinned(self):
        win = Path(__file__).resolve().parents[1]
        explicit = {"minicpm5-2b-1card", "gemma4-12b-1card", "gemma4-31b-1card", "ltx-2.5-1card",
                    "qwen-image-1card", "qwen27-iq8r-1card", "qwen27-iq8r-2card", "qwen36-35b-2card"}
        with tempfile.TemporaryDirectory() as scratch:
            profiles = Catalog(win, Path(scratch)).profiles({})
            self.assertTrue(explicit <= profiles.keys(), explicit - profiles.keys())
            for name, profile in profiles.items():
                if profile.source != "Built-in":
                    continue
                with self.subTest(profile=name):
                    info = profile.info([], win)
                    models = [item for item in info["downloads"] if item["kind"] == "model"]
                    if name in explicit:
                        self.assertEqual(len(models), 1)
                        self.assertIsNone(info["generated_fetch"])
                        self.assertRegex(models[0]["revision"], r"^[0-9a-f]{40}$")
                        self.assertEqual(models[0]["file"], Path(info["entries"][0]["configured"]).name)
                    for model in models:
                        self.assertRegex(model["revision"], r"^[0-9a-f]{7,40}$")

    def test_recommendations_include_the_first_test_profile(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            file = root / "libexec/brilliance/recommended.json"
            file.parent.mkdir(parents=True)
            first = {"family": "MiniCPM5-2B", "profile": "minicpm5-2b-1card", "download_gib": 3.04}
            file.write_text(json.dumps({"recommended": [], "first_test": first}), encoding="utf-8")
            profile = root / "profiles" / "minicpm5-2b-1card.yaml"
            profile.parent.mkdir()
            profile.touch()
            catalog = Catalog(root, root / "user")
            self.assertEqual(catalog.recommendations(), {"minicpm5-2b-1card": first})
            self.assertEqual(catalog.profiles()["minicpm5-2b-1card"].title, "MiniCPM5-2B")

    def test_desktop_store_follows_install_and_explicit_config(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            version = root / "versions" / "test"
            version.mkdir(parents=True)
            (version / "MANIFEST.json").write_text("{}")
            user = user_dir(version)
            self.assertEqual(user, root / "user")
            user.mkdir()
            with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": "", "XDG_CACHE_HOME": "",
                                         "LOCALAPPDATA": str(root / "local")}):
                self.assertEqual(Catalog(version, user, desktop=True).download_root, str(user / "models"))
                self.assertEqual(Catalog(version, user).download_root, str(root / "local/radiance/hf"))
                (user / "settings.json").write_text(json.dumps({"model_dir": str(root / "configured")}))
                self.assertEqual(Catalog(version, user, desktop=True).download_root, str(root / "configured"))
                with patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "shared")}):
                    self.assertEqual(Catalog(version, user, desktop=True).download_root, str(root / "shared"))

    def test_download_review_time_and_package_folder(self):
        # The review's download time at common home speeds, from the fetcher's sizes or else the catalog's
        # estimate for the model file.
        self.assertEqual(download_time(int(76.1 * 1024 ** 3)), "about 1.8 h at 100 Mbit/s, about 11 min at 1 Gbit/s")
        self.assertEqual(download_time(int(3.04 * 1024 ** 3)), "about 4 min at 100 Mbit/s, about 1 min at 1 Gbit/s")
        self.assertEqual(download_time(int(257.85 * 1024 ** 3)), "about 6.2 h at 100 Mbit/s, about 37 min at 1 Gbit/s")
        self.assertEqual(download_time(1000 * 1024 ** 3), "about 24 h at 100 Mbit/s, about 2.4 h at 1 Gbit/s")
        for unknown in (None, 0, -1, 1.5):
            self.assertIsNone(download_time(unknown))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            package = root / "Brilliance"
            user = package / "user"
            (package / "profiles").mkdir(parents=True)
            (package / "profiles/tiny.yaml").write_text(
                "# brilliance-fetch: org/tiny 0123456789abcdef0123456789abcdef01234567 tiny.rad\nmodels:\n  tiny:\n"
                "    model: not-present/tiny.rad\n", encoding="utf-8")
            (package / "libexec/brilliance").mkdir(parents=True)
            (package / "libexec/brilliance/recommended.json").write_text(json.dumps(
                {"recommended": [{"profile": "tiny", "family": "Tiny", "download_gib": 76.1}]}), encoding="utf-8")
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            env = {"BRILLIANCE_HF_CACHE": "", "LOCALAPPDATA": str(root / "local"), "XDG_CACHE_HOME": ""}
            with patch("dashboard.WIN", package), patch.dict(os.environ, env):
                app = Dashboard(opts)
                options = app.launch_options({"profile": "tiny"})
                # The desktop default, user/models, is inside the portable folder: the review says deleting
                # that folder deletes the models. Another folder is not.
                review = app.review_download(options)
                self.assertEqual(Path(review["destination"]), user / "models")
                self.assertTrue(review["inside_package"])
                self.assertNotIn("download_time", review)
                self.assertTrue(app.review_download(options, str(package / "models"))["inside_package"])
                if os.name == "nt":  # Windows compares folder names without case
                    self.assertTrue(app.review_download(options, str(package).upper() + "\\Models")["inside_package"])
                self.assertFalse(app.review_download(options, str(root / "store"))["inside_package"])
                self.assertFalse(app.review_download(options, str(root / "Brilliance-models"))["inside_package"])
                known = {"files": [{**f, "bytes": int(76.1 * 1024 ** 3)} for f in review["files"]],
                         "known_bytes": int(76.1 * 1024 ** 3), "unknown_sources": 0}
                with patch.object(app, "download_sizes", return_value=known):
                    sized = app.review_download(options, resolve_sizes=True)
                self.assertEqual(sized["download_time"], "about 1.8 h at 100 Mbit/s, about 11 min at 1 Gbit/s")
                # The Hub did not answer: the catalog's 76.1 GiB for the model file gives the same time.
                unanswered = {"files": [{**f, "bytes": None} for f in review["files"]],
                              "known_bytes": 0, "unknown_sources": 1}
                with patch.object(app, "download_sizes", return_value=unanswered):
                    estimated = app.review_download(options, resolve_sizes=True)
                self.assertEqual(estimated["download_time"], sized["download_time"])
            # The page shows both: the folder note under the folder field, the time under the size.
            page = (Path(__file__).resolve().parents[1] / "dashboard/index.html").read_text(encoding="utf-8")
            script = (Path(__file__).resolve().parents[1] / "dashboard/dashboard.js").read_text(encoding="utf-8")
            self.assertLess(page.index('id="download-destination"'), page.index('id="download-package"'))
            self.assertIn("Deleting the Brilliance folder deletes these models.", page)
            self.assertLess(page.index('id="download-size"'), page.index('id="download-time"'))
            self.assertIn('$("download-package").hidden = !review.inside_package;', script)
            self.assertIn("Download time: ${review.download_time}.", script)

    def test_download_review_and_detected_model_launch(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/tiny.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text("# brilliance-fetch: org/tiny main tiny.rad\nmodels:\n  tiny:\n"
                               "    model: not-present/tiny.rad\n", encoding="utf-8")
            model = user / "models/org/tiny/tiny.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "tiny"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": str(root / "configured")}):
                app = Dashboard(opts)
                options = app.launch_options(body)
                self.assertEqual(Path(options[3]["entries"][0]["detected"]), model)
                original = app.review_download(options)
                chosen = str(root / "new destination")
                changed = app.review_download(options, chosen)
                self.assertEqual(changed["destination"], chosen)
                self.assertGreater(changed["free_bytes"], 0)
                with self.assertRaisesRegex(ValueError, "details changed"):
                    app.start({**body, "download_dir": chosen, "confirmation": original["confirmation"]})
                self.assertFalse(Path(chosen).exists())
                with patch.object(app, "launch") as launcher:
                    app.start(body)
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model)
                # Simulate the fetcher's completion signal without a network transfer.
                download = Dashboard(opts)
                proof = download.review_download(download.launch_options(body), chosen)["confirmation"]
                finished = threading.Event()
                with patch.object(download, "launch", side_effect=lambda *_: finished.wait(5)) as launcher:
                    download.start({**body, "download_dir": chosen, "confirmation": proof})
                    self.assertEqual(download.stage, "downloading")
                    self.assertTrue(download.download_pending())
                    self.assertTrue(download.status()["download"]["can_cancel"])
                    closer = threading.Thread(target=download.shutdown)
                    closer.start()
                    try:
                        closer.join(0.1)
                        self.assertTrue(closer.is_alive())
                        self.assertTrue(download.download.gate.is_file())
                        self.assertTrue(download.status()["download"]["cancelling"])
                    finally:
                        finished.set()
                        closer.join(3)
                    self.assertFalse(closer.is_alive())
                    args = launcher.call_args.args[0]
                    self.assertEqual(args[args.index("-ModelDir") + 1], chosen)
                with patch("updates.subprocess.run") as run:
                    app.updates.invoke(root / "unused.ps1", [])
                    env = run.call_args.kwargs["env"]
                    self.assertTrue(Path(env["LOCALAPPDATA"]).is_relative_to(user))
                    self.assertTrue(Path(env["TEMP"]).is_dir())
                    self.assertEqual(Path(env["AMD_COMGR_CACHE_DIR"]), user / "cache/comgr")
                    self.assertEqual(Path(env["PSModuleAnalysisCachePath"]), user / "cache/powershell-module-analysis")
                    self.assertEqual(env.get("USERPROFILE"), os.environ.get("USERPROFILE"))

    def test_a_missing_looper_adapter_is_reviewed_alone_and_found_by_its_repository(self):
        """plugload-2612: a Looper profile whose model is here and whose adapter is not offers the adapter's
        download alone (serve.ps1 -Model with -Fetch), and an adapter in the model folder needs nothing."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/loop.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                "# brilliance-fetch: org/base main base.rad\nmodels:\n  base:\n    model: C:/brl-no-such-root/hf/org/base/base.rad\n"
                "    tp: 1\n    plugin-options:\n      qwen4exp_fp8:\n        looper-mode: hc-cascade\n"
                "        looper-adapter: C:/brl-no-such-root/hf/ad/apt/a.safetensors\n"
                "        # brilliance-fetch-adapter: ad/apt 0123abc a.safetensors\n", encoding="utf-8")
            model = user / "models/org/base/base.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "loop"}
            env = {"BRILLIANCE_HF_CACHE": "", "RADIANCE_HOME": str(root / "elsewhere"), "RADIANCE_KERNELS": "libref"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, env):
                app = Dashboard(opts)
                options = app.launch_options(body)
                info = options[3]
                self.assertEqual(Path(info["entries"][0]["detected"]), model)
                self.assertEqual([d["file"] for d in info["downloads"]], ["base.rad", "a.safetensors", "a.json"])
                self.assertEqual([d["file"] for d in info["missing_companions"]], ["a.safetensors", "a.json"])
                review = app.review_download(options)
                self.assertTrue(review["companions_only"])
                self.assertIsNone(review["model_gib"])
                self.assertEqual([f["file"] for f in review["files"]], ["a.safetensors", "a.json"])
                with patch.object(app, "launch") as launcher:
                    app.start({**body, "confirmation": review["confirmation"]})
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model.resolve())
                # The app serves its own plugins: a RADIANCE_HOME or RADIANCE_KERNELS left in the
                # environment is not passed to serve.ps1.
                child = app.child_environment()
                self.assertNotIn("RADIANCE_HOME", child)
                self.assertNotIn("RADIANCE_KERNELS", child)
                # The adapter in the model folder, by its repository, with its .json: nothing to offer.
                adapter = user / "models/ad/apt/a.safetensors"
                adapter.parent.mkdir(parents=True)
                adapter.touch()
                self.assertEqual(len(app.launch_options(body)[3]["missing_companions"]), 2)  # no .json yet
                adapter.with_suffix(".json").write_text("{}")
                self.assertEqual(app.launch_options(body)[3]["missing_companions"], [])

    def test_a_missing_template_or_drafter_is_reviewed_alone(self):
        """plugload-2612: a model that is here but whose chat template is not (a profile written for
        D:\\models\\hf) offers the template's download alone; one beside the model needs nothing. A missing
        drafter is offered the same way unless drafting is off, and a complete fetch of it in the store counts."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            user = root / "user"
            package = root / "package"
            profile = package / "profiles/tmpl.yaml"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                "# brilliance-fetch: org/base main base.rad\nmodels:\n  base:\n    model: C:/brl-no-such-root/hf/org/base/base.rad\n"
                "    tp: 1\n    override-chat-template: C:/brl-no-such-root/hf/org/base/t.jinja\n"
                "    # brilliance-fetch-template: org/base main t.jinja\n"
                "    draft-model: C:/brl-no-such-root/hf/org/eagle/d.rad\n"
                "    # brilliance-fetch-draft: org/eagle main d.rad\n", encoding="utf-8")
            model = user / "models/org/base/base.rad"
            model.parent.mkdir(parents=True)
            model.touch()
            opts = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard",
                                   observe=None, engine_port=0, port=1, exe=None, goose=None, model_dir=[])
            body = {"profile": "tmpl"}
            with patch("dashboard.WIN", package), patch.dict(os.environ, {"BRILLIANCE_HF_CACHE": ""}):
                app = Dashboard(opts)
                options = app.launch_options(body)
                info = options[3]
                self.assertEqual(Path(info["entries"][0]["detected"]), model)
                self.assertNotIn("_companions", info)
                self.assertEqual(sorted(d["file"] for d in info["missing_companions"]), ["d.rad", "t.jinja"])
                review = app.review_download(options)
                self.assertTrue(review["companions_only"])
                self.assertEqual(sorted(f["file"] for f in review["files"]), ["d.rad", "t.jinja"])
                with patch.object(app, "launch") as launcher:
                    app.start({**body, "confirmation": review["confirmation"]})
                    app.worker.join()
                    args = launcher.call_args.args[0]
                    self.assertIn("-Fetch", args)
                    self.assertEqual(Path(args[args.index("-Model") + 1]), model.resolve())
                # With drafting off the drafter is not needed: the template alone.
                off = app.launch_options({**body, "drafting": "off"})
                self.assertEqual([f["file"] for f in app.review_download(off)["files"]], ["t.jinja"])
                # The template beside the model (a fetched repository brings it there): only the drafter.
                (model.parent / "t.jinja").write_text("{{ messages }}")
                self.assertEqual([d["file"] for d in app.launch_options(body)[3]["missing_companions"]], ["d.rad"])
                off = app.launch_options({**body, "drafting": "off"})
                self.assertFalse(app.review_download(off)["companions_only"])
                # The drafter in the store without its manifest is not a complete fetch; with it, nothing is missing.
                drafter = user / "models/org/eagle/d.rad"
                drafter.parent.mkdir(parents=True)
                drafter.touch()
                self.assertEqual([d["file"] for d in app.launch_options(body)[3]["missing_companions"]], ["d.rad"])
                (drafter.parent / ".hfget-manifest-d.rad").write_text("{}")
                self.assertEqual(app.launch_options(body)[3]["missing_companions"], [])

    def test_manifest_rejects_license_filename_and_private_build_path(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from package_audit import Report, check_manifest
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "MANIFEST.json"
            manifest = {"brilliance": "0.4.2", "source_commit": "f" * 40, "source_dirty": False,
                        "files": {}, "package": "LICENSE.txt", "build_tree": scratch}
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = Report()
            check_manifest(scratch, report)
            self.assertEqual(len(report.errors), 2)
            del manifest["build_tree"]
            manifest["package"] = "Brilliance-0.4.2-fffffff-win64"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = Report()
            check_manifest(scratch, report)
            self.assertEqual(report.errors, [])

    def test_only_existing_files_and_folders_pass(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model.rad"
            with self.assertRaisesRegex(ValueError, "existing local .rad file"):
                model_file(str(model))
            model.touch()
            self.assertEqual(model_file(str(model)), model.resolve())
            self.assertEqual(working_folder(str(root)), root.resolve())
            with self.assertRaisesRegex(ValueError, "existing local working folder"):
                working_folder(str(model))


if __name__ == "__main__":
    unittest.main()
