"""Run the Brilliance Dashboard on Windows loopback."""

import argparse
import ctypes
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from attachments import GooseError, media_urls
from benchmarks import Benchmarks
from catalog import Catalog, browse, download_info, local_path, windows_adapters
from discover import Discovery, best_profile, shipped_plugins, profile_fit
from load_failures import explain as explain_failure
from goose_chat import GooseChat, goose_command
from goose_composer import register_composer
from goose_context import register as register_goose_context
from goose_models import LOCAL_PROVIDER, PROVIDER_COMPLETIONS, PROVIDER_ROOT, ModelRoutes, Selection, validate_transition
from goose_tools import register as register_goose_tools
from goose_conversation import register as register_goose_conversation
from goose_extensions import AGENT_MODE, CHAT_MODE
from goose_recipes import register_recipes
from goose_recipe_runs import register_recipe_runs
from goose_schedules import register_schedules
from goose_runtime_contract import EngineReadiness, SchedulerPaths, SchedulerRuntime
from goose_scheduler_relay import SCHEDULER_RADIANCE_PATH, SchedulerRadianceRelay
from goose_scheduler_runtime import GooseSchedulerRuntime, bundled_goose_cli
from history import History
from goose_history import register as register_chat_history
from model_scan import ModelScan
from updates import Updates
from user_data import UserData


HERE = Path(__file__).resolve().parent
WIN = HERE.parent
LOOPBACK = "127.0.0.1"
KEY_NAME = "BRILLIANCE_DASHBOARD_ENGINE_KEY"
ASSETS = {"/": ("index.html", "text/html"), "/dashboard.css": ("dashboard.css", "text/css"),
          "/dashboard.js": ("dashboard.js", "text/javascript"),
          "/goose.js": ("goose.js", "text/javascript"), "/updates.js": ("updates.js", "text/javascript"),
          "/benchmarks.js": ("benchmarks.js", "text/javascript"), "/markdown.js": ("markdown.js", "text/javascript"),
          "/discover.js": ("discover.js", "text/javascript"), "/discover.css": ("discover.css", "text/css"),
          "/glossary.js": ("glossary.js", "text/javascript")}
MAX_BODY = 1024 * 1024
MAX_PROMPT_BODY = 7 * MAX_BODY
# After stop-server.ps1's own wait (120 s) the engine may still be draining: the app keeps waiting, with no
# second Ctrl-Break. On close, an engine already stopping gets STOP_WAIT_S more before the close gives up.
STILL_STOPPING = "The engine is finishing its work and freeing the cards."
STOP_WAIT_S = 120
STOP_POLL_S = 1
WELCOME_DOCUMENTS = {
    "/api/readme": ("README.txt", "app/README.txt"),
    "/api/guide/agent": ("docs/AGENT-INSTRUCTIONS.md", "AGENT-INSTRUCTIONS.md"),
    "/api/guide/server": ("docs/SERVER.md", "SERVER.md"),
    "/api/guide/dashboard": ("docs/DASHBOARD.md", "DASHBOARD.md"),
    "/api/guide/support": ("docs/SUPPORT.md", "SUPPORT.md"),
    "/api/guide/preview": ("docs/PREVIEW.md", "PREVIEW.md"),
    "/api/guide/memory": ("docs/MEMORY.md", "MEMORY.md"),
    "/api/guide/reference": ("docs/REFERENCE.md", "../REFERENCE.md"),
    "/api/guide/service": ("docs/SERVICE.md", "SERVICE.md"),
    "/api/guide/support-uploads": ("docs/SUPPORT-UPLOADS.md", "SUPPORT-UPLOADS.md"),
    "/api/guide/terms-of-use": ("docs/TERMS-OF-USE.md", "TERMS-OF-USE.md"),
}


def welcome_document(route):
    packaged, source = WELCOME_DOCUMENTS[route]
    file = WIN / packaged
    return file if file.is_file() else WIN / source


def user_dir(win):
    if win.name in ("current", "current.old") and (win.parent / "versions").is_dir():
        return win.parent / "user"
    if win.parent.name == "versions" and (win / "MANIFEST.json").is_file():
        return win.parent.parent / "user"
    return win / "user"


def portable_root(win):
    """The folder a user deletes to remove this Brilliance package: the one holding its user/ folder."""
    return user_dir(win).parent


def inside_folder(path, folder):
    """Whether `path` is `folder` or below it (case and separators as Windows compares them)."""
    try:
        child = os.path.normcase(os.path.abspath(path))
        parent = os.path.normcase(os.path.abspath(folder))
        return os.path.commonpath([child, parent]) == parent
    except (OSError, ValueError):
        return False


DOWNLOAD_SPEEDS = ((100_000_000, "100 Mbit/s"), (1_000_000_000, "1 Gbit/s"))


def download_time(size):
    """How long `size` bytes take at common home connection speeds, as review text; None when unknown."""
    if not isinstance(size, int) or size <= 0:
        return None
    parts = []
    for bits_per_second, label in DOWNLOAD_SPEEDS:
        minutes = size * 8 / bits_per_second / 60
        if minutes < 60:
            amount = f"{max(1, round(minutes))} min"
        else:
            hours = minutes / 60
            amount = f"{hours:.1f} h" if hours < 10 else f"{round(hours)} h"
        parts.append(f"about {amount} at {label}")
    return ", ".join(parts)


def integer(value, label, maximum):
    if value is None:
        return None
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{label} must be between 1 and {maximum:,}.")
    return value


def model_file(raw):
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("Enter a local .rad model path.")
    path = local_path(raw.strip())
    if path.suffix.lower() != ".rad" or not path.is_file():
        raise ValueError("Select an existing local .rad file.")
    return path


def check_engine_port(requested_port):
    with socket.socket() as probe:
        try:
            probe.bind((LOOPBACK, requested_port))
        except OSError as error:
            raise ValueError(f"Engine port {requested_port} is unavailable. "
                             "Choose another Engine port in Advanced load settings, then try again.") from error


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def plan_budget(run, returncode, bus, context, parallel):
    if returncode == 124:
        raise ValueError("The GPU memory estimate timed out while planning.")
    path = run / "plan.rank0.json"
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        plan = None
    if returncode or not isinstance(plan, dict) or plan.get("admitted") is not True:
        reason = plan.get("refusal") if isinstance(plan, dict) else None
        # A refusal before placement, such as malformed YAML, can precede the figures file.
        log_error = re.search(r"(?m)^E(?:\[[^\]\r\n]*\])? +([^\r\n]+)", tail(run / "plan.stderr.log"))
        launcher_error = re.search(r"(?m)^([^\r\n]+)\r?\nAt .+:\d+ char:\d+",
                                   tail(run / "launcher.log"))
        detail = next((m[1] for m in (log_error, launcher_error) if m), reason)
        raise ValueError(f"GPU memory estimate refused. {detail or 'See the estimate logs in ' + str(run)}")
    budget = plan.get("device_budgets")
    if (plan.get("shape") != "one" or type(plan.get("world")) is not int or plan["world"] != 1
            or not isinstance(budget, dict)
            or type(budget.get("version")) is not int or budget["version"] != 1):
        raise ValueError("The server did not report supported GPU memory budgets.")
    ranks = budget.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != 1 or not isinstance(ranks[0], dict):
        raise ValueError("The server did not report a one-card GPU memory budget.")
    rank = ranks[0]
    bdf = rank.get("bdf")
    address = re.fullmatch(r"(?:[a-f0-9]{4}:)?([a-f0-9]{2}):[a-f0-9]{2}\.[0-7]", bdf or "", re.I) if isinstance(bdf, str) else None
    if (type(rank.get("rank")) is not int or rank["rank"] != 0 or rank.get("integrated") is not False or not address
            or int(address[1], 16) != bus):
        raise ValueError("The server did not plan on the selected discrete PCI bus.")
    for key, expected in (("max_model_len", context), ("max_num_seqs", parallel)):
        value = budget.get(key)
        if type(value) is not int or value <= 0 or expected is not None and value != expected:
            raise ValueError("The server reported different context or parallel settings for this plan.")
    for key in ("weights_pool_bytes", "kv_budget_bytes", "arena_and_scratch_bytes",
                "batch_and_tier_staging_bytes", "expert_prefetch_bytes"):
        if type(rank.get(key)) is not int or not 0 <= rank[key] < 2**53:
            raise ValueError("The server returned incomplete GPU memory budgets.")
    return budget


def working_folder(raw):
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("Enter an absolute path to a local working folder.")
    folder = local_path(raw.strip())
    if not folder.is_dir():
        raise ValueError("Select an existing local working folder.")
    return folder


def get_buses(raw):
    if not isinstance(raw, str):
        raise ValueError("PCI buses must be comma-separated numbers.")
    if not raw.strip():
        return ""
    buses = [s.strip() for s in raw.split(",")]
    if any(not re.fullmatch(r"(?:[0-9]{1,3}|0x[0-9a-fA-F]{1,2})", s) for s in buses):
        raise ValueError("Enter comma-separated PCI bus numbers, such as 3,9.")
    numbers = [int(s, 16 if s.startswith("0x") else 10) for s in buses]
    if any(n > 255 for n in numbers) or len(numbers) != len(set(numbers)):
        raise ValueError("Use distinct PCI buses between 0 and 255.")
    return ",".join(map(str, numbers))


def build_id(identity):
    """This build's identity for the first-start note: version and source commit, or "" when unknown."""
    version, commit = (identity or {}).get("version"), (identity or {}).get("commit")
    return f"{version}+{commit}" if isinstance(version, str) and version and isinstance(commit, str) and commit else ""


def client_api_key(user, source):
    """Resolve a user-managed reference without sending its value to the renderer."""
    if not source:
        try:
            settings = json.loads((user / "settings.json").read_text(encoding="utf-8-sig"))
            source = settings.get("api_key") if isinstance(settings, dict) else ""
        except FileNotFoundError:
            source = ""
        except (OSError, ValueError) as error:
            raise ValueError("The Brilliance settings could not be read. Enter a key reference for this load.") from error
    if isinstance(source, str) and re.fullmatch(r"env:[A-Za-z_][A-Za-z0-9_]*", source):
        name = source[4:]
        key = "" if name.upper().startswith("BRILLIANCE_DASHBOARD_") else os.environ.get(name, "")
    elif isinstance(source, str) and source.startswith("file:"):
        try:
            path = local_path(source[5:], user)
            with path.open("rb") as stream:
                raw = stream.read(4102)
            key = raw.decode("utf-8-sig").removesuffix("\n").removesuffix("\r")
        except (OSError, ValueError) as error:
            raise ValueError("The local API key file could not be read.") from error
    else:
        raise ValueError("API mode needs a user-managed key. Enter env:VARIABLE or file:PATH, or set api_key in Brilliance settings.")
    if not re.fullmatch(r"[!-~]{1,4096}", key):
        raise ValueError("The API key must be a single nonempty line of printable ASCII without spaces.")
    return key


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                *[(name, ctypes.c_uint64) for name in (
                    "total", "available", "page_total", "page_available",
                    "virtual_total", "virtual_available", "extended")]]


def host_memory():
    if os.name == "nt":
        memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return {"total": memory.total, "available": memory.available}
    return None


LOAD_PHASES = ("preparing", "reading", "starting")


def load_state(value):
    """The engine's load_progress for one model ({phase, read_bytes, total_bytes}), checked."""
    if not isinstance(value, dict) or value.get("phase") not in LOAD_PHASES:
        return None
    state = {"phase": value["phase"]}
    read, total = value.get("read_bytes"), value.get("total_bytes")
    if type(read) is int and type(total) is int and 0 <= read <= total and total > 0:
        state.update(read_bytes=read, total_bytes=total)
    return state


class EngineProcess:
    """Hold the Windows process object so status checks survive PID reuse."""

    def __init__(self, pid):
        self.pid = pid
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.restype = ctypes.c_void_p
        self.kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        self.handle = self.kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not self.handle:
            raise OSError("The server exited during startup. See the server log.")

    def running(self):
        return self.kernel.WaitForSingleObject(self.handle, 0) == 258  # WAIT_TIMEOUT

    def close(self):
        self.kernel.CloseHandle(self.handle)


class DownloadRun:
    def __init__(self, folder):
        self.progress = folder / "download.json"
        self.gate = folder / "download-ready"
        self.cancelled = False

    def can_cancel(self):
        return not self.gate.exists()

    def cancel(self):
        if self.cancelled:
            return True
        try:
            self.gate.touch(exist_ok=False)
        except FileExistsError:
            return False
        self.cancelled = True
        return True

    def snapshot(self):
        state = {"phase": "preparing", "bytes": 0, "total": 0, "rate": 0, "eta": None}
        try:
            saved = json.loads(self.progress.read_bytes())
            if isinstance(saved, dict):
                state.update(saved)
        except (OSError, ValueError):
            pass
        state["can_cancel"] = self.can_cancel()
        state["cancelling"] = self.cancelled
        return state


class CompletionMetrics:
    """Read only the usage and timings already sent by Radiance."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = bytearray()
        self.discarding = False
        self.latest = None

    def feed(self, chunk):
        if self.discarding and b"\n" in chunk:
            self.discarding = False
            chunk = chunk.split(b"\n", 1)[1]
        if self.discarding:
            return
        self.buffer.extend(chunk)
        if self.stream and b"\n" in self.buffer:
            lines = self.buffer.split(b"\n")
            self.buffer = lines.pop()
            for line in lines:
                if line.startswith(b"data:"):
                    self.read(line[5:])
        if len(self.buffer) > MAX_BODY:
            self.buffer.clear()
            self.discarding = True

    def read(self, body):
        if b'"usage"' not in body:
            return
        try:
            data = json.loads(body)
            usage = data.get("usage")
            if not isinstance(usage, dict):
                return
            timings = data.get("timings") or {}
            metrics = {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens"),
                       "decode": timings.get("predicted_per_second")}
            self.latest = {key: value for key, value in metrics.items()
                           if type(value) in (int, float) and 0 <= value < 1_000_000_000}
        except (UnicodeError, ValueError, AttributeError):
            pass


def verified_full_goose_cli():
    try:
        from goose_scheduler_runtime import bundled_goose_cli
    except ModuleNotFoundError as error:
        if error.name == "goose_scheduler_runtime":
            return None
        raise
    return bundled_goose_cli(WIN)


class Dashboard:
    def __init__(self, options):
        self.user = getattr(options, "user_dir", None) or user_dir(WIN)
        self.desktop = getattr(options, "desktop", False)
        packaged = WIN / "bin/radiance.exe"
        engine = options.exe or (packaged if packaged.is_file() else WIN.parent / "build-win/hip/bin/radiance.exe")
        self.catalog = Catalog(WIN, self.user, options.model_dir, desktop=self.desktop, exe=engine)
        self.root = options.state_dir
        self.exe = options.exe
        self.engine_port = options.observe or options.engine_port
        self.observe = options.observe is not None
        self.key = os.environ.get(KEY_NAME, "") if self.observe else ""
        self.api_enabled = False
        self.review_key = secrets.token_bytes(32)
        self.lock = threading.Lock()
        self.lifecycle = threading.Lock()
        self.tray_results = {}
        self.process = None
        self.estimating = False
        self.lingering_estimate = None
        self.worker = None
        self.download = None
        self.adapters = None
        self.stage = "observing" if self.observe else "idle"
        self.message = ""
        # The engine generation that has been ready at least once, and when the current launch began.
        self.ready_generation = None
        self.launch_started = None
        # A stop: when it began, the engine the one Ctrl-Break went to, and whether stop-server.ps1 gave up
        # waiting (exit 3) while the engine still drains. A second Ctrl-Break would end the engine at once
        # (the default console handler), so none is ever sent to that engine.
        self.stop_started = None
        self.break_sent = None
        self.stop_waiting = False
        # The first load of this build on this PC (Windows security checks the new files; slow once).
        self.first_build_start = False
        self.profile_name = ""
        self.profile_model = ""
        self.profile_title = ""
        self.requested_buses = []
        self.logs = None
        self.closing = False
        self.generation = 0
        chat_data = self.user / "dashboard"
        self.data = UserData(chat_data)
        self.model_scan = ModelScan(self.data, self.catalog.roots)
        self.discovery = Discovery(chat_data)
        self.catalog.model_scan = self.model_scan
        self.chat = GooseChat(goose_command(options.goose, WIN / "tools/goose"),
                              chat_data / "goose", f"http://{LOOPBACK}:{options.port}", History(chat_data),
                              full_cli=verified_full_goose_cli)
        self.scheduler_paths = SchedulerPaths(chat_data / "goose" / "scheduler",
                                              chat_data / "goose" / "scheduler-workspace",
                                              chat_data / "goose" / "scheduler-owner.lock")
        self.scheduler: SchedulerRuntime | None = None
        self.scheduler_relay = None
        self.feature_routes = {}
        self.assets = ASSETS.copy()
        register_composer(self, lambda: working_folder(self.data.read()["workspaces"]["selected"]), MAX_PROMPT_BODY)
        register_goose_context(self)
        register_goose_tools(self)
        register_goose_conversation(self)
        register_recipes(self)
        register_chat_history(self)
        self.register_feature_asset("goose_settings_forms.js")
        self.register_feature_asset("goose_settings_forms.css")
        self.register_feature_route("GET", "/api/goose/extensions", self.chat_extensions)
        self.register_feature_route("POST", "/api/goose/extensions", self.chat_extensions)
        self.register_feature_route("GET", "/api/goose/custom-providers", self.custom_providers)
        self.model_routes = ModelRoutes(self)
        register_recipe_runs(self, working_folder)
        register_schedules(self)
        self.updates = Updates(self, WIN, getattr(options, "desktop", False))
        self.benchmarks = Benchmarks(self, WIN)

    def chat_extensions(self, query, body):
        if self.closing:
            raise ValueError("Brilliance is closing.")
        return self.chat.extension_action(body.get("session") if body else query.get("session", [None])[0],
                                          body or None)

    def custom_providers(self, query, _body):
        provider_id = query.get("id", [None])[0]
        template_id = query.get("template", [None])[0]
        providers = self.chat.settings.custom_providers
        with self.chat.settings.client() as acp:
            if provider_id is not None:
                return providers.public(acp, provider_id)
            if template_id is not None:
                return providers.template(acp, template_id)
            return {"templates": providers.catalog(acp)}

    def update_goose_settings(self, body, workspace):
        action = body.get("action")
        with self.chat.lock:
            active = self.chat.current
            using_provider = (active and isinstance(body.get("id"), str) and active.provider == body["id"])
        if action == "custom-provider-remove" and using_provider:
            raise ValueError("Switch providers or close the current chat before removing this provider.")
        if action == "custom-provider-save" and using_provider:
            def save_and_refresh(session):
                self.chat.settings.update(body, workspace)
                session.refresh_provider_registry(force=True)
            self.chat.idle(save_and_refresh, chat_id=active.id)
        else:
            self.chat.settings.update(body, workspace)

    def register_goose_runtime(self, runtime):
        # Register during companion startup, before the HTTP loop is accepting work.
        if self.scheduler is not None or self.closing:
            raise ValueError("A Goose scheduler is already registered or Brilliance is closing.")
        self.scheduler = runtime
        runtime.start()

    def register_feature_route(self, method, path, handler, *, body_limit=MAX_BODY):
        """Register exact paths under the shared loopback request checks."""
        key = (method, path)
        if (method not in ("GET", "POST") or not re.fullmatch(r"/api/goose/[a-z][a-z0-9/-]{0,100}", path)
                or path in ("/api/goose/defaults", "/api/goose/settings") or key in self.feature_routes):
            raise ValueError("Invalid or duplicate Sandbox feature route.")
        self.feature_routes[key] = handler, body_limit

    def register_feature_asset(self, name):
        if not re.fullmatch(r"goose_[a-z][a-z0-9_]*\.(js|css)", name) or "/" + name in self.assets:
            raise ValueError("Invalid or duplicate Sandbox asset.")
        media = "text/javascript" if name.endswith(".js") else "text/css"
        self.assets["/" + name] = name, media

    def scheduler_engine_readiness(self, model):
        # A scheduler can only send inference to a resident model in this generation.
        with self.lock:
            self.refresh()
            generation, key, port = self.generation, self.key, self.engine_port
            running = not self.closing and (self.observe or self.process is not None) and self.stage != "stopping"
        cards = None
        if running:
            try:
                cards = self.model_cards(self.read_engine("/v1/models", key, port))
            except (ValueError, PermissionError):
                pass
        with self.lock:
            ready = generation == self.generation and not self.closing and model in self.available_ids(cards)
            return EngineReadiness(self.generation, model, ready)

    def start_scheduler(self, port):
        disabled = None if self.desktop and not self.observe else "Schedules require the packaged Brilliance Desktop app."
        cli = bundled_goose_cli(WIN) if disabled is None else None
        relay = self.scheduler_relay = SchedulerRadianceRelay(self, port) if cli else None
        runtime = GooseSchedulerRuntime(cli, self.scheduler_paths, relay=relay, disabled=disabled)
        self.register_feature_route("GET", "/api/goose/scheduler-runtime", lambda _query, _body: runtime.snapshot())
        self.register_goose_runtime(runtime)

    def advance_engine_generation(self):
        self.generation += 1
        if self.scheduler_relay:
            self.scheduler_relay.invalidate()

    def set_tray(self, enabled):
        token = secrets.token_hex(8)
        result = Future()
        with self.lock:
            self.tray_results[token] = result
        try:
            desktop_report(f"TRAY {int(enabled)} {token}")
            return result.result(timeout=5)
        finally:
            with self.lock:
                self.tray_results.pop(token, None)

    def report_tray(self, token, enabled):
        with self.lock:
            result = self.tray_results.pop(token, None)
        if result is not None:
            result.set_result(enabled)

    def launch_options(self, body):
        name = body.get("profile")
        if not isinstance(name, str) or name == "sandbox":
            raise ValueError("Choose a single-model profile.")
        profile = self.catalog.profiles().get(name)
        if profile is None:
            raise ValueError("That profile is no longer available.")
        source = profile.path.read_text(encoding="utf-8-sig")
        info = self.catalog.profile_info(profile, self.catalog.roots(), source)
        if len(info["entries"]) != 1:
            raise ValueError("Choose a single-model profile.")
        if info.get("pipeline"):
            raise ValueError("This is a pipeline profile. Start it with tools\\serve-pipe.ps1, not from Desktop.")
        buses = get_buses(body.get("buses", ""))
        cards = int(info["entries"][0]["defaults"].get("tp", "1") or 1)
        if buses and len(buses.split(",")) != cards:
            raise ValueError(f"This profile runs on {cards} GPU{'s' if cards != 1 else ''}. "
                             f"Choose {cards}, or clear the GPU selection to let Brilliance pick.")
        context = integer(body.get("context"), "Context tokens", 1_048_576)
        parallel = integer(body.get("parallel"), "Parallel requests", 256)
        requested_port = integer(body.get("engine_port"), "Engine port", 65535) or self.engine_port
        drafting = body.get("drafting", "default")
        if drafting not in ("default", "off"):
            raise ValueError("Choose profile-default drafting or Off.")
        api_enabled = body.get("api", False)
        api_source = body.get("api_auth", "")
        if type(api_enabled) is not bool or not isinstance(api_source, str) or len(api_source) > 1024:
            raise ValueError("Choose whether to enable API mode and supply a key reference.")
        if api_enabled and api_source and not re.match(r"^(?:env|file):", api_source):
            raise ValueError("Enter a reference in the form env:VARIABLE or file:PATH.")
        if body.get("discover") is not None:
            drafting = self.community_source(body["discover"], name, profile, info)
        return name, profile, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source

    def catalog_view(self):
        """The catalog with each profile's fit hint, the same one Discover shows."""
        data = self.catalog.list()
        adapters = self.adapters if self.adapters is not None else windows_adapters()
        host_total = (host_memory() or {}).get("total")
        for item in data["profiles"]:
            item["fit"] = profile_fit(item, adapters, host_total)
        # A file several profiles use (a -16g layout and the full one) opens the one that suits this PC.
        by_file = {}
        for item in data["profiles"]:
            configured = item["entries"][0]["configured"].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if configured.endswith(".rad"):
                by_file.setdefault(configured, []).append(item)
        preferred = {name: best_profile(items, adapters, host_total) for name, items in by_file.items()}
        for name, items in by_file.items():
            chosen = preferred[name]
            fit = chosen["fit"]
            unknown_pin = fit["state"] == "unknown" and fit.get("pin_unknown")
            if not chosen["profile"].endswith("-16g") or not (fit["state"] == "fits" or unknown_pin):
                continue
            siblings = [item for item in items if item["source"] == "Built-in" and not item.get("pipeline")
                        and item.get("gpus", 1) == 1]
            if chosen in siblings and any(item["recommended"] for item in siblings):
                for item in siblings:
                    item["recommended"] = item is chosen
        for model in data["local_models"]:
            chosen = preferred.get(model["name"].casefold())
            model["profile"] = chosen["profile"] if chosen else None
        data["load_settings"] = self.data.load_settings()
        return data

    def discover_context(self):
        adapters = windows_adapters()
        with self.lock:
            self.adapters = adapters
        return self.catalog.list()["profiles"], shipped_plugins(WIN), adapters, (host_memory() or {}).get("total")

    def discover(self, force=False):
        """Discover's lists. The Hub is asked only here: when the section opens or Refresh is pressed."""
        if self.closing:
            raise ValueError("Brilliance is closing.")
        if self.data.read()["preferences"].get("discover_hidden") is True:
            return {"hidden": True}
        snapshot = self.discovery.snapshot(force=force)
        return {"hidden": False, **self.discovery.view(snapshot, *self.discover_context())}

    def community_source(self, choice, name, profile, info):
        """Swap a shipped profile's model download for a Discover row's community container.
        Only a row in Discover's cache, with this profile as its pairing, is accepted; drafting is off."""
        if (not isinstance(choice, dict) or choice.keys() != {"repo", "file"}
                or self.data.read()["preferences"].get("discover_hidden") is True):
            raise ValueError("Choose a model from Discover again.")
        row = self.discovery.community_row(choice["repo"], choice["file"], *self.discover_context())
        if row is None or row["action"]["profile"] != name or profile.source != "Built-in" or not info["downloads"]:
            raise ValueError("That Discover choice changed. Refresh Discover and choose the model again.")
        source = download_info("model", row["id"], row["sha"], row["file"])
        info["downloads"] = [source, *(d for d in info["downloads"] if d["kind"] in ("template", "sidecar", "adapter"))]
        info["generated_fetch"] = f"# brilliance-fetch: {row['id']} {row['sha']} {row['file']}"
        info["download_gib"] = None if row["bytes"] is None else round(row["bytes"] / 2**30, 2)
        info["entries"][0]["detected"] = None
        info["entries"][0]["detected_bytes"] = None
        info["community"] = {"repo": row["id"], "file": row["file"], "bytes": row["bytes"], "parts": row["parts"],
                             "profile": name, "title": info["title"]}
        return "off"

    def estimate_running(self):
        # The caller holds self.lock. A timed-out launcher can still own a HIP child.
        if self.lingering_estimate and self.lingering_estimate.poll() is not None:
            self.lingering_estimate = None
        return self.estimating or self.lingering_estimate is not None

    def estimate(self, body):
        if not self.desktop or self.observe:
            raise ValueError("GPU memory estimates are available in managed Brilliance Desktop.")
        if body.keys() - {"profile", "model_path", "buses", "context", "parallel", "drafting", "generation"}:
            raise ValueError("GPU memory estimates take only local model and GPU settings.")
        name, profile, source, info, buses, context, parallel, drafting, *_ = self.launch_options(body)
        entry = info["entries"][0]
        if profile.source != "Built-in" or entry["defaults"].get("tp", "1") != "1" or not entry["detected"]:
            raise ValueError("Choose a built-in one-GPU profile with its local model detected.")
        raw_path = body.get("model_path", "")
        if not isinstance(raw_path, str) or len(raw_path) > 1024:
            raise ValueError("Enter a local .rad model path.")
        path = model_file(raw_path.strip() or entry["detected"])
        if path != model_file(entry["detected"]):
            raise ValueError("Use the detected file for this profile to estimate GPU memory.")
        if not buses or "," in buses:
            raise ValueError("Select one discrete PCI bus explicitly before estimating GPU memory.")
        bus = int(buses)
        generation = body.get("generation")
        with self.lock:
            self.refresh()
            if type(generation) is not int or generation != self.generation:
                raise ValueError("The engine generation changed. Estimate again for the current selection.")
            if self.process:
                raise ValueError("Stop the running model to estimate GPU memory.")
            if self.closing or self.stage not in ("idle", "failed") or self.estimate_running():
                raise ValueError("Wait for the current Desktop operation to finish before estimating.")
            if self.benchmarks.active():
                raise ValueError("Finish or cancel BetterBench before estimating GPU memory.")
            self.estimating = True
        try:
            return self.run_estimate(name, profile, source, path, bus, context, parallel, drafting, generation)
        finally:
            with self.lock:
                self.estimating = False

    def run_estimate(self, name, profile, source, path, bus, context, parallel, drafting, generation):
        adapters = windows_adapters()
        with self.lock:
            self.adapters = adapters
        match = [device for device in adapters if device["bus"] == bus]
        if len(match) != 1 or match[0]["integrated"]:
            raise ValueError("Select a detected discrete GPU with a unique PCI bus.")
        identity = file_identity(path)
        settings = self.user / "settings.json"
        settings_identity = file_identity(settings) if settings.is_file() else None
        run = self.root / secrets.token_hex(8)
        run.mkdir(parents=True)
        config = profile.path
        if context is not None or parallel is not None:
            config = run / profile.path.name
            config.write_text(profile.tuned(source, context, parallel), encoding="utf-8")
        args = ["-Profile", str(config), "-Model", str(path), "-Bus", str(bus), "-EstimateDir", str(run)]
        if drafting == "off":
            args += ["-Draft", "off"]
        if self.exe:
            args += ["-Exe", str(self.exe)]
        with (run / "launcher.log").open("wb") as log:
            launcher = subprocess.Popen(self.serve_command(args), cwd=WIN,
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        env=self.child_environment(), creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                returncode = launcher.wait(timeout=145)
            except subprocess.TimeoutExpired:
                with self.lock:
                    self.lingering_estimate = launcher
                raise ValueError("GPU memory estimation is still waiting for the driver to stop. "
                                 "Desktop will allow another GPU operation after it exits.") from None
        current_adapters = windows_adapters()
        with self.lock:
            self.adapters = current_adapters
            if self.generation != generation or self.closing:
                raise ValueError("The engine changed while planning. Estimate again for the current selection.")
        current = self.catalog.profiles().get(name)
        if (current != profile or current_adapters != adapters or file_identity(path) != identity
                or profile.path.read_text(encoding="utf-8-sig") != source
                or (file_identity(settings) if settings.is_file() else None) != settings_identity):
            raise ValueError("The model file, profile settings or GPU inventory changed. Estimate again.")
        detected = self.catalog.profile_info(current, self.catalog.roots(), source)["entries"][0]["detected"]
        if not detected or model_file(detected) != path:
            raise ValueError("The detected model file changed. Estimate again.")
        return {"generation": generation, **plan_budget(run, returncode, bus, context, parallel)}

    def review_download(self, options, folder=None, *, resolve_sizes=False):
        if self.closing:
            raise ValueError("Brilliance is closing.")
        name, _, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source = options
        if not info["downloads"] or not self.catalog.download_root:
            raise ValueError("This profile has no available automatic download.")
        if folder is not None and (not isinstance(folder, str) or not folder.strip()):
            raise ValueError("Enter an absolute local download folder.")
        path = local_path(folder.strip()) if folder is not None else local_path(self.catalog.download_root, WIN)
        existing = next((parent for parent in (path, *path.parents) if parent.exists()), None)
        if existing is None or not existing.is_dir():
            raise ValueError("Choose a folder on an available local drive.")
        free = shutil.disk_usage(existing).free
        destination = str(path)
        # The model is on this PC and only some of its own files are not (a Looper adapter, a drafter, a
        # weight sidecar, a chat template): download those alone, and serve.ps1 serves the local model
        # (-Model with -Fetch fetches only the declared files that are not here). Drafting off needs no drafter.
        missing = [entry for entry in info.get("missing_companions") or []
                   if drafting != "off" or entry["kind"] != "draft"]
        companions_only = bool(info["entries"][0]["detected"] and not info.get("community") and missing)
        files = (missing if companions_only else
                 [entry for entry in info["downloads"] if drafting != "off" or entry["kind"] != "draft"])
        for entry in files:
            if entry.get("unavailable"):
                raise ValueError(entry["unavailable"])
        proof = json.dumps([name, source, destination, files, buses, context, parallel, drafting, requested_port,
                            api_enabled, api_source])
        review = {"destination": destination, "free_bytes": free, "files": files, "companions_only": companions_only,
                  "model_gib": None if companions_only else info["download_gib"], "community": info.get("community"),
                  # The desktop default (user/models) is inside the portable folder: deleting it deletes the models.
                  "inside_package": inside_folder(path, portable_root(WIN)),
                  "confirmation": hmac.digest(self.review_key, proof.encode(), "sha256").hex()}
        if resolve_sizes:
            review.update(self.download_sizes(files, path))
            # The time a whole download takes: the fetcher's sizes, else the catalog's estimate for the model.
            size = review["known_bytes"] if not review["unknown_sources"] else None
            if size is None and review["model_gib"] is not None and review["unknown_sources"] == 1 and any(
                    f["kind"] == "model" and f["bytes"] is None for f in review["files"]):
                size = review["known_bytes"] + int(review["model_gib"] * 1024 ** 3)
            review["download_time"] = download_time(size)
        return review

    def download_sizes(self, sources, destination):
        # Use the fetcher's own file selection, including split containers and their checksums.
        fetcher = next((p for p in (WIN / "libexec/brilliance/hfget.ps1", WIN / "libexec/hfget.ps1")
                        if p.is_file()), None)
        known = {}
        files = []
        deadline = time.monotonic() + 15
        for source in sources:
            sizes = {}
            repo, revision = source["repo"], source["revision"]
            remaining = deadline - time.monotonic()
            if fetcher and os.name == "nt" and remaining > 0:
                args = [repo, str(destination / repo), revision]
                if source["file"]:
                    args.append(source["file"])
                try:
                    run = subprocess.run(self.powershell(fetcher, [*args, "-PlanJson"]), cwd=WIN,
                                         stdin=subprocess.DEVNULL, capture_output=True,
                                         creationflags=subprocess.CREATE_NO_WINDOW,
                                         timeout=min(6, remaining), check=True)
                    line = next(line for line in run.stdout.splitlines() if line.startswith(b"hfget-json: "))
                    entries = json.loads(line.removeprefix(b"hfget-json: "))["files"]
                    sizes = {(repo, revision, item["path"]): item["bytes"] for item in entries}
                    if any(not isinstance(p, str) or type(n) is not int or n < 0
                           for (_, _, p), n in sizes.items()):
                        sizes = {}
                except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError):
                    pass
            files.append({**source, "bytes": sum(sizes.values()) if sizes else None})
            known.update(sizes)
        return {"files": files, "known_bytes": sum(known.values()),
                "unknown_sources": sum(item["bytes"] is None for item in files)}

    def check_switch(self, body):
        with self.lock:
            self.refresh()
            if (self.closing or not self.process or self.stage == "stopping"
                    or body.get("expected_generation") != self.generation):
                raise ValueError("The running server changed. Review it before switching.")
            current_port = self.engine_port
        _, profile, source, info, _, context, parallel, drafting, port, api, reference = self.launch_options(body)
        if info.get("community"):
            raise ValueError("Stop the running model to download and load a Discover model.")
        raw = body.get("model_path", "")
        if not isinstance(raw, str) or len(raw) > 1024 or body.get("confirmation") is not None:
            raise ValueError("Choose a local model file before switching.")
        path = model_file(raw.strip() or info["entries"][0]["detected"] or "")
        if api:
            client_api_key(self.user, reference)
        if port != current_port:
            check_engine_port(port)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            config = profile.path
            if context is not None or parallel is not None:
                config = Path(scratch) / profile.path.name
                config.write_text(profile.tuned(source, context, parallel), encoding="utf-8")
            args = ["-Profile", str(config), "-Model", str(path), "-Check", "-NoPrompt",
                    "-Listen", LOOPBACK, "-Port", str(port), "-ApiKey", "off"]
            if drafting == "off":
                args += ["-Draft", "off"]
            if self.exe:
                args += ["-Exe", str(self.exe)]
            try:
                checked = subprocess.run(self.serve_command(args), cwd=WIN,
                                         stdin=subprocess.DEVNULL, capture_output=True, timeout=25,
                                         env=self.child_environment(), creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.TimeoutExpired as error:
                raise ValueError("The replacement profile check timed out.") from error
        if re.search(rb"^serve: WARNING: .* is missing:", checked.stdout, re.M):
            raise ValueError("The replacement profile is missing a drafter, sidecar, template or adapter file. "
                             "Restore the file or turn off drafting for a missing drafter.")
        if checked.returncode:
            raise ValueError("The replacement profile failed validation. Check it with serve.ps1 -Check.")
        memory = host_memory()
        if not memory:
            raise ValueError("Available host RAM could not be checked.")
        required = profile.switch_host_bytes(source)
        if memory["available"] < required:
            raise ValueError(f"The replacement needs an estimated {required / 2**30:.1f} GiB of host RAM "
                             f"including headroom; {memory['available'] / 2**30:.1f} GiB is available. "
                             "Free memory or stop the current model first.")

    def start(self, body, benchmark_options=None):
        if self.observe:
            raise ValueError("This dashboard is connected to an independently managed server.")
        options = benchmark_options if benchmark_options is not None else self.launch_options(body)
        name, profile, source, info, buses, context, parallel, drafting, requested_port, api_enabled, api_source = options
        entry = info["entries"][0]
        path = body.get("model_path", "")
        if not isinstance(path, str) or len(path) > 1024:
            raise ValueError("Enter a local .rad model path.")
        path = path.strip()
        confirmation = body.get("confirmation")
        fetch = confirmation is not None
        if info.get("community") and not fetch:
            raise ValueError("Review the download of this Discover model first.")
        generated_fetch = info["generated_fetch"] if fetch else None
        if fetch:
            review = self.review_download(options, body.get("download_dir"))
            if (path or not isinstance(confirmation, str) or not re.fullmatch(r"[a-f0-9]{64}", confirmation)
                    or not hmac.compare_digest(confirmation, review["confirmation"])):
                raise ValueError("The download details changed. Review the files before confirming.")
            destination = review["destination"]
        elif path or entry["detected"]:
            path = model_file(path or entry["detected"])
        else:
            raise ValueError("Choose a local model file or download the profile’s model.")
        engine_key = client_api_key(self.user, api_source) if api_enabled else secrets.token_urlsafe(32)
        with self.lock:
            self.refresh()
            if "expected_generation" in body and body["expected_generation"] != self.generation:
                raise ValueError("The running server changed. Review your model selection and try again.")
            if self.closing or self.process or self.stage in ("launching", "downloading", "stopping"):
                raise ValueError("Stop the current model before loading another.")
            if self.estimate_running():
                raise ValueError("Wait for the GPU memory estimate to finish before loading a model.")
            if benchmark_options is None and self.benchmarks.active():
                raise ValueError("Finish or cancel the current BetterBench run before loading a model.")
            check_engine_port(requested_port)
            self.root.mkdir(parents=True, exist_ok=True)
            run = self.root / secrets.token_hex(8)
            run.mkdir()
            config = profile.path
            if context is not None or parallel is not None or fetch or benchmark_options is not None:
                config = run / profile.path.name
                text = profile.tuned(source, context, parallel)
                if generated_fetch:
                    text = re.sub(r"^[ \t]*#[ \t]*brilliance-fetch[ \t]*:.*\n", "", text, flags=re.M)
                    text = generated_fetch + "\n" + text
                config.write_text(text, encoding="utf-8")
            launcher_log, engine_log = run / "launcher.log", run / "server.log"
            args = ["-Profile", str(config), "-Listen", LOOPBACK, "-Port", str(requested_port),
                    "-ApiKey", f"env:{KEY_NAME}", "-Background", "-NoPrompt", "-Log", str(engine_log)]
            if fetch:
                args += ["-Fetch", "-ModelDir", str(destination)]
                if review["companions_only"]:
                    args += ["-Model", str(model_file(entry["detected"]))]
            elif path:
                args += ["-Model", str(path)]
            if buses:
                args += ["-Bus", buses]
            if drafting == "off":
                args += ["-Draft", "off"]
            if self.exe:
                args += ["-Exe", str(self.exe)]
            if benchmark_options is None:
                # The detected file needn't be remembered: it is found again. A chosen file is.
                chosen = str(path) if path and not fetch and (not entry["detected"]
                                                              or model_file(entry["detected"]) != path) else ""
                self.data.remember_load({"profile": name, "path": chosen},
                                        {"buses": buses, "context": context, "parallel": parallel,
                                         "drafting": drafting if not info.get("community") else "default"})
            self.profile_name = name
            self.profile_model = entry["id"]
            self.profile_title = info["title"]
            self.requested_buses = list(map(int, buses.split(","))) if buses else []
            self.engine_port = requested_port
            self.logs = (launcher_log, engine_log)
            self.advance_engine_generation()
            self.key = engine_key
            self.api_enabled = api_enabled
            self.stage = "downloading" if fetch else "launching"
            self.launch_started = time.monotonic()
            self.first_build_start = self.data.first_start_of_build(build_id(self.updates.identity))
            self.message = "Downloading the model files, then starting the model." if fetch else "Starting the model."
            self.download = DownloadRun(run) if fetch else None
            self.worker = threading.Thread(target=self.launch, args=(args, launcher_log, self.download))
            self.worker.start()

    def queue_benchmark(self, body):
        with self.lock:
            self.refresh()
            if self.observe:
                raise ValueError("BetterBench runs only when Brilliance manages the model (not in observe mode).")
            if self.closing or self.process or self.stage in ("launching", "downloading", "stopping"):
                raise ValueError("Stop the running model before running BetterBench.")
            if self.estimate_running():
                raise ValueError("Wait for the GPU memory estimate to finish before running BetterBench.")
            return self.benchmarks.enqueue(body)

    def powershell(self, script, args):
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        return [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(script), *args]

    def serve_command(self, args):
        return self.powershell(WIN / "serve.ps1", args)

    def child_environment(self):
        env = os.environ.copy()
        if self.desktop:
            # The app serves this package's own plugins: a RADIANCE_HOME or RADIANCE_KERNELS left in the
            # user's environment (another Radiance, an older build) would replace them for every model.
            env.pop("RADIANCE_HOME", None)
            env.pop("RADIANCE_KERNELS", None)
            local = self.user / "dashboard/cache"
            temp = local / "temp"
            temp.mkdir(parents=True, exist_ok=True)
            env.update(LOCALAPPDATA=str(local), TEMP=str(temp), TMP=str(temp))
            cache = self.user / "cache"
            cache.mkdir(parents=True, exist_ok=True)
            env["AMD_COMGR_CACHE_DIR"] = str(cache / "comgr")
            env["PSModuleAnalysisCachePath"] = str(cache / "powershell-module-analysis")
        return env

    def launch(self, args, log, download=None):
        try:
            env = {**self.child_environment(), KEY_NAME: self.key}
            env.pop("BRILLIANCE_FETCH_STATE", None)
            env.pop("BRILLIANCE_FETCH_GATE", None)
            if download:
                env.update(BRILLIANCE_FETCH_STATE=str(download.progress), BRILLIANCE_FETCH_GATE=str(download.gate))
            with log.open("wb") as stream:
                launched = subprocess.run(self.serve_command(args), cwd=WIN,
                                          stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                          env=env,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
            if download and launched.returncode == 130:
                with self.lock:
                    if download.cancelled:
                        self.stage = "idle"
                        self.message = "Download cancelled. Start another download review to resume the partial files."
                        return
            pid = next((line.strip() for line in reversed(tail(log).splitlines())
                        if re.fullmatch(r"[0-9]+", line.strip())), None)
            if launched.returncode or pid is None:
                raise OSError("The launcher did not report a running server. See the startup log.")
            process = EngineProcess(int(pid))
            with self.lock:
                self.process = process
                self.stage = "starting"
                self.message = "Waiting for the model to finish loading."
        except (OSError, ValueError) as error:
            with self.lock:
                self.stage = "failed"
                self.message = str(error)
        finally:
            with self.lock:
                if self.download is download:
                    self.download = None

    def download_pending(self):
        with self.lock:
            return bool(self.download and self.download.can_cancel())

    def cancel_download(self):
        with self.lock:
            if not self.download or not self.download.cancel():
                raise ValueError("There is no download to cancel. If a model is starting, use Stop model once it starts.")
            self.message = "Cancelling the download. Partial files will be kept."

    def invalidate_local_chat(self):
        with self.chat.lock:
            if self.chat.current and self.chat.current.local:
                self.chat.current.invalidate_engine()

    def stop(self, expected_generation=None):
        with self.lock:
            if self.closing:
                raise ValueError("Brilliance is closing.")
            self.refresh()
            if expected_generation is not None and expected_generation != self.generation:
                raise ValueError("The running server changed. Review it before stopping.")
            if not self.process or self.stage == "stopping":
                raise ValueError("There is no running dashboard-managed model to stop.")
            self.stage = "stopping"
            self.stop_started = time.monotonic()
            self.stop_waiting = False
            self.advance_engine_generation()
            self.invalidate_local_chat()
            self.message = "Stopping the model after active requests finish."
            self.worker = threading.Thread(target=self.drain, args=(self.process,))
            self.worker.start()
            return self.generation

    def live_monitor(self, body):
        if body.get("action") not in ("open", "copy-key"):
            raise ValueError("Choose a live monitor action.")
        with self.lock:
            self.refresh()
            if (body.get("generation") != self.generation or self.closing or self.stage == "stopping"
                    or not (self.observe or self.process)):
                raise ValueError("The server changed. Open the server dashboard from the current server.")
            port = self.engine_port
            if body["action"] == "copy-key":
                if self.observe or self.api_enabled or not self.key:
                    raise ValueError("Use the API key you configured for this server.")
                return {"key": self.key}
        # The companion alone selects the destination. Credentials stay out of the command and URL.
        try:
            opened = webbrowser.open(f"http://{LOOPBACK}:{port}/dashboard")
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            raise ValueError("The browser did not open. Use the loopback monitor address shown in Desktop.")
        return {"ok": True}

    def drain(self, process, closing=False):
        """Stop the engine with one Ctrl-Break (stop-server.ps1) and wait for it to exit.

        stop-server.ps1 exits 3 when the engine is still running after its wait: the Ctrl-Break was sent
        and the engine is still draining. The stage then stays "stopping" and this keeps waiting, with no
        second Ctrl-Break (the default handler would end the engine in the middle of its teardown) and no
        force option. Stop can be retried only when no Ctrl-Break reached the engine. On close
        (`closing`), an engine that already had its Ctrl-Break gets another STOP_WAIT_S to exit, not a
        second Ctrl-Break.
        """
        error = ""
        if self.break_sent is not process:
            try:
                args = ["-ProcessId", str(process.pid)]
                if self.exe:
                    args += ["-Exe", str(self.exe)]
                result = subprocess.run(self.powershell(WIN / "tools/stop-server.ps1", args), cwd=WIN,
                                        stdin=subprocess.DEVNULL, capture_output=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW)
                if result.returncode in (0, 3):
                    with self.lock:
                        self.break_sent = process
                if result.returncode:
                    if result.returncode != 3:
                        error = "The server did not stop. See the server log. You can retry Stop."
                    if self.logs:
                        with self.logs[0].open("ab") as log:
                            log.write(b"\n" + result.stdout + result.stderr)
            except OSError as exc:
                error = f"Could not stop the server: {exc}"
        elif closing:
            deadline = time.monotonic() + STOP_WAIT_S
            while process.running() and time.monotonic() < deadline:
                time.sleep(0.25)
        if self.break_sent is process and process.running() and not closing:
            with self.lock:
                if self.process is process:
                    self.stop_waiting = True
                    self.message = STILL_STOPPING
            while process.running() and not self.closing:
                time.sleep(STOP_POLL_S)
        with self.lock:
            if self.process is process:
                if process.running() and self.break_sent is process:
                    self.stage = "stopping"
                    self.stop_waiting = True
                    self.message = STILL_STOPPING
                elif process.running():
                    self.stage = "starting"
                    self.message = error or "The server is still stopping."
                else:
                    self.finish_stop(process)

    def finish_stop(self, process):
        process.close()
        self.process = None
        self.break_sent = None
        self.stop_waiting = False
        self.stop_started = None
        self.stage = "idle"
        self.message = "Model stopped."

    def refresh(self):
        # A stop whose waiting thread has ended (a close that gave up and was then resumed) finishes here.
        if (self.process and self.stage == "stopping" and self.break_sent is self.process
                and not (self.worker and self.worker.is_alive()) and not self.process.running()):
            self.finish_stop(self.process)
            return
        if self.process and self.stage != "stopping" and not self.process.running():
            self.process.close()
            self.process = None
            self.advance_engine_generation()
            self.invalidate_local_chat()
            self.stage = "failed"
            self.message = "The server exited. See the server log."

    def connection(self, timeout=2):
        return http.client.HTTPConnection(LOOPBACK, self.engine_port, timeout=timeout)

    @staticmethod
    def headers(key):
        return {"Authorization": f"Bearer {key}"} if key else {}

    def read_engine(self, path, key, port):
        conn = http.client.HTTPConnection(LOOPBACK, port, timeout=2)
        try:
            conn.request("GET", path, headers=self.headers(key))
            response = conn.getresponse()
            if response.status == 401:
                raise PermissionError("The server requires an API key. Set " + KEY_NAME + " before launching.")
            if response.status == 200:
                try:
                    value = json.loads(response.read(4 * 1024 * 1024))
                except (ValueError, RecursionError):
                    value = None
                if isinstance(value, dict) and (path != "/v1/models" or isinstance(value.get("data"), list)):
                    return value
            if path == "/v1/models":
                raise ValueError(f"The server returned an invalid model list (HTTP {response.status}).")
        except PermissionError:
            raise
        except (OSError, http.client.HTTPException) as error:
            if path == "/v1/models":
                raise ValueError(f"Could not connect to the server at {LOOPBACK}:{port}. "
                                 "Check that the server is running on that port.") from error
        finally:
            conn.close()
        return None

    @staticmethod
    def model_cards(models):
        entries = (models or {}).get("data")
        if not isinstance(entries, list):
            return None
        return {m["id"]: m for m in entries if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]}

    @staticmethod
    def available_ids(cards):
        return [name for name, card in (cards or {}).items() if card.get("state") in ("resident", "ready")]

    @staticmethod
    def media_inputs(card):
        caps = card.get("capabilities")
        if not isinstance(caps, dict) or caps.get("chat") is not True:
            return []
        return [kind for kind in ("image", "video", "audio") if caps.get(kind) is True]

    def chat_session(self, model, workspace=None, saved=None, provider_selection=None, *, local_engine=None,
                     mode=CHAT_MODE):
        record = self.chat.saved(saved) if saved is not None else None
        choosing = bool(record and record.get("needs_provider") is True)
        if local_engine is not None:
            provider = LOCAL_PROVIDER
        elif record and not choosing:
            model, workspace = record["model"], record["workspace"]
            provider = LOCAL_PROVIDER if record.get("local", True) else record["provider"]
        else:
            defaults = self.chat.settings.provider_defaults() if self.chat.command else {
                "local": True, "provider": LOCAL_PROVIDER,
            }
            provider = LOCAL_PROVIDER if defaults["local"] else defaults["provider"]
            if choosing:
                requested = provider_selection if isinstance(provider_selection, dict) else {}
                model = requested.get("model") if defaults["local"] else defaults["model"]
                if (not model or requested.get("local") is not defaults["local"]
                        or requested.get("provider") != provider or requested.get("model") != model):
                    raise GooseError("Choose and confirm a provider and model before continuing this imported chat.")
                workspace = None
            elif not defaults["local"]:
                model = defaults["model"]
        if not isinstance(model, str) or not model or len(model) > 1024:
            raise ValueError("Choose a loaded model or configure a Goose provider and model.")
        folder = working_folder(workspace)
        selection = Selection(provider, model)
        relay = self.model_routes.relay()
        if local_engine is not None and relay.generation != local_engine:
            raise GooseError("The running model changed. Open the current model.")
        if record and not choosing and selection.local and model not in relay.models:
            media = ()
        else:
            media = self.model_routes.target(selection, relay)
        if choosing and record.get("locator"):
            validate_transition(record["messages"], selection, media, confirmed=True, old=selection)
        context = relay.capabilities(model).get("context") if selection.local else None
        with self.lock:
            self.refresh()
            if self.closing or (selection.local and relay.generation != self.generation):
                raise ValueError("The server or Brilliance Desktop changed. Try again.")
            self.chat.bind(model, relay.key if selection.local else "", context, folder, record,
                           local=selection.local, provider=provider, vision="image" in media, media=media,
                           engine_generation=relay.generation if selection.local else None, relay=relay,
                           if_empty=local_engine is not None, mode=mode)

    def status(self):
        if self.adapters is None:
            self.adapters = windows_adapters()
        with self.lock:
            self.refresh()
            running = self.process is not None
            stage = self.stage
            generation, key, port = self.generation, self.key, self.engine_port
            with self.chat.lock:
                bound = self.chat.current
        models = None
        engine_version = None
        fleet = {}
        failure = ""
        failed_stage = ""
        if self.observe or (running and stage != "stopping"):
            try:
                models = self.read_engine("/v1/models", key, port)
            except PermissionError as error:
                failed_stage, failure = "unauthorized", str(error)
            except ValueError as error:
                failed_stage, failure = "unavailable", str(error)
            if models is not None:
                try:
                    fleet = self.read_engine("/admin/fleet", key, port) or {}
                except (PermissionError, ValueError):
                    pass
                if self.observe:
                    try:
                        version = self.read_engine("/version", key, port) or {}
                        local = version.get("brilliance")
                        engine_version = local.get("version") if isinstance(local, dict) else version.get("version")
                    except (PermissionError, ValueError):
                        pass
        with self.lock:
            self.refresh()
            running = self.process is not None
            stage, message, profile, logs = self.stage, self.message, self.profile_name, self.logs
            api_enabled = self.api_enabled
            if generation != self.generation:
                key, models, fleet, engine_version = self.key, None, {}, None
                failed_stage, failure = "", ""
            model_cards = self.model_cards(models)
            ids = self.available_ids(model_cards)
            if model_cards is not None and bound and bound.local and bound.model not in ids:
                with self.chat.lock:
                    if self.chat.current is bound:
                        bound.invalidate_engine()
            download = self.download
            estimating = self.estimate_running()
            generation, port = self.generation, self.engine_port
            profile_model, profile_title, requested_buses = self.profile_model, self.profile_title, self.requested_buses
        ready = bool(ids)
        with self.lock:
            if ready and generation == self.generation:
                self.ready_generation = generation
            ever_ready = self.ready_generation == generation
            started = self.launch_started
            stop_started, stop_waiting = self.stop_started, self.stop_waiting
            first_build_start = self.first_build_start
        if stage in ("starting", "observing"):
            if ready:
                stage = "ready"
                if message == "Waiting for the model to finish loading.":
                    message = ""
            elif failure and failed_stage == "unavailable" and running and stage == "starting" and not ever_ready:
                # The process is alive and hasn't opened its port yet: a normal part of a load, not an error.
                stage, message = "loading", "Starting the model. Chat opens when it is ready."
            elif failure:
                stage, message = failed_stage, failure
            elif model_cards and any(card.get("state") == "loading" for card in model_cards.values()):
                stage, message = "loading", "Loading the model. Chat opens when it is ready."
            elif model_cards and all(card.get("state") == "failed" for card in model_cards.values()):
                stage, message = "failed", "The model failed to load. See the server log."
            elif model_cards:
                states = sorted({str(card.get("state") or "unknown") for card in model_cards.values()})
                labels = ", ".join(states)
                stage, message = "not_ready", f"No model is serving yet. Model states are {labels}."
            elif model_cards == {}:
                stage, message = "not_ready", "The server is connected but has no models to serve."
        cards = []
        raw_cards = fleet.get("cards")
        for card in raw_cards if isinstance(raw_cards, list) else []:
            if not isinstance(card, dict):
                continue
            cards.append({key: card[key] for key in (
                "card", "name", "bdf", "integrated", "vram_bytes", "free_bytes", "power_w", "temp_c",
                "busy") if key in card})
        recent = "\n\n".join(part for log in logs or () if (part := tail(log)))
        if key:
            recent = recent.replace(key, "[redacted]")
        client_api = {"base_url": f"http://{LOOPBACK}:{port}/v1", "model": ids[0]} if api_enabled and running and ready else None
        progress = download.snapshot() if download and stage == "downloading" else None
        if progress and not progress["can_cancel"] and not progress["cancelling"]:
            stage, message, progress = "launching", "Starting the model.", None
        active = None
        load_progress = None
        if running or stage in ("launching", "downloading") or self.observe:
            active_id = profile_model if not self.observe else ids[0] if ids else ""
            fleet_models = fleet.get("models")
            model = next((m for m in fleet_models if isinstance(m, dict) and m.get("id") == active_id),
                         {}) if isinstance(fleet_models, list) else {}
            assigned = model.get("cards")
            footprint = model.get("vram_bytes_by_card")
            footprint = {c: n for c, n in footprint.items() if type(n) is int and n >= 0
                         } if isinstance(footprint, dict) else {}
            devices = [card for card in cards if (card.get("card") in assigned if isinstance(assigned, list)
                                                  else str(card.get("card")) in footprint)]
            load_progress = load_state(model.get("load_progress")) if stage == "loading" else None
            capabilities = (model_cards or {}).get(active_id, {}).get("capabilities")
            if stage == "ready" and isinstance(capabilities, dict):
                notice = capabilities.get("vram_fit_notice")
                if isinstance(notice, str) and notice:
                    message = f"{message} {notice}".strip()
            can_chat = not isinstance(capabilities, dict) or capabilities.get("chat") is True
            active = {"profile": profile, "model": active_id, "title": profile_title or active_id,
                      "requested_buses": requested_buses, "port": port,
                      "devices": devices, "model_vram": footprint,
                      "chat_model": active_id if active_id in ids and can_chat else "",
                      "monitor": f"http://{LOOPBACK}:{port}/dashboard" if ready else "",
                      "monitor_key": ("configured" if self.observe or api_enabled else "temporary") if key else ""}
        return {"stage": stage, "message": message, "profile": profile, "client_api": client_api,
                "observe": self.observe,
                "active": active, "generation": generation,
                "estimating": estimating, "desktop": self.desktop,
                "download": progress,
                "load_progress": load_progress,
                "load_elapsed": (int(time.monotonic() - started) if started is not None
                                 and stage in ("downloading", "launching", "loading") else None),
                "first_build_start": first_build_start and stage in ("downloading", "launching", "loading"),
                "stop_elapsed": (int(time.monotonic() - stop_started) if stop_started is not None
                                 and stage == "stopping" else None),
                "stop_waiting": stop_waiting and stage == "stopping",
                "cause": explain_failure(recent) if stage == "failed" else None,
                "adapters": self.adapters,
                "can_start": not self.closing and not self.observe and not running and not estimating and stage in ("idle", "failed"),
                "can_stop": running and stage != "stopping", "ready": ready, "engine_port": port,
                "models": ids, "attachment_models": {name: self.media_inputs(model_cards[name]) for name in ids},
                "memory": host_memory(), "cards": cards, "log": recent,
                "engine_version": engine_version if isinstance(engine_version, str) else None}

    def chat_action(self, body, action):
        with self.lock:
            if self.closing:
                raise ValueError("Brilliance is closing.")
            self.refresh()
            with self.chat.lock:
                active = self.chat.current
                if active and active.local and active.engine_generation != self.generation:
                    active.invalidate_engine()
            if action == "delete":
                self.chat.delete(body.get("id"))
                return None
        return self.chat.action(body, action)

    def start_drain(self):
        with self.lock:
            if self.estimate_running():
                print("GPU memory estimation is still stopping. Close again after it finishes.", file=sys.stderr)
                return False
            self.closing = True
            self.advance_engine_generation()
            worker = self.worker
            cancelling = self.download and self.download.cancel()
        if self.scheduler and (not self.scheduler.drain() or not self.schedules.settle() or not self.scheduler.stop()):
            print("The Goose scheduler is still draining. Close again after it finishes.", file=sys.stderr)
            return False
        self.recipe_runs.shutdown()
        self.chat.shutdown()
        if worker:
            worker.join(timeout=10 if cancelling else None)
            if worker.is_alive():
                print("The download is still stopping. Close again after it finishes.", file=sys.stderr)
                return False
        with self.lock:
            self.refresh()
            process = self.process
            if process:
                if self.stage != "stopping" or self.stop_started is None:
                    self.stop_started = time.monotonic()
                self.stage = "stopping"
                if self.break_sent is not process:
                    self.message = "Stopping the model after active requests finish."
        if process:
            self.drain(process, closing=True)
        with self.lock:
            if self.process:
                print(f"The model server is still running (PID {self.process.pid}). {self.message}", file=sys.stderr)
                return False
        return True

    def resume_after_failed_update(self):
        with self.lock, self.chat.lock:
            scheduler_stopped = self.recipe_runs.closed
            self.recipe_runs.closed = False
            self.chat.composer.closed = False
            self.closing = False
        if self.scheduler and scheduler_stopped:
            self.scheduler.start()

    def shutdown(self):
        with self.lifecycle:
            return self.start_drain()


def tail(path):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 10_000))
            return stream.read(10_000).decode("utf-8", "replace").strip()
    except OSError:
        return ""


class Server(ThreadingHTTPServer):
    def __init__(self, port, dashboard=None):
        super().__init__((LOOPBACK, port), Handler)
        self.dashboard = dashboard

    def reopen(self):
        desktop_report("REOPEN")
        self.shutdown()


SANDBOX_SHORT_CONTEXT = 16_384
_logged_max_tokens = []


def log_max_tokens(body):
    """Record the reply cap Goose asks for (the value only) once per distinct value."""
    value = next((body[key] for key in ("max_completion_tokens", "max_tokens") if key in body), None)
    shown = value if isinstance(value, int) and not isinstance(value, bool) else (
        "none" if value is None else "invalid")
    if shown not in _logged_max_tokens:
        _logged_max_tokens.append(shown)
        print(f"Goose request max_tokens: {shown}", file=sys.stderr, flush=True)


def context_overflow(raw):
    """Turn the engine's context_length_exceeded body into plain text for the Sandbox.

    The engine's phrase "maximum context length is N tokens" stays in the message, and the code stays
    beside it, because agents (Goose included) detect an overflow by them to compact their history. No <, >
    or &: Goose HTML-escapes the error text it shows."""
    try:
        error = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        return None
    if not isinstance(error, dict) or error.get("code") != "context_length_exceeded":
        return None
    n_ctx = error.get("n_ctx")
    n_prompt = error.get("n_prompt_tokens")
    if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx <= 0:
        return None
    need = f" This request needs {n_prompt:,} tokens." if isinstance(n_prompt, int) and n_prompt > 0 else ""
    if n_ctx < SANDBOX_SHORT_CONTEXT:
        advice = (" Sandbox chat uses about 9K tokens before your first message. Open Local Models, then Advanced,"
                  " set Context tokens to 16,384 or more and load the model again.")
    else:
        advice = (" Start a new chat, or open Local Models, then Advanced, raise Context tokens and load the model"
                  " again.")
    message = (f"This model is loaded with {n_ctx:,} tokens of context (maximum context length is"
               f" {n_ctx} tokens).{need}{advice}")
    result = {"message": message, "type": "invalid_request_error", "code": "context_length_exceeded",
              "n_ctx": n_ctx}
    if isinstance(n_prompt, int):
        result["n_prompt_tokens"] = n_prompt
    return result


def desktop_report(line):
    if line == "DRAIN_FAILED":
        print(line, file=sys.stderr, flush=True)
    print(line, flush=True)


def desktop_control(server, commands, report):
    for line in commands:
        command = line.strip()
        if match := re.fullmatch(r"TRAY_RESULT ([0-9a-f]{16}) ([01])", command):
            server.dashboard.report_tray(match[1], match[2] == "1")
        elif command == "QUIT" and server.dashboard.download_pending():
            report("CONFIRM_DOWNLOAD_CANCEL")
        elif command in ("QUIT", "QUIT_CANCEL_DOWNLOAD"):
            if server.dashboard.shutdown():
                server.shutdown()
                return
            report("DRAIN_FAILED")
    if server.dashboard.shutdown():
        server.shutdown()
    else:
        report("DRAIN_FAILED")


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *_args):
        pass

    def respond(self, status, payload, content_type="application/json", attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.send_header("Content-Length", str(os.fstat(payload.fileno()).st_size))
        elif payload is not None:
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if attachment:
            shutil.copyfileobj(payload, self.wfile, 64 * 1024)
        elif payload:
            self.wfile.write(payload)

    def json(self, status, value):
        self.respond(status, json.dumps(value, ensure_ascii=True).encode("utf-8"))

    def allowed(self, api):
        host = f"{LOOPBACK}:{self.server.server_port}"
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") == host and
                (origin is None or origin == f"http://{host}") and
                self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none") and
                (not api or self.headers.get("X-Brilliance-Dashboard") == "1"))

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        try:
            relay = self.server.dashboard.scheduler_relay
            if relay and self.path == SCHEDULER_RADIANCE_PATH and self.command == "POST":
                relay.forward(self)
                return
            if ((self.path == PROVIDER_COMPLETIONS and self.command == "POST")
                    or (self.path == PROVIDER_ROOT + "/models" and self.command == "GET")):
                self.provider()
                return
            if not self.allowed(self.path not in self.server.dashboard.assets):
                self.json(403, {"error": "Open the dashboard on its local address."})
                return
            self.route()
        except (ValueError, TypeError, RecursionError) as error:
            self.json(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        except OSError as error:
            self.json(500, {"error": str(error)})

    def provider(self):
        """Give Goose inference access; never pass the engine credential to its tools."""
        app = self.server.dashboard
        auth = self.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ")
        session = app.chat.provider_session(token, app.generation) if self.allowed(False) and auth != token else None
        if not session:
            self.json(403, {"error": {"message": "Goose session is no longer active."}})
            return
        if self.command == "GET":
            model = {"id": session.model, "object": "model", "owned_by": "radiance"}
            if session.context:
                model["meta"] = {"n_ctx": session.context}
            self.json(200, {"object": "list", "data": [model]})
            return
        body = self.read_body(64 * MAX_BODY)
        if body.get("model") != session.model:
            self.json(400, {"error": {"message": "Goose requested a different model. Start a new chat."}})
            return
        messages = body.get("messages")
        if not isinstance(messages, list):
            self.json(400, {"error": {"message": "Goose sent an invalid message list."}})
            return
        try:
            with app.chat.lock:
                if app.chat.provider_session(token, app.generation) is not session or not session.inference_active():
                    raise GooseError("The Goose turn has ended.")
                session.forward_attachments(messages)
        except GooseError as error:
            self.json(422, {"error": {"message": str(error)}})
            return
        log_max_tokens(body)
        if body.get("stream") and isinstance(body.get("stream_options", {}), dict):
            body["stream_options"] = {**body.get("stream_options", {}), "include_usage": True}
        payload = json.dumps(body).encode()
        if len(payload) > 64 * MAX_BODY:
            self.json(413, {"error": {"message": "The conversation exceeds the request size limit. Start a new chat."}})
            return
        conn = app.connection(timeout=600)
        started = False
        registered = False
        try:
            conn.connect()
            upstream = conn.sock

            def disconnect():
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            with app.chat.lock:
                if app.chat.provider_session(token, app.generation) is session and session.inference_active():
                    session.connections.add(disconnect)
                    registered = True
            if not registered:
                self.json(409, {"error": {"message": "The Goose turn has ended."}})
                return
            headers = {**app.headers(session.engine_key), "Content-Type": "application/json"}
            conn.request("POST", "/v1/chat/completions", payload, headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    # A server's diagnostics can echo request inputs.
                    if any(next(media_urls(message, kind), None) for message in messages
                           for kind in ("image", "audio", "video")):
                        detail = "The model rejected a request containing media. Check the attachment format and size."
                    else:
                        raw = response.read(8_192).decode("utf-8", "replace")
                        overflow = context_overflow(raw)
                        if overflow:
                            self.json(response.status, {"error": overflow})
                            return
                        detail = session.cleaned(raw, 1_024)
                    self.json(response.status, {"error": {"message": f"Server HTTP {response.status}. {detail}"}})
                    return
                self.respond(200, None, response.getheader("Content-Type") or "application/json")
                started = True
                metrics = CompletionMetrics(bool(body.get("stream")))
                last_metrics = None
                while chunk := response.read1(16_384):
                    metrics.feed(chunk)
                    if metrics.latest is not last_metrics:
                        last_metrics = metrics.latest
                        session.record_metrics(last_metrics)
                    self.wfile.write(chunk)
                if not metrics.stream:
                    metrics.read(metrics.buffer)
                    if metrics.latest:
                        session.record_metrics(metrics.latest)
        except (OSError, http.client.HTTPException):
            if not started:
                self.json(502, {"error": {"message": "The server disconnected during the Goose request."}})
        finally:
            conn.close()
            if registered:
                with app.chat.lock:
                    session.connections.discard(disconnect)

    def route(self):
        path = urlsplit(self.path)
        app = self.server.dashboard
        feature = app.feature_routes.get((self.command, path.path))
        if feature:
            handler, body_limit = feature
            body = self.read_body(body_limit) if self.command == "POST" else {}
            self.json(200, handler(parse_qs(path.query), body))
            return
        if self.command == "GET":
            if self.path in app.assets:
                name, media = app.assets[self.path]
                self.respond(200, (HERE / name).read_bytes(), f"{media}; charset=utf-8")
                return
            if path.path == "/api/catalog":
                self.json(200, app.catalog_view())
                return
            if path.path == "/api/discover":
                self.json(200, app.discover())
                return
            if path.path == "/api/model-scan":
                self.json(200, app.model_scan.snapshot())
                return
            if path.path == "/api/goose/defaults":
                self.json(200, app.chat.settings.provider_defaults())
                return
            if path.path == "/api/goose/settings":
                workspace = working_folder(app.data.read()["workspaces"]["selected"])
                provider = parse_qs(path.query).get("provider", [""])[0]
                self.json(200, app.chat.settings.snapshot(provider, workspace))
                return
            if path.path == "/api/browse":
                self.json(200, browse(parse_qs(path.query).get("folder", [""])[0]))
                return
            if path.path == "/api/model-file":
                file = model_file(parse_qs(path.query).get("path", [""])[0])
                self.json(200, {"path": str(file), "bytes": file.stat().st_size})
                return
            if path.path == "/api/working-folder":
                folder = working_folder(parse_qs(path.query).get("path", [""])[0])
                self.json(200, {"path": str(folder) if folder else ""})
                return
            if path.path == "/api/status":
                self.json(200, app.status())
                return
            if path.path == "/api/update":
                self.json(200, app.updates.snapshot())
                return
            if path.path == "/api/preferences":
                install = app.updates.root
                instructions = install / WELCOME_DOCUMENTS["/api/guide/agent"][0]
                if not instructions.is_file():
                    instructions = welcome_document("/api/guide/agent")
                saved = app.data.read()
                self.json(200, {**saved, "desktop": app.desktop, "install_path": str(install),
                                "agent_instructions": str(instructions),
                                "keep_running": (app.data.folder / "tray-enabled").is_file()})
                return
            if path.path in WELCOME_DOCUMENTS:
                self.respond(200, welcome_document(path.path).read_bytes(), "text/plain; charset=utf-8")
                return
            if path.path == "/api/benchmarks":
                self.json(200, app.benchmarks.listing())
                return
            if path.path == "/api/benchmarks/result":
                run_id = parse_qs(path.query).get("id", [""])[0]
                self.json(200, app.benchmarks.result(run_id))
                return
            if path.path == "/api/benchmarks/file":
                args = parse_qs(path.query)
                filename = args.get("name", [""])[0]
                if filename not in ("results.json", "results.html"):
                    raise ValueError("Choose a BetterBench report file.")
                folder = app.benchmarks.directory(args.get("id", [""])[0])
                file = folder / filename
                if (not app.benchmarks.snapshot(folder)["has_result"] or
                        file.resolve() != folder.resolve() / filename or not file.is_file()):
                    raise ValueError("The BetterBench report is unavailable.")
                with file.open("rb") as stream:
                    self.respond(200, stream, "application/octet-stream", filename)
                return
            if path.path == "/api/chat":
                since = parse_qs(path.query).get("since", [None])[0]
                snapshot = app.chat.snapshot(since)
                if snapshot is None:
                    self.respond(204, b"")
                else:
                    self.json(200, snapshot)
                return
            if path.path == "/api/chat/history":
                chat_id = parse_qs(path.query).get("id", [None])[0]
                if chat_id is None:
                    self.json(200, {"sessions": app.chat.saved(), "days": History.days, "limit": History.limit})
                else:
                    record = app.chat.saved(chat_id)
                    fields = ("id", "title", "model", "created", "updated", "messages", "events", "working_folder",
                              "provider", "local", "effort", "generation", "needs_provider")
                    self.json(200, {key: record[key] for key in fields if key in record})
                return
        elif path.path == "/api/goose/settings":
            body = self.read_body()
            workspace = working_folder(app.data.read()["workspaces"]["selected"])
            app.update_goose_settings(body, workspace)
            with app.chat.lock:
                active = app.chat.current
                if active and active.busy and body.get("action") == "mode":
                    active = None
            if active and active.state == "ready" and body.get("action") == "mode":
                app.chat.idle(lambda session: session.acp.request(
                    "session/set_mode", {"sessionId": session.session_id, "modeId": body["mode"]}, 12),
                    chat_id=active.id)
            self.json(200, {"ok": True})
            return
        elif path.path in ("/api/model-scan/start", "/api/model-scan/cancel", "/api/model-scan/settings"):
            body = self.read_body()
            if path.path.endswith("/start"):
                app.model_scan.start(body.get("scope"))
            elif path.path.endswith("/cancel"):
                app.model_scan.cancel()
            else:
                app.model_scan.configure(body.get("folders"), body.get("exclude"), body.get("scope"))
            self.json(202, app.model_scan.snapshot())
            return
        elif path.path in ("/api/benchmarks/start", "/api/benchmarks/cancel"):
            body = self.read_body()
            if path.path.endswith("/start"):
                self.json(202, app.queue_benchmark(body))
            else:
                app.benchmarks.cancel(body.get("id"))
                self.json(202, {"ok": True})
            return
        elif path.path == "/api/discover/refresh":
            self.read_body()
            self.json(200, app.discover(force=True))
            return
        elif path.path == "/api/model-memory-estimate":
            self.json(200, app.estimate(self.read_body()))
            return
        elif path.path == "/api/preferences/tray":
            enabled = self.read_body().get("enabled")
            if not app.desktop or type(enabled) is not bool:
                raise ValueError("Choose whether Brilliance Desktop stays in the notification area.")
            try:
                actual = app.set_tray(enabled)
            except TimeoutError:
                self.json(503, {"error": "Brilliance Desktop did not confirm the notification-area setting."})
                return
            self.json(200, {"keep_running": actual})
            return
        elif path.path in ("/api/preferences/view", "/api/preferences/workspace", "/api/preferences/welcome",
                          "/api/preferences/theme", "/api/preferences/discover"):
            body = self.read_body()
            if path.path.endswith("/welcome"):
                app.data.set_welcome_hidden(body.get("hidden"))
            elif path.path.endswith("/view"):
                app.data.view(body.get("view"), body.get("client"), body.get("sequence"))
            elif path.path.endswith("/theme"):
                app.data.theme(body.get("theme"))
            elif path.path.endswith("/discover"):
                app.data.set_discover_hidden(body.get("hidden"))
            else:
                folder = working_folder(body.get("path"))
                app.data.remember("workspaces", str(folder) if folder else "")
            self.json(200, app.data.read())
            return
        elif path.path == "/api/update/preferences":
            app.updates.preferences(self.read_body())
            self.json(200, app.updates.snapshot())
            return
        elif path.path in ("/api/update/check", "/api/update/install", "/api/update/reopen"):
            body = self.read_body()
            action = path.path.rsplit("/", 1)[-1]
            if action == "reopen":
                app.updates.reopen()
                try:
                    self.json(202, {"ok": True})
                finally:
                    self.server.reopen()
            else:
                app.updates.schedule(action, body)
                self.json(202, {"ok": True})
            return
        elif path.path in ("/api/launch", "/api/switch-check", "/api/stop", "/api/live-monitor", "/api/download-review", "/api/download-cancel", "/api/chat/session",
                          "/api/chat/prompt", "/api/chat/cancel", "/api/chat/permission", "/api/chat/mode",
                          "/api/chat/resume", "/api/chat/delete"):
            body = self.read_body(MAX_PROMPT_BODY if path.path == "/api/chat/prompt" else MAX_BODY)
            if path.path == "/api/download-review":
                self.json(200, app.review_download(app.launch_options(body), body.get("download_dir"), resolve_sizes=True))
                return
            if path.path == "/api/live-monitor":
                self.json(200, app.live_monitor(body))
                return
            if path.path == "/api/launch":
                app.start(body)
            elif path.path == "/api/switch-check":
                app.check_switch(body)
            elif path.path == "/api/stop":
                self.json(202, {"ok": True, "generation": app.stop(body.get("expected_generation"))})
                return
            elif path.path == "/api/download-cancel":
                app.cancel_download()
            elif path.path in ("/api/chat/session", "/api/chat/resume"):
                try:
                    if path.path.endswith("/resume"):
                        saved = body.get("id")
                        History.validate(saved)
                        app.chat_session(None, saved=saved, provider_selection=body.get("providerSelection"))
                    else:
                        engine = body.get("local_engine")
                        if "local_engine" in body and (type(engine) is not int or body.get("provider") != LOCAL_PROVIDER):
                            raise ValueError("Choose the current local model.")
                        mode = body.get("mode", CHAT_MODE)
                        if mode not in (CHAT_MODE, AGENT_MODE):
                            raise ValueError("Choose Chat or Agent.")
                        app.chat_session(body.get("model"), body.get("workspace"), local_engine=engine, mode=mode)
                except PermissionError as error:
                    self.json(403, {"error": str(error)})
                    return
            else:
                result = app.chat_action(body, path.path.rsplit("/", 1)[-1])
                if result:
                    self.json(202, result)
                    return
            self.json(202, {"ok": True})
            return
        self.json(404, {"error": "Page not found."})

    def read_body(self, limit=MAX_BODY):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected a JSON request.")
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > limit:
            raise ValueError(f"Request size must be between 1 and {limit:,} bytes.")
        body = json.loads(self.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        return body

def port(value):
    return integer(int(value), "Port", 65535)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="dashboard port (default: 8338, or 0 in desktop mode)")
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--user-dir", type=Path, help=argparse.SUPPRESS)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--engine-port", type=port, default=18338, help="loopback port for the engine the dashboard starts")
    engines.add_argument("--observe", type=port, help="attach to a server already running on this local port")
    parser.add_argument("--exe", type=Path, help="path to the engine (radiance.exe)")
    parser.add_argument("--goose", type=Path, help="path to the local goose-acp.exe or goose.exe")
    parser.add_argument("--open", action="store_true", help="open the dashboard in your default browser")
    parser.add_argument("--model-dir", action="append", default=[], help="add a folder to model detection")
    parser.add_argument("--state-dir", type=Path, help="folder for temporary profiles and logs")
    options = parser.parse_args()
    if options.port is None:
        options.port = 0 if options.desktop else 8338
    if not (0 if options.desktop else 1) <= options.port <= 65535:
        parser.error("Dashboard port must be between 1 and 65535 (desktop mode also accepts 0).")
    options.user_dir = (options.user_dir or user_dir(WIN)).resolve()
    checkout = (WIN.parent / ".git").exists()
    default_state = (WIN.parent / "artifacts" / "brilliance-dashboard" if checkout and not options.desktop
                     else options.user_dir / "dashboard")
    options.state_dir = (options.state_dir or default_state).resolve()
    if options.port == (options.observe or options.engine_port):
        parser.error("Dashboard and engine ports must differ.")
    if options.exe:
        options.exe = options.exe.resolve(strict=True)
    if options.observe is None and os.name != "nt":
        parser.error("Managed model launch requires Windows. Use --observe for an existing server.")
    with Server(options.port) as server:
        options.port = server.server_port
        server.dashboard = dashboard = Dashboard(options)
        try:
            dashboard.data.read()
            dashboard.chat.saved()
        except (ValueError, OSError) as error:
            print(f"Dashboard user data: {error}", file=sys.stderr, flush=True)
        dashboard.updates.background()
        dashboard.start_scheduler(server.server_port)
        url = f"http://{LOOPBACK}:{options.port}/"
        if options.desktop:
            print(f"Brilliance Dashboard listening on {url}", file=sys.stderr, flush=True)
            desktop_report(f"READY {options.port}")
            threading.Thread(target=desktop_control, args=(server, sys.stdin, desktop_report), daemon=True).start()
        else:
            print(f"Brilliance Dashboard is ready at {url}", flush=True)
            if options.open:
                webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0 if dashboard.shutdown() else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
