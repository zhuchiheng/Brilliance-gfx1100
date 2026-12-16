// Desktop density, driven in headless Chromium (dashboard_density_test.py) over the checkout's own catalog on a
// four-card PC: family groups in All, the pipeline command, the short Load button and GPU summary, the one
// scan line, glossary marks beside their fields, and History's model titles and one-click load. Launches,
// chats and saved chats are faked in the page; nothing is downloaded or started.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile] = process.argv.slice(2);
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--window-size=1280,900", "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");
const GIB = 1024 ** 3;

async function wait(check, label, timeout = 12_000) {
  const deadline = Date.now() + timeout;
  let last;
  while (Date.now() < deadline) {
    last = await check();
    if (last) return last;
    await delay(40);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(address) {
  const socket = new WebSocket(address);
  await once(socket, "open");
  let serial = 0;
  return {
    close: () => socket.close(),
    send(method, params = {}) {
      const id = ++serial;
      return new Promise((resolve, reject) => {
        const receive = ({ data }) => {
          const reply = JSON.parse(data);
          if (reply.id !== id) return;
          socket.removeEventListener("message", receive);
          if (reply.error) reject(new Error(reply.error.message));
          else resolve(reply.result);
        };
        socket.addEventListener("message", receive);
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

// Runs in the page before its own scripts: logs every request and, for a path named in patches,
// passes the real JSON reply through the given function.
const wrapper = (patches) => `(() => {
  const real = window.fetch.bind(window);
  const patches = ${JSON.stringify(patches)};
  window.__log = [];
  window.fetch = async (input, init = {}) => {
    const address = typeof input === "string" ? input : input.url;
    window.__log.push({ address, method: init.method || "GET", body: init.body || null });
    const change = patches[address.split("?")[0]];
    if (change?.startsWith("fake:")) return Response.json(await (0, eval)(change.slice(5))(init));
    const response = await real(input, init);
    if (!change || !response.ok) return response;
    return Response.json(await (0, eval)(change)(await response.json()));
  };
})()`;

let control;
let page;
const report = { results: [] };
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""), "headless browser");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const endpoint = "http://127.0.0.1:" + port + "/json/list";
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url.startsWith(url)), url);
  page = await connect(target.webSocketDebuggerUrl);
  await page.send("Page.enable");
  await page.send("Page.setBypassCSP", { enabled: true });
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }
  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";
  const visible = (selector) => evalPage(`(() => { const n = ${$(selector)}; return Boolean(n && n.getClientRects().length && !n.closest("[hidden]")); })()`);
  const text = (selector) => evalPage(`(${$(selector)}?.textContent || "").trim()`);
  const calls = (pattern) => evalPage(`window.__log.filter(({ address }) => new RegExp(${JSON.stringify(pattern)}).test(address)).length`);
  const pass = (arm, detail) => { report.results.push(arm); console.error(`RESULT ${arm} pass ${detail}`); };

  let injected;
  async function open(patches = {}, hash = "#models") {
    if (injected) await page.send("Page.removeScriptToEvaluateOnNewDocument", { identifier: injected });
    ({ identifier: injected } = await page.send("Page.addScriptToEvaluateOnNewDocument", { source: wrapper(patches) }));
    await page.send("Page.navigate", { url: "about:blank" });
    await wait(() => evalPage("location.href === 'about:blank' && document.readyState === 'complete'").catch(() => false), "blank page");
    await page.send("Page.navigate", { url: url + hash });
    await wait(() => evalPage("document.readyState === 'complete' && Array.isArray(window.__log)").catch(() => false), "page load");
    await wait(async () => await calls("^/api/status$") > 0 && await calls("^/api/catalog$") > 0, "status and catalog", 30_000);
    await wait(() => evalPage(`document.querySelectorAll("#model-list .catalog-row").length > 0`), "catalog rows", 30_000);
    await delay(300);
  }
  const clickRow = (profile) => evalPage(`(() => { const row = ${$(`#model-list .catalog-row[data-profile="${profile}"]`)};
    if (!row) return false; row.click(); return true; })()`);

  // 1. All groups a family under one header; its rows say what sets them apart, and no row shows a file name.
  await open();
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  await wait(() => evalPage(`[...document.querySelectorAll("#model-list h3.catalog-family")].some((h) => h.textContent === "Mistral Medium 3.5 128B")`),
    "Mistral family header");
  const mistral = await evalPage(`(() => {
    const head = [...document.querySelectorAll("#model-list h3.catalog-family")].find((h) => h.textContent === "Mistral Medium 3.5 128B");
    const rows = [];
    for (let n = head.nextElementSibling; n && n.matches(".catalog-row.in-family"); n = n.nextElementSibling)
      rows.push({ profile: n.dataset.profile, label: n.querySelector("strong").textContent, tip: n.title });
    return rows; })()`);
  const labels = Object.fromEntries(mistral.map((row) => [row.profile, row.label]));
  assert.equal(labels["mistral-medium-35-4card"], "Recommended", JSON.stringify(mistral));
  assert.equal(labels["mistral-medium-35-4card-eagle"], "EAGLE drafter");
  assert.equal(labels["mistral-medium-35-4card-vision"], "pictures");
  assert.equal(mistral[0].profile, "mistral-medium-35-4card", "the recommended profile leads its family");
  assert.equal(mistral.find((row) => row.profile === "mistral-medium-35-4card-eagle").tip, "Mistral Medium 3.5 128B · EAGLE drafter");
  const raw = await evalPage(`[...document.querySelectorAll("#model-list .catalog-row")].filter((row) =>
    row.querySelector("strong").textContent === (row.dataset.profile || "").split("/").pop()).map((row) => row.dataset.profile)`);
  assert.deepEqual(raw.filter((name) => name !== "sandbox"), []);
  pass("family-groups", `${mistral.length} Mistral rows: ${mistral.map((row) => row.label).join(", ")}`);

  // 2. A pipeline profile shows its serve-pipe command with Copy, not load controls it can't use. Its model is
  // marked on this PC at a path with a quote in it.
  await open({ "/api/catalog": `(c) => { for (const p of c.profiles) if (p.profile === "experimental/qwen4-35b-pp2tp2")
    p.entries[0].detected = "C:\\\\Bob's models\\\\q.rad"; return c; }` });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow("experimental/qwen4-35b-pp2tp2"), "the pipeline profile lists in All");
  await wait(() => visible("#pipeline-command"), "pipeline command");
  const command = await text("#pipeline-command-text");
  assert.match(command, /^\.\\tools\\serve-pipe\.ps1 -Profile experimental\\qwen4-35b-pp2tp2 -First 3,6 -Last 9,32 -Model /, command);
  assert(command.endsWith(" -Model 'C:\\Bob''s models\\q.rad'"), "the detected file, quoted for PowerShell");
  assert(!(await visible("#start")) && !(await visible("#review-download")) && !(await visible("#launch .load-options")));
  assert.match(await text("#load-blocked"), /^This pipeline profile runs on two GPU pairs/);
  assert.equal(await evalPage(`[...${$("#pipeline-command")}.querySelectorAll("button")].map((b) => b.textContent).join()`), "Copy command");
  pass("pipeline-command", command);

  // 3. Short buttons and GPU summary, the full text in their tooltips. MiniCPM is marked on this PC.
  const detected = `(c) => { for (const p of c.profiles) if (p.profile === "minicpm5-2b-1card") {
    p.entries[0].detected = "C:\\\\fake\\\\minicpm5-2b-iq8r.rad"; p.entries[0].detected_bytes = ${3.04 * 1024 ** 3}; }
    return c; }`;
  await open({ "/api/catalog": detected });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow("minicpm5-2b-1card"), "MiniCPM lists");
  await wait(() => visible("#start"), "Load button");
  const start = await evalPage(`({ text: ${$("#start")}.textContent, title: ${$("#start")}.title })`);
  assert.equal(start.text, "Load", JSON.stringify(start));
  assert.equal(start.title, "Load MiniCPM5-2B");
  await evalPage(`${$("#device-picker")}.open = true`);
  await evalPage(`(() => { const input = ${$("#buses")}; input.value = "9"; input.dispatchEvent(new Event("input")); })()`);
  await delay(200);
  const gpu = await evalPage(`({ text: ${$("#selected-devices")}.textContent, title: ${$("#selected-devices")}.title })`);
  assert.match(gpu.text, /R9700 · bus 9 · 31\.9 GiB/, JSON.stringify(gpu));
  assert.doesNotMatch(gpu.text, /AMD Radeon AI PRO|PCI bus/);
  assert.match(gpu.title, /AMD Radeon AI PRO R9700 · PCI bus 9/);
  pass("short-buttons", `${start.text} (${start.title}); ${gpu.text}`);

  // 4. One scan line: the scope is in its tooltip, not a line of its own; a cancelled scan says what's shown.
  const scan = (phase) => `fake:() => ({ phase: "${phase}", scope: "known", roots: ["D:\\\\models\\\\hf"], folders: 12, found: 3,
    folder: "D:\\\\models\\\\hf\\\\a", cancelling: false })`;
  await open({ "/api/model-scan": scan("scanning") });
  await wait(() => visible("#scan-progress"), "scan line");
  assert(!(await visible("#scan-scope")));
  assert.match(await text("#scan-progress"), /^Scanning D:\\models\\hf\\a · 12 folders · 3 local models$/);
  assert.match(await evalPage(`${$("#scan-progress")}.title`), /^Scan scope: .*D:\\models\\hf$/);
  await open({ "/api/model-scan": scan("cancelled") });
  await wait(async () => (await text("#scan-progress")) === "Scan cancelled · last catalog shown", "cancelled line");
  pass("scan-line", "scope in the tooltip; cancelled line");

  // 5. Glossary marks sit beside their fields; no separate terms row.
  assert(!(await evalPage(`Boolean(${$("#load-settings .terms")})`)));
  for (const [field, term] of [["context", "context"], ["parallel", "parallel"], ["drafting", "drafting"]]) {
    assert(await evalPage(`Boolean(${$(`#${field}`)}.closest("label").querySelector('[data-glossary="${term}"]'))`), field);
  }
  pass("glossary-inline", "context, parallel, drafting");

  // 6. History and Recent chats show model titles; a chat whose model is on this PC loads it and continues.
  const now = Date.now();
  const sessions = [
    { id: "s1", title: "Summarize the meeting notes from Thursday", model: "minicpm5-2b", updated: now - 60e3 },
    { id: "s2", title: "Summarize the meeting notes from Monday", model: "minicpm5-2b", updated: now - 3 * 86400e3 },
  ];
  const savedChat = { id: "s2", title: sessions[1].title, model: "minicpm5-2b", local: true, resumable: true, provider: "brilliance",
    messages: [{ id: "m1", role: "user", text: "Summarize the notes.", time: now }], events: [] };
  const launchFake = `fake:async () => { window.__launched = true; return { ok: true }; }`;
  const ready = `(s) => !window.__launched ? s : { ...s, stage: "ready", ready: true, message: "", generation: s.generation + 1,
    can_start: false, can_stop: true, models: ["minicpm5-2b"], active: { profile: "minicpm5-2b-1card", model: "minicpm5-2b",
      title: "MiniCPM5-2B", requested_buses: [3], port: 8000, devices: [], model_vram: null, chat_model: "minicpm5-2b", monitor: "",
      monitor_key: "" } }`;
  await open({
    "/api/catalog": detected, "/api/status": ready, "/api/launch": launchFake,
    "/api/model-memory-estimate": "fake:() => ({ ok: true })",
    "/api/goose/history": `fake:() => (${JSON.stringify({ sessions, days: 30, limit: 200 })})`,
    "/api/goose/history/detail": `fake:() => (${JSON.stringify(savedChat)})`,
    "/api/chat/resume": "fake:() => ({ ok: true })",
  }, "#chat");
  await wait(() => evalPage(`document.querySelectorAll('[data-sandbox-mount="recent"] button').length === 2`), "recent chats");
  const chip = await evalPage(`(() => { const b = document.querySelector('[data-sandbox-mount="recent"] button');
    return { first: b.firstElementChild?.className, text: b.textContent, title: b.title }; })()`);
  assert.equal(chip.first, "recent-time", JSON.stringify(chip));
  assert.match(chip.title, /^Summarize the meeting notes from Thursday · MiniCPM5-2B · /);
  await evalPage(`${$("#open-history")}.click()`);
  await wait(() => evalPage(`document.querySelectorAll("#history-list button").length === 2`), "history rows");
  const row = await evalPage(`${$('#history-list button[data-chat="s2"] small')}.textContent`);
  assert.match(row, /^MiniCPM5-2B · /, row);
  assert.doesNotMatch(row, /minicpm5-2b/);
  pass("history-titles", `${chip.text} | ${row}`);

  await evalPage(`${$('#history-list button[data-chat="s2"]')}.click()`);
  await wait(() => visible("#history-load-model"), "load and continue");
  const action = await evalPage(`({ text: ${$("#history-load-model")}.textContent, cls: ${$("#history-load-model")}.className,
    resume: ${$("#resume-chat")}.className, model: ${$("#saved-model")}.textContent })`);
  assert.equal(action.text, "Load MiniCPM5-2B and continue", JSON.stringify(action));
  assert.equal(action.cls, "primary");
  assert.equal(action.resume, "secondary");
  assert.equal(action.model, "Load MiniCPM5-2B to continue this chat.");
  await evalPage(`${$("#history-load-model")}.click()`);
  await wait(() => calls("^/api/launch$"), "launch", 45_000);
  const launched = await evalPage(`JSON.parse(window.__log.find(({ address }) => address === "/api/launch").body)`);
  assert.equal(launched.profile, "minicpm5-2b-1card");
  await wait(() => calls("^/api/chat/resume$"), "resume after ready", 20_000);
  const resumed = await evalPage(`JSON.parse(window.__log.find(({ address }) => address === "/api/chat/resume").body)`);
  assert.equal(resumed.id, "s2");
  assert.equal(await evalPage("location.hash"), "#chat");
  pass("history-load-continue", `launch ${launched.profile}, then resume ${resumed.id}`);

  report.launch_calls = await calls("^/api/launch$");
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
