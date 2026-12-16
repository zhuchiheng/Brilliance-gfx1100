// Discover in Local Models, driven in headless Chromium (dashboard_discover_test.py).
// The Dashboard behind it answers Hub requests from recorded fixtures; the page's fetch is wrapped
// so a reply can be held, failed or replaced.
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
  "--window-size=1220,900", "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label, timeout = 12_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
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

let control;
let page;
const report = { results: [] };
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""), "headless browser");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const endpoint = "http://127.0.0.1:" + port + "/json/list";
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url === url), url);
  page = await connect(target.webSocketDebuggerUrl);

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }
  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";
  const hold = (pattern) => evalPage("window.__hold(" + JSON.stringify(pattern) + ")");
  const held = (pattern) => evalPage("window.__waiting(" + JSON.stringify(pattern) + ")");
  const release = (pattern, fail = false) => evalPage("window.__release(" + JSON.stringify(pattern) + ", " + fail + ")");
  const calls = (pattern) => evalPage(`window.__log.filter(({ address }) => new RegExp(${JSON.stringify(pattern)}).test(address)).length`);
  const rows = () => evalPage(`[...${$("#discover-list")}.querySelectorAll(".discover-row")].length`);
  const pass = (arm, detail) => { report.results.push(arm); console.error(`RESULT ${arm} pass ${detail}`); };

  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  await wait(() => evalPage("document.readyState === 'complete' && Boolean(" + $("#discover") + ")"), "Dashboard");
  await evalPage(`(() => {
    const real = window.fetch.bind(window);
    const holds = new Map();
    window.__log = [];
    window.__replace = new Map();
    window.__hold = (pattern) => holds.set(pattern, []);
    window.__waiting = (pattern) => holds.get(pattern)?.length || 0;
    window.__release = (pattern, fail) => {
      const waiting = holds.get(pattern) || [];
      holds.delete(pattern);
      for (const resume of waiting) resume(fail);
      return waiting.length;
    };
    window.fetch = async (input, init = {}) => {
      const address = typeof input === "string" ? input : input.url;
      window.__log.push({ address, method: init.method || "GET", body: init.body || null });
      for (const [pattern, waiting] of holds) {
        if (new RegExp(pattern).test(address)) {
          if (await new Promise((resume) => waiting.push(resume))) throw new TypeError("Failed to fetch");
          break;
        }
      }
      for (const [pattern, reply] of window.__replace) {
        if (new RegExp(pattern).test(address)) {
          if (reply === "offline") throw new TypeError("Failed to fetch");
          return Response.json(reply);
        }
      }
      return real(input, init);
    };
  })()`);

  // 1. Nothing asks for Discover until the section opens.
  await evalPage("location.hash = '#models'");
  await wait(() => evalPage("!" + $("#models") + ".hidden && !" + $("#discover") + ".hidden"), "Discover shown");
  await delay(400);
  assert.equal(await calls("^/api/discover"), 0, "Discover asked before it was opened");
  assert.equal(await evalPage($("#discover") + ".open"), false);

  // 2. A reply that arrives after the section closes is dropped.
  await hold("^/api/discover$");
  await evalPage($("#discover > summary") + ".click()");
  await wait(() => held("^/api/discover$"), "held Discover read");
  assert.equal(await evalPage($("#discover") + ".getAttribute('aria-busy')"), "true");
  assert.match(await evalPage($("#discover-status") + ".textContent"), /Loading from Hugging Face/);
  await evalPage($("#discover > summary") + ".click()");
  await release("^/api/discover$");
  await delay(300);
  assert.equal(await rows(), 0, "a reply for a closed section rendered");
  pass("discover-stale-guard", "closed-section reply dropped");

  // 3. Opening loads both lists; the live region says so once.
  await evalPage(`window.__announcements = [];
    new MutationObserver(() => window.__announcements.push(${$("#discover-status")}.textContent))
      .observe(${$("#discover-status")}, { childList: true, characterData: true, subtree: true })`);
  await evalPage($("#discover > summary") + ".click()");
  await wait(async () => await rows() === 10, "ten Most downloaded rows");
  assert.equal(await evalPage($("#discover") + ".hasAttribute('aria-busy')"), false);
  assert.match(await evalPage($("#discover-status") + ".textContent"), /^Most downloaded: 10 repos\.$/);
  assert.match(await evalPage($("#discover-updated") + ".textContent"), /^Last updated /);
  const announcements = await evalPage("window.__announcements");
  assert.equal(new Set(announcements).size, announcements.length, "duplicate live-region writes");
  const downloaded = await evalPage(`[...document.querySelectorAll("#discover-list .discover-repo")].map((n) => n.textContent)`);
  await evalPage($('[data-discover-list="likes"]') + ".click()");
  assert.equal(await evalPage($('[data-discover-list="likes"]') + ".getAttribute('aria-pressed')"), "true");
  assert.equal(await evalPage($("#discover-list") + ".getAttribute('aria-label')"), "Most liked");
  const liked = await evalPage(`[...document.querySelectorAll("#discover-list .discover-repo")].map((n) => n.textContent)`);
  assert.equal(liked.length, 10);
  assert.notDeepEqual(liked, downloaded);
  // Every row: repo, file and size, stats, a badge with its hint, a Hub link and a Download button.
  const shape = await evalPage(`[...document.querySelectorAll("#discover-list .discover-row")].map((row) => ({
    badge: row.querySelector(".discover-badge")?.title.startsWith("A hint, not a promise"),
    file: /\\.rad · /.test(row.querySelector(".discover-file").textContent),
    stats: /downloads? \\(30 days\\) · .*likes? · updated /.test(row.querySelector(".discover-stats").textContent),
    hub: row.querySelector("a")?.href.startsWith("https://huggingface.co/") && row.querySelector("a").target === "_blank",
    button: row.querySelector("button")?.type === "button",
    reason: !row.querySelector("button").disabled || Boolean(row.querySelector(".discover-reason") &&
      row.querySelector("button").getAttribute("aria-describedby") === row.querySelector(".discover-reason").id),
  }))`);
  for (const row of shape) assert.deepEqual(row, { badge: true, file: true, stats: true, hub: true, button: true, reason: true });
  await evalPage($('[data-discover-list="downloads"]') + ".click()");
  pass("discover-lists", "10 most downloaded and 10 most liked, each row complete");

  // 4. Hub text is shown as text, never as markup.
  const hostile = "<img src=x onerror=window.__pwned=1>";
  const reply = await evalPage(`(async () => {
    const data = await (await fetch("/api/discover", { headers: { "X-Brilliance-Dashboard": "1" } })).json();
    const row = { ...data.lists.downloads[0], id: "evil/${hostile}", file: "${hostile}.rad", family: "${hostile}",
      action: { mode: null, reason: "${hostile}" } };
    return { ...data, lists: { downloads: [row], likes: [] } };
  })()`);
  await evalPage(`window.__replace.set("^/api/discover/refresh$", ${JSON.stringify(reply)})`);
  await evalPage($("#discover-refresh") + ".click()");
  await wait(async () => await rows() === 1, "hostile fixture row");
  assert.equal(await evalPage(`${$("#discover-list")}.querySelectorAll("img").length`), 0);
  assert.equal(await evalPage("window.__pwned"), undefined);
  assert(await evalPage(`${$("#discover-list .discover-repo")}.textContent.includes("<img")`));
  pass("discover-escaping", "Hub strings rendered as text");

  // 5. Offline: Discover says so and the rest of Local Models keeps working.
  await evalPage(`window.__replace.set("^/api/discover/refresh$", "offline")`);
  await evalPage($("#discover-refresh") + ".click()");
  await wait(() => evalPage($("#discover-status") + ".classList.contains('error')"), "offline message");
  assert.match(await evalPage($("#discover-status") + ".textContent"), /Discover is unavailable: .*Local models are not affected/);
  assert.equal(await evalPage($("#discover-refresh") + ".disabled"), false);
  await evalPage($('[data-filter="all"]') + ".click()");
  await wait(() => evalPage(`${$("#model-list")}.querySelectorAll("[data-profile]").length > 0`), "profiles listed")
    .catch(async (error) => { throw new Error(error.message + ": " + await evalPage(`${$("#model-list")}.textContent + " | " + ${$("#model-info")}.textContent`)); });
  // The server's own offline answer: lists empty, its message shown.
  await evalPage(`window.__replace.set("^/api/discover/refresh$", { hidden: false, fetched: null, stale: false,
    partial: false, ttl: 3600, error: "Couldn't reach Hugging Face. Check your connection and press Refresh. (fixture)",
    lists: { downloads: [], likes: [] } })`);
  await evalPage($("#discover-refresh") + ".click()");
  await wait(() => evalPage($("#discover-status") + ".textContent.startsWith(\"Couldn't reach Hugging Face\")"), "server offline");
  assert.equal(await rows(), 0);
  await evalPage(`window.__replace.clear()`);
  await evalPage($("#discover-refresh") + ".click()");
  await wait(async () => await rows() === 10, "lists back");
  pass("discover-offline", "browser and server offline states; profiles still listed");

  // 6. Layout at desktop width and at 390 px: no horizontal scroll, rows inside the viewport.
  for (const [width, height] of [[1220, 900], [390, 800]]) {
    await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
    await delay(200);
    const box = await evalPage(`(() => {
      ${$("#discover")}.scrollIntoView();
      const rows = [...document.querySelectorAll("#discover-list .discover-row")];
      const right = Math.max(...rows.map((row) => row.getBoundingClientRect().right),
        ...[...document.querySelectorAll("#discover-list button, #discover-list a")].map((n) => n.getBoundingClientRect().right));
      return { scroll: document.documentElement.scrollWidth, inner: innerWidth, right,
        background: getComputedStyle(document.body).backgroundColor };
    })()`);
    assert(box.scroll <= box.inner, `horizontal scroll at ${width}px: ${JSON.stringify(box)}`);
    assert(box.right <= box.inner, `row outside the viewport at ${width}px: ${JSON.stringify(box)}`);
    assert.equal(box.background === "rgb(255, 255, 255)", false, "dark theme expected");
    await page.send("Page.captureScreenshot", { format: "png" }).then(({ data }) => { report[`screenshot_${width}`] = data.length > 0; });
  }
  pass("discover-layout", "1220px and 390px, no horizontal scroll, dark");

  // 7. Community container: the review says it's untested, which profile, size, risk and cleanup.
  const community = `[...document.querySelectorAll("#discover-list .discover-row")]
    .find((row) => row.querySelector(".discover-provenance.community"))`;
  for (const list of ["downloads", "likes"]) {
    await evalPage($(`[data-discover-list="${list}"]`) + ".click()");
    if (await evalPage(`Boolean(${community})`)) break;
  }
  assert(await evalPage(`Boolean(${community})`), "a community row in the fixture lists");
  const chosen = await evalPage(`${community}.querySelector(".discover-repo").textContent`);
  assert.equal(await evalPage(`${community}.querySelector("button").textContent`), "Download (untested)…");
  await evalPage(`${community}.querySelector("button").click()`);
  await wait(() => evalPage($("#download") + ".open"), "community review");
  const review = await evalPage(`({ title: ${$("#download-title")}.textContent, panel: !${$("#download-community")}.hidden,
    profile: ${$("#download-community-profile")}.textContent, size: ${$("#download-community-size")}.textContent,
    risk: ${$("#download-community-risk")}.textContent, confirm: ${$("#confirm-download")}.textContent,
    choice: !${$("#discover-choice")}.hidden, drafting: ${$("#drafting")}.value, draftingLocked: ${$("#drafting")}.disabled,
    request: JSON.parse(window.__log.filter(({ address }) => address === "/api/download-review").at(-1).body) })`);
  assert.equal(review.title, "Review download: community container");
  assert(review.panel && review.choice && review.draftingLocked);
  assert.equal(review.drafting, "off");
  assert(review.profile.includes(chosen) && review.profile.includes("shipped profile"), review.profile);
  assert.match(review.size, /^Download size: [\d.,]+ GiB/);
  assert.match(review.risk, /may fail.*delete/);
  assert.match(review.confirm, /^Download \(untested\) and load with /);
  assert.equal(review.request.discover.repo, chosen);
  assert.equal(review.request.drafting, "off");
  // Cancel: nothing downloads.
  await evalPage($("#close-download") + ".click()");
  await wait(() => evalPage("!" + $("#download") + ".open"), "review cancelled");
  assert.equal(await calls("^/api/launch$"), 0);
  // Choosing the profile's own model again drops the Discover choice.
  await evalPage($("#discover-clear") + ".click()");
  assert(await evalPage($("#discover-choice") + ".hidden && !" + $("#drafting") + ".disabled"));
  pass("discover-community-review", `${chosen}: untested review opened and cancelled`);

  // 8. A repo a shipped profile fetches opens that profile's usual review.
  const exact = `[...document.querySelectorAll("#discover-list .discover-row")]
    .find((row) => row.querySelector(".discover-provenance.profile"))`;
  for (const list of ["downloads", "likes"]) {
    await evalPage($(`[data-discover-list="${list}"]`) + ".click()");
    if (await evalPage(`Boolean(${exact})`)) break;
  }
  const exactRepo = await evalPage(`${exact}.querySelector(".discover-repo").textContent`);
  await evalPage(`${exact}.querySelector("button").click()`);
  await wait(() => evalPage($("#download") + ".open"), "profile review");
  const plain = await evalPage(`({ title: ${$("#download-title")}.textContent, panel: ${$("#download-community")}.hidden,
    files: ${$("#download-files")}.textContent, request: JSON.parse(window.__log.filter(({ address }) =>
      address === "/api/download-review").at(-1).body) })`);
  assert.match(plain.title, /^Review download for /);
  assert(plain.panel, "community warning shown for a shipped profile");
  assert(plain.files.includes(exactRepo), plain.files);
  assert.equal(plain.request.discover, undefined);
  await evalPage($("#close-download") + ".click()");
  await wait(() => evalPage("!" + $("#download") + ".open"), "profile review cancelled");
  assert.equal(await calls("^/api/launch$"), 0);
  pass("discover-profile-review", `${exactRepo}: profile review opened and cancelled`);

  // 9. Keyboard: the list's controls are reachable buttons and links with names.
  const unnamed = await evalPage(`[...document.querySelectorAll("#discover button, #discover a, #discover summary")]
    .filter((node) => !(node.getAttribute("aria-label") || node.textContent.trim()) || node.tabIndex < 0).length`);
  assert.equal(unnamed, 0);
  pass("discover-a11y", "named buttons and links, status live region");

  // 10. Settings: turning Discover off hides it, and on shows it again.
  await evalPage($("#open-settings") + ".click()");
  await wait(() => evalPage($("#settings") + ".open && " + $("#show-discover") + ".checked"), "settings");
  await evalPage($("#show-discover") + ".click()");
  await wait(() => evalPage($("#discover") + ".hidden"), "Discover hidden");
  await evalPage($("#show-discover") + ".click()");
  await wait(() => evalPage("!" + $("#discover") + ".hidden"), "Discover shown again");
  await evalPage($("#settings") + ".close()");
  pass("discover-setting", "opt-out hides and restores the section");

  report.discover_calls = await calls("^/api/discover");
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
