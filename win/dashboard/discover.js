// Discover: Hugging Face lists of Radiance .rad containers in Local Models (discover.py).
// Hugging Face is asked only when the section opens or Refresh is pressed. Every Hub value is
// shown with textContent; nothing from a model card is rendered.
import { json, openDiscoverDownload, preferences } from "./dashboard.js";

const $ = (id) => document.getElementById(id);
const section = $("discover");
const list = $("discover-list");
const status = $("discover-status");
const refreshButton = $("discover-refresh");
const tabs = [...document.querySelectorAll("[data-discover-list]")];
const names = { downloads: "Most downloaded", likes: "Most liked" };
const view = { list: "downloads", data: null, loadedAt: 0, request: 0, loading: false };

const gib = (bytes) => `${(bytes / 1024 ** 3).toLocaleString(undefined, { maximumFractionDigits: 1 })} GiB`;
const number = (value) => Number(value).toLocaleString();
const plural = (count, word) => `${number(count)} ${word}${count === 1 ? "" : "s"}`;

function say(message, error = false) {
  // One write per change, so screen readers hear each state once.
  if (status.textContent !== message) status.textContent = message;
  status.classList.toggle("error", error);
}

function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function day(value) {
  const date = value ? new Date(value) : null;
  return date && !Number.isNaN(date.valueOf())
    ? date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "unknown";
}

const badgeText = {
  fits: "Fits your cards",
  "needs-more": "Needs more cards or VRAM",
  unsupported: "Architecture not supported in this Brilliance",
  unknown: "Fit unknown",
};

function fitHint(row) {
  const fit = row.fit;
  const parts = [];
  if (fit.need_bytes != null) parts.push(`about ${gib(fit.need_bytes)} needed`);
  if (fit.cards) parts.push(`${gib(fit.vram_bytes)} VRAM on ${plural(fit.cards, "card")}`);
  else parts.push("no discrete card detected");
  if (fit.source === "profile") parts.push(`the shipped profile uses ${plural(fit.cards_needed, "card")}`);
  else if (fit.state === "fits" && fit.cards_needed) parts.push(`${plural(fit.cards_needed, "card")} by this rule`);
  if (fit.reason) parts.push(fit.reason.replace(/\.$/, ""));
  return parts.join(" · ");
}

function renderRow(row) {
  const item = add(list, "li", "", "discover-row");
  const head = add(item, "div", "", "discover-head");
  add(head, "strong", row.id, "discover-repo");
  const badge = add(head, "span", badgeText[row.badge] || badgeText.unknown, "discover-badge");
  badge.dataset.badge = row.badge;
  badge.title = "A hint, not a promise. Size: file size × 1.1 + 2 GiB against your cards' VRAM. " +
    "Architecture: from the repo and file names and Hugging Face tags.";
  const file = [row.file, row.bytes == null ? "size unknown" : gib(row.bytes)];
  if (row.parts) file.push(`${row.parts} parts, joined after download`);
  if (row.containers > 1) file.push(`${row.containers - 1} more in the repo`);
  add(item, "p", file.join(" · "), "discover-file");
  add(item, "p", `${plural(row.downloads, "download")} (30 days) · ${plural(row.likes, "like")} · updated ${day(row.modified)}`,
    "hint discover-stats");
  add(item, "p", `Architecture: ${row.family || "unknown"}${row.architecture === "unsupported" ? " (no plugin in this build)" : ""} · Hint: ${fitHint(row)}`,
    "hint discover-hint");
  const provenance = row.action.mode === "profile" ? "Brilliance profile available" :
    row.action.mode === "community" ? "Community container, not tested with Brilliance" : "";
  if (provenance) add(item, "p", provenance, `discover-provenance ${row.action.mode}`);
  if (row.action.unavailable) {
    add(item, "p", row.action.reason, "hint discover-reason");
    return;
  }
  const actions = add(item, "div", "", "discover-actions");
  const hub = add(actions, "a", "Open on Hugging Face ↗", "button-link quiet");
  hub.href = row.url;
  hub.target = "_blank";
  hub.rel = "noreferrer";
  const download = add(actions, "button", "", row.action.mode === "community" ? "secondary" : "primary");
  download.type = "button";
  download.textContent = row.action.mode === "community" ? "Download (untested)…" :
    row.action.mode === "profile" && row.action.detected ? `Select ${row.action.title}` : "Download…";
  download.setAttribute("aria-label", `${download.textContent.replace("…", "")}: ${row.id}`);
  download.disabled = !row.action.mode;
  if (!row.action.mode) {
    const reason = add(item, "p", row.action.reason, "hint discover-reason");
    reason.id = `discover-reason-${view.list}-${list.childElementCount}`;
    download.setAttribute("aria-describedby", reason.id);
  }
  download.addEventListener("click", () => void openDiscoverDownload(row));
}

function render() {
  list.replaceChildren();
  list.setAttribute("aria-label", names[view.list]);
  for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.discoverList === view.list));
  const data = view.data;
  if (!data) return;
  const rows = data.lists?.[view.list] || [];
  for (const row of rows) renderRow(row);
  if (!rows.length && !data.error) add(list, "li", "Hugging Face returned no repos with a .rad container.", "hint");
  $("discover-updated").textContent = data.fetched ?
    `Last updated ${new Date(data.fetched * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}` +
      (data.stale ? " (saved copy)" : "") + (data.partial ? " · some requests failed, so the lists may be incomplete" : "") : "";
}

async function load(force = false) {
  if (section.hidden || !section.open) return;
  const ttl = (view.data?.ttl || 3600) * 1000;
  if (!force && view.data && !view.data.error && Date.now() - view.loadedAt < ttl) return;
  const request = ++view.request;
  view.loading = true;
  refreshButton.disabled = true;
  section.setAttribute("aria-busy", "true");
  say(force ? "Refreshing from Hugging Face…" : "Loading from Hugging Face…");
  try {
    const data = await json(force ? "/api/discover/refresh" : "/api/discover", force ? {} : undefined, 45_000);
    if (request !== view.request) return;
    if (data.hidden) {
      section.hidden = true;
      return;
    }
    view.data = data;
    view.loadedAt = Date.now();
    render();
    if (data.error) say(data.error, true);
    else say(`${names[view.list]}: ${plural(data.lists[view.list].length, "repo")}.`);
  } catch (error) {
    if (request !== view.request) return;
    say(`Discover is unavailable: ${error instanceof Error ? error.message : String(error)}. Local models are not affected.`, true);
  } finally {
    if (request === view.request) {
      view.loading = false;
      refreshButton.disabled = false;
      section.removeAttribute("aria-busy");
    }
  }
}

section.addEventListener("toggle", () => {
  if (section.open) void load();
  else {
    // A reply that arrives after closing is dropped; the next opening asks again (the server caches).
    view.request++;
    view.loading = false;
    refreshButton.disabled = false;
    section.removeAttribute("aria-busy");
  }
});
refreshButton.addEventListener("click", () => void load(true));
for (const tab of tabs) {
  tab.addEventListener("click", () => {
    view.list = tab.dataset.discoverList;
    render();
    if (view.data && !view.loading && !view.data.error) {
      say(`${names[view.list]}: ${plural(view.data.lists[view.list].length, "repo")}.`);
    }
  });
}
document.addEventListener("brilliance:discover-setting", ({ detail }) => {
  section.hidden = detail.hidden;
  if (detail.hidden) section.open = false;
});
void preferences.then((saved) => { section.hidden = saved?.preferences.discover_hidden === true; });
