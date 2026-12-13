import { chart, tile, tiles } from "./charts.js";
import { esc, getJson, latestOnly, markBusy, on, pageRoot, postJson, startPage, updateView } from "./core.js";
import { badge, bytes, clock, duration, fromSeconds, levelBelow, moment, percent, tipMarkup } from "./format.js";

const REFRESH_MS = 10000;
const ACTION_SETTLE_MS = 1500;
const LEVELS = [
  ["all", "All"],
  ["warn", "Warnings"],
  ["error", "Errors"],
];
const HISTORY_COLORS = { cpu: "#fabd2f", memory: "#83a598", temperature: "#d3869b" };
const CPU_LEVELS = [60, 85];
const MEMORY_LEVELS = [70, 90];
const DISK_LEVELS = [80, 90];
const TEMPERATURE_LEVELS = [70, 80];
const SERVICE_LEVELS = { active: "good", failed: "bad", inactive: "bad" };

const requested = new URLSearchParams(location.search).get("level");
const state = {
  data: null,
  level: LEVELS.some(([value]) => value === requested) ? requested : "all",
  query: "",
  pinned: true,
  scrolledToLogs: false,
  actionError: "",
};
const load = latestOnly((level) => getJson(`/api/system${level === "all" ? "" : `?level=${level}`}`));

async function refresh() {
  const data = await load(state.level);
  if (!data) return;
  state.data = data;
  draw();
}

function draw() {
  const { health, history, services, logs } = state.data;
  if (!document.getElementById("system-logs")) {
    updateView(
      pageRoot,
      `<section class="panel"><div class="panel-head"><h2>Robot</h2></div><div id="system-health"></div></section>
      <section class="panel"><div class="panel-head"><h2>Last 24 hours</h2></div><div id="system-history"></div></section>
      <section class="panel"><div class="panel-head"><h2>Services</h2></div><div id="system-services"></div></section>
      <section class="panel" id="logs-panel">
        <div class="panel-head"><h2>Logs</h2></div>
        <div class="panel-tools">
          <label class="search"><input id="log-search" type="search" placeholder="Filter log lines"></label>
          <div class="range" id="log-levels" role="group" aria-label="Log severity"></div>
        </div>
        <div class="logs" id="system-logs"></div>
      </section>`,
    );
  }
  updateView(document.getElementById("system-health"), healthMarkup(health));
  updateView(document.getElementById("system-history"), historyMarkup(history));
  updateView(document.getElementById("system-services"), servicesMarkup(services));
  updateView(
    document.getElementById("log-levels"),
    LEVELS.map(([value, label]) => `<button type="button" data-level="${value}" aria-pressed="${value === state.level}">${label}</button>`).join(""),
  );
  drawLogs(logs);
}

function healthMarkup(health) {
  const memory = health.memory;
  const memoryPercent = memory.total ? (100 * memory.used) / memory.total : null;
  const diskPercent = health.disk?.total ? (100 * health.disk.used) / health.disk.total : null;
  return tiles([
    tile("CPU", percent(health.cpu_percent), { level: levelBelow(health.cpu_percent, ...CPU_LEVELS), hint: health.load ? `Load ${health.load.join(" ")}` : "" }),
    tile("Memory", bytes(memory.used), { level: levelBelow(memoryPercent, ...MEMORY_LEVELS), hint: `${bytes(memory.total)} total, ${bytes(memory.swap_used)} swap` }),
    tile("Disk", bytes(health.disk?.used), { level: levelBelow(diskPercent, ...DISK_LEVELS), hint: `${bytes(health.disk?.total)} total` }),
    tile("Temperature", health.temperature_c === null ? "n/a" : `${health.temperature_c} °C`, { level: levelBelow(health.temperature_c, ...TEMPERATURE_LEVELS) }),
    tile("Uptime", duration(fromSeconds(health.uptime_seconds))),
  ]) + (health.interfaces.length
    ? `<table><thead><tr><th>Network</th><th>Address</th><th>MAC</th></tr></thead><tbody>
      ${health.interfaces.map((item) => `<tr><td>${esc(item.name)}</td><td class="mono">${esc(item.address)}</td><td class="mono muted">${esc(item.mac || "")}</td></tr>`).join("")}
    </tbody></table>`
    : "");
}

function historyMarkup(history) {
  const samples = history.samples.map((sample) => ({ ...sample, at: sample.at_s * 1000 }));
  const memory = samples.map((sample) => ({ at: sample.at, used_percent: sample.memory_total ? (sample.memory_used / sample.memory_total) * 100 : null }));
  const end = history.until_s * 1000;
  const span = history.span_s * 1000;
  const axis = { start: end - span, end };
  const xLabels = [`${duration(span)} ago`, "", "now"];
  const readings = samples.map((sample) => sample.temperature_c).filter((value) => value !== null);
  const card = (label, color, series, key, options) => {
    const latest = series.length ? series[series.length - 1][key] : null;
    return `<article class="chart-card">
      <div class="chart-card-head"><span class="swatch" style="--swatch:${color}"></span><h3>${esc(label)}</h3><span class="chart-value">${latest === null || latest === undefined ? "" : esc(options.format(latest))}</span></div>
      ${chart(series, key, color, {
        height: 90,
        time: axis,
        maxGap: history.interval_s * 2000,
        xLabels,
        format: options.format,
        min: options.min,
        max: options.max,
        yLabels: options.yLabels,
        empty: "No samples yet.",
        tip: (point, value) => tipMarkup(options.format(value), clock(point.at)),
      })}
    </article>`;
  };
  const celsius = (value) => `${Number(value).toFixed(1)} °C`;
  return `<div class="chart-grid">
    ${card("CPU", HISTORY_COLORS.cpu, samples, "cpu_percent", { max: 100, format: percent, yLabels: ["100%", "50%", "0%"] })}
    ${card("Memory", HISTORY_COLORS.memory, memory, "used_percent", { max: 100, format: percent, yLabels: ["100%", "50%", "0%"] })}
    ${card("Temperature", HISTORY_COLORS.temperature, samples, "temperature_c", readings.length ? { min: Math.floor(Math.min(...readings)) - 2, max: Math.ceil(Math.max(...readings)) + 2, format: celsius } : { format: celsius })}
  </div>`;
}

function servicesMarkup(services) {
  const process = services.assistant.process;
  const row = (name, unit, process) => `<tr><td>${esc(name)}</td><td>${badge(unit.state, SERVICE_LEVELS[unit.state] || "warn")}</td><td class="muted">${esc(unit.substate)}</td><td class="num muted">${process ? esc(bytes(process.rss_bytes)) : ""}</td><td class="num muted">${process ? esc(percent(process.cpu_percent)) : ""}</td></tr>`;
  return `<table><thead><tr><th>Service</th><th>State</th><th></th><th class="num">Memory</th><th class="num">CPU</th></tr></thead><tbody>
      ${row("Assistant", services.assistant, process)}
      ${row("Reachy daemon", services.reachy, null)}
    </tbody></table>
    <div class="actions service-actions">
      <button class="action" data-action="wake"${services.privacy === "on" ? ' disabled title="Privacy mode is on"' : ""}>Wake</button>
      <button class="action" data-action="sleep">Sleep</button>
      <button class="action danger" data-action="restart">Restart</button>
      <span class="bad" id="action-error">${esc(state.actionError)}</span>
    </div>`;
}

function drawLogs(logs) {
  const root = document.getElementById("system-logs");
  const previous = root.scrollTop;
  const needle = state.query.toLowerCase();
  const lines = logs.entries
    .filter((entry) => !needle || `${entry.level} ${entry.service} ${entry.message}`.toLowerCase().includes(needle))
    .map(logLine)
    .join("");
  const error = logs.error ? `<div class="log-line error"><span></span><span></span><span class="log-message">${esc(logs.error)}</span></div>` : "";
  updateView(root, error + (lines || (logs.error ? "" : '<div class="log-line">No log lines.</div>')));
  root.scrollTop = state.pinned ? root.scrollHeight : previous;
  if (!state.scrolledToLogs && location.hash === "#logs") {
    state.scrolledToLogs = true;
    document.getElementById("logs-panel").scrollIntoView();
  }
}

function logLine(entry) {
  const source = entry.source ? entry.source.split(".").pop().replace(/^_/, "") : "";
  return `<div class="log-line ${esc(entry.level)}">
    <span class="log-time" title="${esc(moment(fromSeconds(entry.at_s)))}">${esc(clock(fromSeconds(entry.at_s)))}</span>
    <span class="log-level">${esc(entry.level || "info")}</span>
    <span class="log-message">${esc(entry.message)}</span>
    <span class="log-service" title="${esc(entry.source)}">${esc(entry.service === "assistant" ? source : `${entry.service} ${source}`)}</span>
  </div>`;
}

on(pageRoot, "input", "#log-search", (event) => {
  state.query = event.target.value;
  if (state.data) drawLogs(state.data.logs);
});

on(pageRoot, "click", "button[data-level]", (_event, button) => {
  state.level = button.dataset.level;
  const url = new URL(location.href);
  if (state.level === "all") url.searchParams.delete("level");
  else url.searchParams.set("level", state.level);
  url.hash = "logs";
  history.replaceState(null, "", url);
  markBusy(document.getElementById("system-logs"), refresh).catch(() => {});
});

on(pageRoot, "click", "button[data-action]", (_event, button) => {
  markBusy(button, async () => {
    await postJson(`/api/system/${button.dataset.action}`);
    state.actionError = "";
    await new Promise((resolve) => setTimeout(resolve, ACTION_SETTLE_MS));
    await refresh();
  }).catch((error) => {
    state.actionError = error.message;
    if (state.data) draw();
  });
});

pageRoot.addEventListener(
  "scroll",
  (event) => {
    if (event.target.id !== "system-logs") return;
    const logs = event.target;
    state.pinned = logs.scrollHeight - logs.scrollTop - logs.clientHeight < 8;
  },
  { capture: true, passive: true },
);

startPage(refresh, { refreshMs: REFRESH_MS });
