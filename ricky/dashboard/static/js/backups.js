import { facts } from "./charts.js";
import { esc, getJson, markBusy, on, pageRoot, postJson, startPage, updateView } from "./core.js";
import { bytes, duration, moment, plural } from "./format.js";

const WATCH_MS = 3000;
const WATCH_LIMIT_MS = 30 * 60 * 1000;
const START_LIMIT_MS = 20 * 1000;
const NOT_STARTED = "Ricky did not start the backup. If you changed the backup settings, restart Ricky.";
const RUN_STATES = {
  ok: { label: "OK", level: "good" },
  failed: { label: "Failed", level: "bad" },
  interrupted: { label: "Interrupted", level: "warn" },
  running: { label: "Running", level: "info" },
};

const state = { status: null, files: null, filesError: "", startedBefore: null, watching: false, actionError: "" };

async function refresh() {
  if (!document.getElementById("backup-status")) {
    updateView(
      pageRoot,
      `<section class="panel" id="backup-status"></section>
      <section class="panel" id="backup-settings"></section>
      <div id="backup-files"></div>`,
    );
  }
  state.status = await getJson("/api/backups");
  draw();
  if (isRunning()) watch();
  await loadFiles();
}

async function loadFiles() {
  state.files = null;
  state.filesError = "";
  drawFiles();
  try {
    state.files = await getJson("/api/backups/files");
  } catch (error) {
    state.filesError = error.message;
  }
  drawFiles();
}

function draw() {
  const status = state.status;
  const last = status.last_run;
  const busy = isRunning() || state.startedBefore !== null;
  const lastState = last ? RUN_STATES[last.status] || { label: last.status, level: "" } : null;
  const took = last?.finished ? new Date(last.finished) - new Date(last.started) : null;
  const action = status.enabled ? `<button type="button" class="action small" id="back-up-now"${busy ? " disabled" : ""}>${busy ? "Backing up" : "Back up now"}</button>` : "";
  const body = status.enabled
    ? facts([
        ["Last backup", last ? moment(last.started) : "Never"],
        ...(took === null ? [] : [["Took", duration(took)]]),
        ["Next backup", status.next_run_at ? moment(status.next_run_at) : "When Ricky starts"],
      ])
    : `<div class="empty">Backups are off. Set <span class="mono">backup.recipients</span> and <span class="mono">backup.destinations</span> to turn them on.</div>`;
  const result = lastState && status.enabled ? `<span class="status"><i class="${lastState.level}"></i>${esc(lastState.label)}</span>` : "";
  const problems = [last?.error, status.error && `The run history could not be read: ${status.error}`, state.actionError].filter(Boolean);
  updateView(
    document.getElementById("backup-status"),
    `<div class="panel-head"><h2>Status</h2>${result}${action}</div>
    ${body}
    ${problems.map((problem) => `<p class="panel-body bad">${esc(problem)}</p>`).join("")}`,
  );
  updateView(
    document.getElementById("backup-settings"),
    `<div class="panel-head"><h2>Settings</h2></div>
    ${facts([
      ["Encrypted to", plural(status.recipient_count, "key", "keys")],
      ["Schedule", `cron ${status.schedule}`],
      ["Kept", `${status.keep} at each destination`],
      ["Contents", status.contents.join(", ")],
    ])}`,
  );
}

function drawFiles() {
  const root = document.getElementById("backup-files");
  if (!state.status.destinations.length) {
    updateView(root, "");
    return;
  }
  if (state.filesError) {
    updateView(root, `<section class="panel"><div class="empty error">${esc(state.filesError)}</div></section>`);
    return;
  }
  const listed = state.files ? new Map(state.files.destinations.map((item) => [item.destination, item])) : new Map();
  updateView(root, state.status.destinations.map((destination) => destinationMarkup(destination, listed.get(destination))).join(""));
}

function destinationMarkup(destination, listed) {
  const count = listed && !listed.error ? `<span class="muted">${esc(plural(listed.backups.length, "backup", "backups"))}</span>` : "";
  let body;
  if (!listed) body = '<div class="loading"><span class="spinner"></span>listing</div>';
  else if (listed.error) body = `<div class="empty error">${esc(listed.error)}</div>`;
  else if (!listed.backups.length) body = '<div class="empty">No backups here yet.</div>';
  else
    body = `<table><thead><tr><th>Made</th><th>File</th><th class="num">Size</th></tr></thead><tbody>
      ${listed.backups.map((backup) => `<tr><td class="nowrap">${esc(backup.created_at ? moment(backup.created_at) : "n/a")}</td><td class="mono">${esc(backup.name)}</td><td class="num nowrap">${esc(bytes(backup.size))}</td></tr>`).join("")}
    </tbody></table>`;
  return `<section class="panel"><div class="panel-head"><h2 class="mono">${esc(destination)}</h2>${count}</div>${body}</section>`;
}

function isRunning() {
  return state.status?.last_run?.status === "running";
}

function watch() {
  if (state.watching) return;
  state.watching = true;
  const started = Date.now();
  const tick = async () => {
    state.status = await getJson("/api/backups").catch(() => state.status);
    const waited = Date.now() - started;
    if (state.startedBefore !== null && state.status.last_run?.started !== state.startedBefore) state.startedBefore = null;
    if (state.startedBefore !== null && waited >= START_LIMIT_MS) {
      state.startedBefore = null;
      state.actionError = NOT_STARTED;
    }
    draw();
    if ((isRunning() || state.startedBefore !== null) && waited < WATCH_LIMIT_MS) {
      setTimeout(tick, WATCH_MS);
      return;
    }
    state.watching = false;
    state.startedBefore = null;
    draw();
    await loadFiles();
  };
  setTimeout(tick, WATCH_MS);
}

on(pageRoot, "click", "#back-up-now", (_event, button) => {
  state.actionError = "";
  markBusy(button, async () => {
    await postJson("/api/backups/run");
    state.startedBefore = state.status.last_run?.started ?? "";
    draw();
    watch();
  }).catch((error) => {
    state.actionError = error.message;
    draw();
  });
});

startPage(refresh);
