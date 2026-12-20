import { facts } from "./charts.js";
import { esc, getJson, latestOnly, markBusy, on, pageRoot, sendJson, startPage, updateView } from "./core.js";
import { badge, duration, fromSeconds, moment, num } from "./format.js";

const REFRESH_MS = 10000;
const KINDS = {
  heard: { label: "Heard", empty: "Nothing recorded yet.", showsScore: false },
  "false-wakes": { label: "False wakes", empty: "No false wakes kept yet.", showsScore: true },
};

const state = { kind: kindFromHash() || "heard", selected: null };
const loadList = latestOnly((kind) => getJson(`/api/${kind}`));
const loadRecording = latestOnly((kind, id) => getJson(`/api/${kind}/${encodeURIComponent(id)}`));

async function refresh() {
  if (!document.getElementById("recording-list")) {
    updateView(
      pageRoot,
      `<div class="two-col">
        <div class="list-pane">
          <div class="list-head"><div class="range" id="recording-kinds" role="group" aria-label="Recordings"></div></div>
          <div class="item-list" id="recording-list"><div class="loading"><span class="spinner"></span>loading</div></div>
        </div>
        <div class="detail" id="recording-detail"><div class="loading"><span class="spinner"></span>loading</div></div>
      </div>`,
    );
  }
  const kind = state.kind;
  const data = await loadList(kind);
  if (!data || kind !== state.kind) return;
  updateView(
    document.getElementById("recording-kinds"),
    Object.entries(KINDS)
      .map(([name, { label }]) => `<button type="button" data-kind="${name}" aria-pressed="${name === kind}">${label}${name === "false-wakes" && data.false_wake_count ? ` <span class="bad">${num(data.false_wake_count)}</span>` : ""}</button>`)
      .join(""),
  );
  const notice = data.enabled ? "" : `<div class="list-hint">Recording is off. Turn on <span class="mono">stt.recordings.enabled</span> to keep new ones.</div>`;
  const rows = data.recordings
    .map(
      (item) => `<button class="list-item" data-id="${esc(item.id)}" aria-selected="${state.selected === item.id}">
        <span class="item-title"><strong>${esc(item.transcript || "(no words)")}</strong>${KINDS[kind].showsScore ? badge(num(item.score, 2), "bad") : ""}</span>
        <small class="item-meta"><span>${esc(moment(item.started_at))}</span><span>${esc(duration(fromSeconds(item.duration)))}</span></small>
      </button>`,
    )
    .join("");
  updateView(document.getElementById("recording-list"), notice + (rows || `<div class="empty">${KINDS[kind].empty}</div>`));
  if (state.selected) return;
  const initial = idFromHash() || data.recordings[0]?.id;
  if (initial) await show(initial);
  else updateView(detailRoot(), `<div class="empty">Select a recording.</div>`);
}

async function show(id) {
  const kind = state.kind;
  state.selected = id;
  document.querySelectorAll("#recording-list button[data-id]").forEach((button) => button.setAttribute("aria-selected", String(button.dataset.id === id)));
  const recording = await markBusy(detailRoot(), () => loadRecording(kind, id)).catch(() => null);
  if (recording === undefined || state.selected !== id || state.kind !== kind) return;
  updateView(detailRoot(), recording ? recordingMarkup(recording, kind) : `<div class="empty">Recording not found.</div>`);
}

function recordingMarkup(recording, kind) {
  const audio = `/api/${kind}/${encodeURIComponent(recording.id)}/audio`;
  return `<div class="detail-head">
      <div class="detail-title"><h2>${esc(recording.transcript || "(no words)")}</h2></div>
      <span class="actions">
        <a class="action" href="${audio}" download="${esc(recording.id)}.wav" title="${esc(recording.trace_id ? `trace ${recording.trace_id}` : recording.id)}">Download</a>
        <button type="button" class="action danger" data-delete-recording="${esc(recording.id)}">Delete</button>
      </span>
    </div>
    ${facts([
      ["Started", moment(recording.started_at)],
      ["Duration", duration(fromSeconds(recording.duration))],
      ...(KINDS[kind].showsScore ? [["Wake score", num(recording.score, 3)]] : []),
    ])}
    <div class="recording-body"><audio class="recording-audio" controls preload="metadata" src="${audio}"></audio></div>`;
}

function kindFromHash() {
  const kind = location.hash.match(/^#([a-z-]+)\//)?.[1];
  return kind in KINDS ? kind : null;
}

function idFromHash() {
  const prefix = state.kind === "heard" ? "#" : `#${state.kind}/`;
  return location.hash.startsWith(prefix) ? decodeURIComponent(location.hash.slice(prefix.length)) : "";
}

function hashFor(id) {
  return `#${state.kind === "heard" ? "" : `${state.kind}/`}${encodeURIComponent(id)}`;
}

function detailRoot() {
  return document.getElementById("recording-detail");
}

on(pageRoot, "click", "#recording-list button[data-id]", (_event, button) => {
  history.replaceState(null, "", hashFor(button.dataset.id));
  show(button.dataset.id);
});

on(pageRoot, "click", "#recording-kinds button[data-kind]", (_event, button) => {
  if (state.kind === button.dataset.kind) return;
  state.kind = button.dataset.kind;
  state.selected = null;
  history.replaceState(null, "", location.pathname);
  updateView(detailRoot(), `<div class="empty">Select a recording.</div>`);
  markBusy(document.getElementById("recording-list"), refresh).catch(() => {});
});

on(pageRoot, "click", "[data-delete-recording]", (_event, button) => {
  if (!window.confirm("Delete this recording? Its audio and transcript are gone for good.")) return;
  const kind = state.kind;
  markBusy(detailRoot(), async () => {
    await sendJson("DELETE", `/api/${kind}/${encodeURIComponent(button.dataset.deleteRecording)}`);
    state.selected = null;
    history.replaceState(null, "", location.pathname);
    await refresh();
  }).catch((error) => window.alert(error.message));
});

startPage(refresh, { refreshMs: REFRESH_MS });
