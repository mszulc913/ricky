const page = document.body.dataset.page;
const state = { trendAll: false, wakesAll: false, session: null, sessionDetail: null, sessionRows: new Map(), entryIds: new Set(), recording: null, recordingKind: "recordings", playing: null, search: "", memory: "", configSection: "general", configQuery: "", configView: "table", showTimings: true, showTools: true, showThinking: true, showSystem: false, showToolDefs: false, logs: "", logsLevel: "all", logsScrolled: false, logsPinned: true, conversationPinned: true, expandedTopics: new Set(), jobFilter: "" };
const levelButtons = [...document.querySelectorAll("#log-levels button[data-levels]")];
const requestedLevels = new URLSearchParams(location.search).get("levels");
if (levelButtons.some((button) => button.dataset.levels === requestedLevels)) state.logsLevel = requestedLevels;
let configSections = new Map();

const icons = {
  vitals: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  conversations: '<path d="M4 5h16v11H9l-5 4z"/>',
  memory: '<path d="M12 3v6M8 9h8l-1 6H9zM12 15v6"/>',
  system: '<path d="M4 7h16v10H4z"/><path d="M8 11h.01M12 11h.01M16 11h.01"/>',
  config: '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
};

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function icon(name) {
  return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round">${icons[name]}</svg>`;
}

function num(value, digits = 0) {
  if (value === null || value === undefined) return "n/a";
  const number = Number(value);
  return digits ? number.toFixed(digits) : String(Math.round(number));
}

function bytes(value) {
  if (!value) return "n/a";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function ms(value) {
  if (value === null || value === undefined) return "n/a";
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
}

function percent(value) {
  return value === null || value === undefined ? "n/a" : `${Number(value).toFixed(1)}%`;
}

function duration(seconds) {
  return seconds < 3600 ? `${Math.round(seconds / 60)} min` : `${Math.round(seconds / 3600)} h`;
}

function time(value) {
  if (!value) return "n/a";
  return new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function date(value) {
  if (!value) return "n/a";
  const when = new Date(value);
  const today = new Date();
  if (when.toDateString() === today.toDateString()) return `today ${time(value)}`;
  return when.toLocaleDateString([], { month: "short", day: "numeric" });
}

function moment(value) {
  if (!value) return "n/a";
  const day = date(value);
  return day.startsWith("today") ? day : `${day} ${time(value)}`;
}

let pendingRequests = 0;
let refreshTimer;

function refreshState(active) {
  const indicator = document.getElementById("refresh-state");
  if (!indicator) return;
  if (active) {
    pendingRequests += 1;
    clearTimeout(refreshTimer);
    indicator.hidden = false;
    return;
  }
  pendingRequests = Math.max(0, pendingRequests - 1);
  if (pendingRequests === 0) {
    refreshTimer = setTimeout(() => {
      if (pendingRequests === 0) indicator.hidden = true;
    }, 350);
  }
}

async function get(path) {
  refreshState(true);
  try {
    const response = await fetch(path, { headers: { Accept: "application/json" } });
    if (response.status === 401) {
      window.location.href = "/login";
      throw new Error("login required");
    }
    if (!response.ok) throw new Error(await response.text());
    return await response.json();
  } finally {
    refreshState(false);
  }
}

async function markBusy(node, task) {
  const focused = node.contains(document.activeElement) ? document.activeElement : null;
  node._busyCount = (node._busyCount || 0) + 1;
  node.setAttribute("aria-busy", "true");
  node.inert = true;
  try {
    return await task();
  } finally {
    node._busyCount -= 1;
    if (node._busyCount === 0) {
      node.removeAttribute("aria-busy");
      node.inert = false;
      if (focused?.isConnected) focused.focus({ preventScroll: true });
    }
  }
}

function updateView(root, html) {
  const active = document.activeElement;
  const focused = active instanceof HTMLElement && active.id && root.contains(active) ? active : null;
  const details = new Map([...root.querySelectorAll("details[data-key]")].map((node) => [node.dataset.key, node.open]));
  const scrolls = new Map([...root.querySelectorAll("[data-scroll]")].map((node) => [node.dataset.scroll, node.scrollTop]));
  const rootScroll = root.scrollTop;
  root.innerHTML = html;
  root.scrollTop = rootScroll;
  root.querySelectorAll("[data-scroll]").forEach((node) => {
    if (scrolls.has(node.dataset.scroll)) node.scrollTop = scrolls.get(node.dataset.scroll);
  });
  root.querySelectorAll("details[data-key]").forEach((node) => {
    if (details.has(node.dataset.key)) node.toggleAttribute("open", details.get(node.dataset.key));
  });
  if (!focused) return;
  const node = document.getElementById(focused.id);
  if (!node || !root.contains(node)) return;
  node.focus({ preventScroll: true });
  if (typeof node.setSelectionRange === "function" && typeof focused.selectionStart === "number") {
    node.setSelectionRange(focused.selectionStart, focused.selectionEnd);
  }
}

function niceMax(values) {
  const max = Math.max(...values, 1);
  const power = 10 ** Math.floor(Math.log10(max));
  const scaled = max / power;
  const step = scaled <= 1 ? 1 : scaled <= 2 ? 2 : scaled <= 5 ? 5 : 10;
  return step * power;
}

function compact(value) {
  const number = Number(value || 0);
  if (number < 1000) return String(Math.round(number));
  if (number < 10000) return `${(number / 1000).toFixed(1)}k`;
  return `${Math.round(number / 1000)}k`;
}

function figure(text) {
  const parts = String(text).split(" ");
  if (parts.length < 2) return `<strong>${esc(text)}</strong>`;
  const unit = parts.pop();
  return `<strong>${esc(parts.join(" "))}<span class="unit">${esc(unit)}</span></strong>`;
}

let gradientId = 0;

function plotFrame(content, points, options = {}) {
  const low = options.min ?? 0;
  const labels = options.yLabels || [num(options.max), num((options.max + low) / 2), num(low)];
  const xs = options.xLabels || ["", "", ""];
  const height = options.height || 120;
  const rules = (options.rules || [])
    .map((rule) => {
      const y = (100 - ((rule.value - low) / (options.max - low || 1)) * 100).toFixed(1);
      return `<line x1="0" y1="${y}" x2="300" y2="${y}" stroke="${rule.color}" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>`;
    })
    .join("");
  return `<div class="plot" data-points="${esc(encodeURIComponent(JSON.stringify(points)))}">
    <div class="plot-body">
      <div class="plot-yaxis" style="height:${height}px" aria-hidden="true">${labels.map((label) => `<span>${esc(label)}</span>`).join("")}</div>
      <div class="plot-main">
        <svg class="plot-svg" viewBox="0 0 300 100" preserveAspectRatio="none" style="height:${height}px">
          <line x1="0" y1="0" x2="300" y2="0" stroke="rgba(235,219,178,0.07)" stroke-dasharray="2 4" vector-effect="non-scaling-stroke"/>
          <line x1="0" y1="50" x2="300" y2="50" stroke="rgba(235,219,178,0.07)" stroke-dasharray="2 4" vector-effect="non-scaling-stroke"/>
          <line x1="0" y1="100" x2="300" y2="100" stroke="rgba(235,219,178,0.16)" vector-effect="non-scaling-stroke"/>
          ${rules}
          ${content}
          <line class="plot-cross" x1="0" y1="0" x2="0" y2="100" style="display:none"/>
          <circle class="plot-cross-dot" r="2.5" style="display:none"/>
        </svg>
        <div class="plot-xaxis" aria-hidden="true">${xs.map((label) => `<span>${esc(label)}</span>`).join("")}</div>
        <div class="plot-tip" hidden></div>
      </div>
    </div>
  </div>`;
}

function chart(series, valueKey, color, options = {}) {
  const values = (series || []).map((point) => {
    const value = point[valueKey];
    return value === null || value === undefined ? null : Number(value);
  });
  if (!values.some((value) => value !== null)) {
    return `<div class="empty">${esc(options.empty || "No data yet.")}</div>`;
  }
  const present = values.filter((value) => value !== null);
  const max = options.max ?? niceMax(present);
  const min = options.min ?? 0;
  const span = max - min || 1;
  const count = values.length;
  const format = options.format || ms;
  const timeAxis = options.time;
  const position = (point, index) =>
    timeAxis
      ? ((Number(point.at) - timeAxis.start) / (timeAxis.end - timeAxis.start)) * 300
      : count === 1
        ? 150
        : (index / (count - 1)) * 300;
  const height = (value) => 100 - ((Math.min(Math.max(value, min), max) - min) / span) * 100;
  const gapWidth = timeAxis && options.maxGap
    ? (options.maxGap / (timeAxis.end - timeAxis.start)) * 300
    : Infinity;
  const runs = [];
  let run = null;
  let previous = null;
  values.forEach((value, index) => {
    if (value === null) {
      run = null;
      previous = null;
      return;
    }
    const x = position(series[index], index);
    if (run !== null && x - previous <= gapWidth) {
      run.push([x, height(value)]);
    } else {
      run = [[x, height(value)]];
      runs.push(run);
    }
    previous = x;
  });
  const line = (points) => points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const id = `grad-${(gradientId += 1)}`;
  const areas = runs
    .filter((points) => points.length > 1)
    .map((points) => `<polygon points="${points[0][0].toFixed(1)},100 ${line(points)} ${points[points.length - 1][0].toFixed(1)},100" fill="url(#${id})" stroke="none"/>`);
  const lines = runs
    .filter((points) => points.length > 1)
    .map((points) => `<polyline points="${line(points)}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>`);
  const dots = values.length <= 60
    ? runs
        .flat()
        .map(([x, y]) => `<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`)
        .join("")
    : "";
  const points = values.map((value, index) => ({
    x: Number(position(series[index], index).toFixed(1)),
    y: value === null ? null : Number(height(value).toFixed(1)),
    tip: options.tip ? options.tip(series[index], value, index) : format(value),
  }));
  const content = `<defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity="0.3"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>
    ${areas.join("")}
    ${lines.join("")}
    ${dots}`;
  return plotFrame(content, points, { ...options, max });
}

function scatter(series, options = {}) {
  if (!series.length) {
    return `<div class="empty">${esc(options.empty || "No data yet.")}</div>`;
  }
  const count = series.length;
  const points = series.map((point, index) => ({
    x: Number((count === 1 ? 150 : (index / (count - 1)) * 300).toFixed(1)),
    y: Number((100 - Math.min(Math.max(point.value, 0), 1) * 100).toFixed(1)),
    tip: point.tip,
  }));
  const dots = points
    .map(({ x, y }, index) => `<line x1="${x}" y1="${y}" x2="${x}" y2="${y}" stroke="${series[index].color}" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`)
    .join("");
  return plotFrame(dots, points, { ...options, min: 0, max: 1, yLabels: ["1", "0.5", "0"] });
}

function turnTicks(turns) {
  if (!turns.length) return [];
  return turns.length === 1 ? ["turn 1"] : ["turn 1", `turn ${turns.length}`];
}

function trendTicks(timestamps) {
  if (!timestamps.length) return [];
  const indexes = [0, Math.floor((timestamps.length - 1) / 2), timestamps.length - 1];
  const picked = indexes.map((index) => timestamps[index] / 1e6);
  const sameDay = date(picked[0]) === date(picked[picked.length - 1]);
  return [...new Set(picked.map((at) => (sameDay ? time(at) : date(at))))];
}

function median(values) {
  if (!values.length) return null;
  const ordered = [...values].sort((a, b) => a - b);
  const middle = (ordered.length - 1) / 2;
  return (ordered[Math.floor(middle)] + ordered[Math.ceil(middle)]) / 2;
}

function stat(label, value, note = "") {
  return `<div class="cell"><div class="label">${esc(label)}</div><div class="value">${value}</div>${note ? `<div class="muted">${esc(note)}</div>` : ""}</div>`;
}

const TREND_SESSIONS = 25;
const RECENT_WAKES = 100;
const MAX_POINTS = 80;

async function vitals() {
  const data = await get("/api/vitals");
  const root = document.getElementById("vitals");
  if (!data.telemetry_available) {
    root.innerHTML = `<div class="panel"><div class="empty">Local telemetry is off. Set <span class="mono">telemetry.local_storage</span> to true.</div></div>`;
    return;
  }
  const session = data.session;
  const turns = session?.turns || [];
  const last = turns.length ? turns[turns.length - 1] : null;
  const latency = data.latency || [];
  const tokens = session?.tokens || {};
  const sessions = data.sessions || [];
  const shown = state.trendAll ? sessions : sessions.slice(-TREND_SESSIONS);
  const trendSessions = downsample(shown);
  const waitP50 = data.wait?.p50;
  const stageOf = (turn, stage) => (turn?.stages || []).find((item) => item.stage === stage)?.ms ?? null;
  const stt = stageOf(last, "speech_to_text") ?? 0;
  const chat = stageOf(last, "chat") ?? 0;
  const tools = stageOf(last, "execute_tool") ?? 0;
  const tts = stageOf(last, "text_to_speech") ?? 0;
  const audio = last?.speech_seconds;
  const think = chat + tools;
  const loop = [
    { index: "01", name: "Listen", desc: "speech-to-text", ms: stt || null },
    { index: "02", name: "Think", desc: "LLM + tools", ms: think || null },
    { index: "03", name: "Speak", desc: "text-to-speech", ms: tts || null },
  ];
  const colors = {
    stt: "#83a598",
    llm: "#fabd2f",
    tts: "#d3869b",
    tools: "#a89984",
    wait: "#8ec07c",
    wake: "#b8bb26",
    falseWake: "#fb4934",
    threshold: "rgba(235,219,178,0.35)",
    other: "rgba(235,219,178,0.12)",
  };
  const timeline = last?.timeline;
  const other = timeline?.other || 0;
  const totalMs = timeline?.total || 0;
  const breakdown = (timeline?.stages || []).map((segment) => ({
    key: segment.stage,
    label: timelineLabels[segment.stage],
    amount: segment.ms,
    color: timelineColors[segment.stage],
    percent: totalMs ? Math.round((segment.ms / totalMs) * 100) : 0,
  }));
  breakdown.push({
    key: "other",
    label: "Other (unmeasured)",
    amount: other,
    color: colors.other,
    percent: totalMs ? Math.round((other / totalMs) * 100) : 0,
  });
  const audioP50 = data.audio?.p50;
  const total = tokens.total ?? (tokens.input || 0) + (tokens.output || 0);
  const stageMeta = {
    speech_to_text: { label: "Speech-to-text", color: colors.stt, p50: "Transcription", speed: "Real-time factor" },
    chat: { label: "LLM", color: colors.llm, p50: "Completion", speed: "Output speed" },
    text_to_speech: { label: "Text-to-speech", color: colors.tts, p50: "Synthesis", speed: "Real-time factor" },
    execute_tool: { label: "Tools", color: colors.tools, p50: "Duration", speed: "Calls" },
  };
  const fallbackTurns = (stage) => turns.filter((turn) => (turn.failures || []).some((failure) => failure.stage === stage && failure.fallback_to)).length;
  const errors = data.errors || [];
  const turnSeries = (read) => turns.map((turn) => ({ at: turn.started / 1e6, value: read(turn) }));
  const trendSeries = (read) =>
    trendSessions.map((item) => ({ at: item.started / 1e6, value: read(item) }));
  const turnChart = (stage) =>
    chart(turnSeries((turn) => stageOf(turn, stage)), "value", stageMeta[stage].color, {
      height: 120,
      xLabels: turnTicks(turns),
      empty: "No data in this session.",
      tip: (point, amount, index) => `turn ${index + 1} / ${ms(amount)}`,
    });
  const trendChart = (color, points) =>
    chart(points, "value", color, {
      height: 110,
      xLabels: trendTicks(trendSessions.map((item) => item.started)),
      empty: "No data in these sessions.",
      tip: (point, amount) => `${moment(point.at)} / ${ms(amount)}`,
    });
  const wakes = data.wakes || [];
  const shownWakes = state.wakesAll ? wakes : wakes.slice(-RECENT_WAKES);
  const wakeLabels = { trusted: "trusted", transcript: "transcript", model: "model", false_wake: "false wake" };
  const wakeTile = (label, items, note) => {
    const scores = items.map((wake) => wake.score);
    return `<div class="vital-stat">
          <span class="vital-label">${esc(label)}</span>
          ${figure(scores.length ? median(scores).toFixed(2) : "n/a")}
          <span class="vital-note">${num(scores.length)} ${esc(note)}</span>
        </div>`;
  };
  const isFalseWake = (wake) => wake.outcome === "false_wake";
  const thresholds = data.wake_thresholds;
  const wakeChart = scatter(
    shownWakes.map((wake) => ({
      value: wake.score,
      color: isFalseWake(wake) ? colors.falseWake : colors.wake,
      tip: `${moment(wake.at / 1e6)} / ${wakeLabels[wake.outcome] ?? wake.outcome} / ${wake.score.toFixed(2)}`,
    })),
    {
      height: 140,
      xLabels: trendTicks(shownWakes.map((wake) => wake.at)),
      empty: "No wakes yet.",
      rules: [thresholds.threshold, thresholds.trusted_threshold].map((value) => ({ value, color: colors.threshold })),
    },
  );
  const tokenRows = [...shown].reverse().map(
    (item) => `<tr>
      <td class="mono">${esc(moment(item.started / 1e6))}</td>
      <td class="mono">${num(item.turns)}</td>
      <td class="mono">${compact(item.tokens.input)}</td>
      <td class="mono">${compact(item.tokens.cache_read)}</td>
      <td class="mono">${compact(item.tokens.cache_write)}</td>
      <td class="mono">${compact(item.tokens.output)}</td>
      <td class="mono">${percent(item.tokens.cache_hit_percent)}</td>
      <td class="mono">$${Number(item.tokens.cost || 0).toFixed(4)}</td>
    </tr>`,
  );
  root.innerHTML = `
    <section class="panel">
      <div class="panel-title"><h2>last turn</h2><span>${last ? `stage times / ${time(last.started / 1e6)}` : "no turns yet"}</span></div>
      <div class="loop-grid">
        <div class="loop-stages">
          ${loop
            .map(
              (stage) => `<div class="loop-stage"><span class="stage-index">${stage.index}</span><div><strong>${esc(stage.name)}</strong><small>${esc(stage.desc)}</small></div><span class="stage-time">${stage.ms === null ? "n/a" : ms(stage.ms)}</span></div>`,
            )
            .join("")}
        </div>
        <div class="last-heard">
          <div class="last-head"><span>last thing I heard</span><span>${last ? time(last.started / 1e6) : "n/a"}</span></div>
          <div class="chips"><span class="chip">stt <b>${ms(stt)}</b></span>${audio ? `<span class="chip">rtf <b>${(stt / 1000 / audio).toFixed(2)}</b></span><span class="chip">audio <b>${audio.toFixed(1)} s</b></span>` : ""}</div>
          <blockquote>${esc(last?.request || "Nothing yet.")}</blockquote>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>this session</h2><span>${session ? `${moment(session.started / 1e6)} / ${num(turns.length)} ${turns.length === 1 ? "turn" : "turns"}` : "no session yet"}</span></div>
      <div class="vitals-stats">
        <div class="vital-stat">
          <span class="vital-label">Wait to first sound, p50</span>
          ${figure(ms(waitP50))}
          ${sparkline(turnSeries((turn) => turn.wait_ms), "value", colors.wait)}
          <span class="vital-note">end of input → audio ready</span>
        </div>
        <div class="vital-stat">
          <span class="vital-label">Turns</span>
          ${figure(num(turns.length))}
          <span class="vital-note">utterances answered</span>
        </div>
        <div class="vital-stat">
          <span class="vital-label">LLM first token</span>
          ${figure(ms(data.ttft?.p50))}
          <span class="vital-note">p50</span>
        </div>
        <div class="vital-stat">
          <span class="vital-label">LLM speed</span>
          ${figure(data.speed?.p50 ? `${data.speed.p50} tok/s` : "n/a")}
          <span class="vital-note">p50 output</span>
        </div>
        <div class="vital-stat">
          <span class="vital-label">Tokens</span>
          ${figure(compact(total))}
          ${sparkline(turnSeries((turn) => (turn.tokens?.input || 0) + (turn.tokens?.output || 0)), "value", colors.llm)}
          <span class="vital-note">input + output</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>where a turn's time goes</h2><span>last turn / wait and first sentence</span></div>
      <div class="breakdown">
        <div class="breakdown-total"><span class="breakdown-label">wait + first sentence</span>${figure(`${num(totalMs)} ms`)}</div>
        ${timelineMarkup(timeline)}
      </div>
      <div class="breakdown-legend">
        ${breakdown.map((part) => `<div class="breakdown-item" data-part="${part.key}"><span class="legend-label"><i style="background:${part.color}"></i>${esc(part.label)}</span><span class="legend-value">${num(part.amount)} ms <span class="pct">${part.percent}%</span></span></div>`).join("")}
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>this session, turn by turn</h2><span>one point per turn</span></div>
      <div class="stage-grid">
        ${Object.keys(stageMeta)
          .map((stage) => {
            const summary = latency.find((row) => row.stage === stage);
            const meta = stageMeta[stage];
            const isChat = stage === "chat";
            const isTool = stage === "execute_tool";
            const rtf = !isChat && !isTool && audioP50 ? (summary?.p50 || 0) / (audioP50 * 1000) : null;
            const speedValue = isChat
              ? data.speed?.p50 ? `${data.speed.p50} tok/s` : "n/a"
              : isTool ? num(summary?.count) : rtf ? rtf.toFixed(2) : "n/a";
            const sub = isChat
              ? data.speed?.p95 ? `p50 / p95 ${data.speed.p95} tok/s` : ""
              : rtf ? `${(1 / rtf).toFixed(1).replace(/\.0$/, "")}× faster than real time` : "";
            const fallbacks = fallbackTurns(stage);
            return `<article class="stage-chart">
              <div class="stage-chart-head"><i style="background:${meta.color}"></i><h3>${esc(meta.label)}</h3><span>${summary?.model ? `[${esc(summary.model)}]` : ""}</span>${fallbacks ? `<span class="fallback-count">${num(fallbacks)} ${fallbacks === 1 ? "turn" : "turns"} fell back</span>` : ""}</div>
              <div class="stage-stats">
                <div><span>${esc(meta.p50)} / p50</span><span class="stage-value">${figure(ms(summary?.p50))}</span></div>
                <div><span>p95</span><span class="stage-value red">${figure(ms(summary?.p95))}</span></div>
                <div><span>${esc(meta.speed)}</span><span class="stage-value">${figure(speedValue)}</span>${sub ? `<small>${esc(sub)}</small>` : ""}</div>
              </div>
              ${turnChart(stage)}
            </article>`;
          })
          .join("")}
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>session trend</h2>
        <span>${num(shown.length)} of ${num(sessions.length)} sessions / p50 per session</span>
        <div class="range compact" role="group" aria-label="Sessions">
          <button type="button" data-trend="recent" aria-pressed="${String(!state.trendAll)}">last ${TREND_SESSIONS}</button>
          <button type="button" data-trend="all" aria-pressed="${String(state.trendAll)}">all 14 d</button>
        </div>
      </div>
      <div class="stage-grid">
        ${Object.keys(stageMeta)
          .map((stage) => `<article class="stage-chart">
            <div class="stage-chart-head"><i style="background:${stageMeta[stage].color}"></i><h3>${esc(stageMeta[stage].label)}</h3></div>
            ${trendChart(stageMeta[stage].color, trendSeries((item) => item.stages?.[stage] ?? null))}
          </article>`)
          .join("")}
        <article class="stage-chart">
          <div class="stage-chart-head"><i style="background:${colors.wait}"></i><h3>Wait to first sound</h3></div>
          ${trendChart(colors.wait, trendSeries((item) => item.wait_ms ?? null))}
        </article>
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>wake word</h2>
        <span>${num(shownWakes.length)} of ${num(wakes.length)} wakes / model score</span>
        <div class="range compact" role="group" aria-label="Wakes">
          <button type="button" data-wakes="recent" aria-pressed="${String(!state.wakesAll)}">last ${RECENT_WAKES}</button>
          <button type="button" data-wakes="all" aria-pressed="${String(state.wakesAll)}">all 14 d</button>
        </div>
      </div>
      <div class="vitals-stats">
        ${wakeTile("Successful wake, p50", shownWakes.filter((wake) => !isFalseWake(wake)), "wakes")}
        ${wakeTile("False wake, p50", shownWakes.filter(isFalseWake), "false wakes")}
      </div>
      <div class="legend wake-legend">
        <span><i style="background:${colors.wake}"></i>successful</span>
        <span><i style="background:${colors.falseWake}"></i>false</span>
        <span><i style="background:${colors.threshold}"></i>threshold <b>${num(thresholds.threshold, 2)}</b> / trusted <b>${num(thresholds.trusted_threshold, 2)}</b></span>
      </div>
      <div class="wake-chart">${wakeChart}</div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>errors</h2><span>${num(errors.length)} failed ${errors.length === 1 ? "step" : "steps"} / 14 d</span></div>
      <table><thead><tr><th>at</th><th>step</th><th>model</th><th>error</th><th></th></tr></thead>
        <tbody>${errors.map(errorRow).join("") || '<tr><td colspan="5" class="empty">No errors in the last 14 days.</td></tr>'}</tbody>
      </table>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>tokens &amp; prompt cache</h2></div>
      <table><thead><tr><th>session</th><th>turns</th><th>input</th><th>cache read</th><th>cache write</th><th>output</th><th>cache hit</th><th>cost</th></tr></thead>
        <tbody>${tokenRows.join("") || '<tr><td colspan="8" class="empty">No sessions yet.</td></tr>'}</tbody>
      </table>
    </section>
  `;
  root.querySelectorAll("button[data-trend]").forEach((button) => {
    button.addEventListener("click", () => {
      state.trendAll = button.dataset.trend === "all";
      vitals();
    });
  });
  root.querySelectorAll("button[data-wakes]").forEach((button) => {
    button.addEventListener("click", () => {
      state.wakesAll = button.dataset.wakes === "all";
      vitals();
    });
  });
  bindPlotTips();
  bindTimeline();
}

const LISTENING_WINDOW_MS = 30000;
const LISTENING_BUCKET_MS = 100;
const LISTENING_STALE_MS = 2000;
const LISTENING_METER_MS = 300;
const LISTENING_DELAY_MS = 150;
const LISTENING_MAX_GAP_MS = 500;
const SILENT_DBFS = -80;
const listeningFeed = { since: 0, samples: [], threshold: null, releaseThreshold: null, clockOffset: null, stream: null, drawing: false };
const listeningCharts = [
  {
    key: "probability",
    title: "voice probability",
    note: `peak per ${LISTENING_BUCKET_MS} ms / shaded is speech`,
    color: "#fabd2f",
    min: 0,
    max: 1,
    yLabels: ["1", "0.5", "0"],
    area: true,
    guides: () => [[listeningFeed.threshold, "4 3"], [listeningFeed.releaseThreshold, "1 3"]],
    value: (bucket) => bucket.probability,
  },
  {
    key: "level",
    title: "level",
    note: `peak rms per ${LISTENING_BUCKET_MS} ms`,
    color: "#83a598",
    min: SILENT_DBFS,
    max: 0,
    yLabels: ["0 dB", `${SILENT_DBFS / 2} dB`, `${SILENT_DBFS} dB`],
    area: true,
    guides: () => [],
    value: (bucket) => dbfs(bucket.rms),
  },
  {
    key: "direction",
    title: "speaker direction",
    note: "from the head / empty while the array hears no voice",
    color: "#d3869b",
    min: -90,
    max: 90,
    yLabels: ["90° left", "ahead", "90° right"],
    area: false,
    guides: () => [],
    value: (bucket) => (bucket.speaker_yaw_from_head === null ? null : (bucket.speaker_yaw_from_head * 180) / Math.PI),
  },
];

async function listening() {
  if (listeningFeed.stream) return;
  const stream = new EventSource("/api/listening/stream");
  listeningFeed.stream = stream;
  stream.addEventListener("clock", (event) => {
    const offset = JSON.parse(event.data).now_ns / 1e6 - Date.now();
    listeningFeed.clockOffset = listeningFeed.clockOffset === null ? offset : listeningFeed.clockOffset * 0.9 + offset * 0.1;
    if (!listeningFeed.drawing) {
      listeningFeed.drawing = true;
      requestAnimationFrame(drawListening);
    }
  });
  stream.addEventListener("samples", (event) => {
    const fresh = JSON.parse(event.data)
      .filter((sample) => sample.at_ns > listeningFeed.since)
      .map((sample) => ({ ...sample, at: sample.at_ns / 1e6 }));
    if (!fresh.length) return;
    const latest = fresh[fresh.length - 1];
    listeningFeed.threshold = latest.threshold;
    listeningFeed.releaseThreshold = latest.release_threshold;
    const newest = latest.at;
    const keep = LISTENING_WINDOW_MS + LISTENING_DELAY_MS + LISTENING_BUCKET_MS;
    listeningFeed.samples = [...listeningFeed.samples, ...fresh].filter((sample) => newest - sample.at <= keep);
    listeningFeed.since = latest.at_ns;
  });
  stream.addEventListener("error", () => {
    if (stream.readyState !== EventSource.CLOSED) return;
    listeningFeed.stream = null;
    status();
    setTimeout(listening, 2000);
  });
}

function drawListening() {
  requestAnimationFrame(drawListening);
  const root = document.getElementById("listening");
  const now = Date.now() + listeningFeed.clockOffset - LISTENING_DELAY_MS;
  const shown = listeningFeed.samples.filter((sample) => sample.at <= now && now - sample.at <= LISTENING_WINDOW_MS);
  const last = shown[shown.length - 1];
  if (!last || now - last.at > LISTENING_STALE_MS) {
    setHtml(root, `<div class="panel"><div class="empty">No samples. The assistant is not running, or it has no microphone.</div></div>`);
    return;
  }
  setHtml(root, listeningLayout());
  drawListeningNow(root, shown, last, now);
  const axis = { start: now - LISTENING_WINDOW_MS, end: now };
  const buckets = listeningBuckets(shown);
  const x = (at) => ((at - axis.start) / (axis.end - axis.start)) * 300;
  const bands = speechRuns(buckets)
    .map(([start, end]) => `M${x(start).toFixed(1)},0H${x(end + LISTENING_BUCKET_MS).toFixed(1)}V100H${x(start).toFixed(1)}Z`)
    .join("");
  listeningCharts.forEach((chart) => drawLiveChart(root.querySelector(`[data-live="${chart.key}"]`), chart, buckets, x, bands));
}

function setHtml(node, html) {
  if (node._html === html) return;
  node._html = html;
  node.innerHTML = html;
}

function listeningLayout() {
  return `
    <section class="panel">
      <div class="panel-title"><h2>right now</h2><span class="chip speech-chip" data-live="speech"></span></div>
      <div class="listening-now">
        <figure class="doa" data-live="doa"></figure>
        <div class="listening-meters">
          ${meter("probability", "voice probability", [
            { at: listeningFeed.releaseThreshold * 100, label: `release ${listeningFeed.releaseThreshold}` },
            { at: listeningFeed.threshold * 100, label: `start ${listeningFeed.threshold}` },
          ])}
          ${meter("level", "level", [])}
        </div>
      </div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>last ${LISTENING_WINDOW_MS / 1000} s</h2><span>shaded is speech</span></div>
      ${listeningCharts.map((chart, index) => `<div class="listening-chart" data-live="${chart.key}">
        <div class="stage-chart-head"><i style="background:${chart.color}"></i><h3>${esc(chart.title)}</h3></div>
        ${plotFrame(liveChartContent(chart), [], {
          yLabels: chart.yLabels,
          xLabels: index === listeningCharts.length - 1 ? ["-30 s", "-15 s", "now"] : [],
          height: 110,
        })}
      </div>`).join("")}
    </section>`;
}

function liveChartContent(chart) {
  const y = (value) => (100 - ((value - chart.min) / (chart.max - chart.min)) * 100).toFixed(1);
  const guides = chart
    .guides()
    .map(([value, dash]) => `<line x1="0" y1="${y(value)}" x2="300" y2="${y(value)}" stroke="rgba(254,128,25,0.7)" stroke-dasharray="${dash}" vector-effect="non-scaling-stroke"/>`)
    .join("");
  return `<defs><linearGradient id="live-${chart.key}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${chart.color}" stop-opacity="0.3"/><stop offset="1" stop-color="${chart.color}" stop-opacity="0"/></linearGradient></defs>
    <path class="live-bands" fill="rgba(184,187,38,0.12)"/>
    ${guides}
    ${chart.area ? `<path class="live-area" fill="url(#live-${chart.key})"/>` : ""}
    <path class="live-line" fill="none" stroke="${chart.color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>`;
}

function drawLiveChart(node, chart, buckets, x, bands) {
  const y = (value) => 100 - ((Math.min(Math.max(value, chart.min), chart.max) - chart.min) / (chart.max - chart.min)) * 100;
  const runs = [];
  let previous = null;
  buckets.forEach((bucket) => {
    const value = chart.value(bucket);
    if (value === null) {
      previous = null;
      return;
    }
    const point = `${x(bucket.at).toFixed(1)},${y(value).toFixed(1)}`;
    if (previous !== null && bucket.at - previous <= LISTENING_MAX_GAP_MS) runs[runs.length - 1].push(point);
    else runs.push([point]);
    previous = bucket.at;
  });
  node.querySelector(".live-bands").setAttribute("d", bands);
  node.querySelector(".live-line").setAttribute("d", runs.map((run) => `M${run.join("L")}`).join(""));
  node.querySelector(".live-area")?.setAttribute(
    "d",
    runs
      .filter((run) => run.length > 1)
      .map((run) => `M${run[0].split(",")[0]},100L${run.join("L")}L${run[run.length - 1].split(",")[0]},100Z`)
      .join(""),
  );
}

function drawListeningNow(root, shown, last, now) {
  const withinMeter = shown.filter((sample) => now - sample.at <= LISTENING_METER_MS);
  const recent = withinMeter.length ? withinMeter : [last];
  const probability = Math.max(...recent.map((sample) => sample.probability));
  const level = dbfs(Math.max(...recent.map((sample) => sample.rms)));
  const direction = [...shown].reverse().find((sample) => sample.speaker_yaw_from_head !== null);
  const directionAge = direction ? now - direction.at : null;
  setMeter(root, "probability", probability.toFixed(2), probability * 100, last.is_speech);
  setMeter(root, "level", `${level.toFixed(0)} dBFS`, ((level - SILENT_DBFS) / -SILENT_DBFS) * 100, last.is_speech);
  setHtml(
    root.querySelector('[data-live="doa"]'),
    `${doaDial(direction, directionAge <= LISTENING_STALE_MS)}<figcaption>${doaCaption(direction, directionAge)}</figcaption>`,
  );
  const speech = root.querySelector('[data-live="speech"]');
  speech.classList.toggle("on", last.is_speech);
  setHtml(speech, `<i></i>${last.is_speech ? "speech" : "silence"}`);
}

function listeningBuckets(samples) {
  const buckets = new Map();
  samples.forEach((sample) => {
    const at = Math.floor(sample.at / LISTENING_BUCKET_MS) * LISTENING_BUCKET_MS;
    const bucket = buckets.get(at);
    if (!bucket) {
      buckets.set(at, { at, probability: sample.probability, rms: sample.rms, is_speech: sample.is_speech, speaker_yaw_from_head: sample.speaker_yaw_from_head });
      return;
    }
    bucket.probability = Math.max(bucket.probability, sample.probability);
    bucket.rms = Math.max(bucket.rms, sample.rms);
    bucket.is_speech ||= sample.is_speech;
    bucket.speaker_yaw_from_head = sample.speaker_yaw_from_head ?? bucket.speaker_yaw_from_head;
  });
  return [...buckets.values()];
}

function speechRuns(buckets) {
  const runs = [];
  buckets.forEach((bucket) => {
    if (!bucket.is_speech) return;
    const run = runs[runs.length - 1];
    if (run && bucket.at - run[1] <= LISTENING_BUCKET_MS) run[1] = bucket.at;
    else runs.push([bucket.at, bucket.at]);
  });
  return runs;
}

function dbfs(rms) {
  return Math.max(20 * Math.log10(rms || 1e-9), SILENT_DBFS);
}

function degrees(radians) {
  return Math.round((radians * 180) / Math.PI);
}

function side(radians) {
  const angle = degrees(radians);
  if (Math.abs(angle) < 3) return "ahead";
  return `${Math.abs(angle)}° ${angle > 0 ? "left" : "right"}`;
}

function meter(key, label, marks) {
  return `<div class="meter" data-meter="${key}">
    <div class="meter-head"><span>${esc(label)}</span><strong></strong></div>
    <div class="meter-track">
      <div class="meter-fill"></div>
      ${marks.map((mark) => `<i class="meter-mark" style="left:${Math.min(Math.max(mark.at, 0), 100)}%"><span>${esc(mark.label)}</span></i>`).join("")}
    </div>
  </div>`;
}

function setMeter(root, key, value, percentFull, active) {
  const node = root.querySelector(`[data-meter="${key}"]`);
  const fill = node.querySelector(".meter-fill");
  node.querySelector("strong").textContent = value;
  fill.style.width = `${Math.min(Math.max(percentFull, 0), 100).toFixed(1)}%`;
  fill.classList.toggle("on", active);
}

function doaCaption(direction, age) {
  if (!direction) return "The microphone array reports no direction.";
  const where = `${side(direction.head_yaw + direction.speaker_yaw_from_head)} of the body`;
  if (age <= LISTENING_STALE_MS) return `Voice from ${where}.`;
  return `Last voice from ${where}, ${Math.round(age / 1000)} s ago.`;
}

function doaDial(direction, fresh) {
  const RING = 80;
  const at = (yaw, radius) => [(-Math.sin(yaw) * radius).toFixed(1), (-Math.cos(yaw) * radius).toFixed(1)];
  const labels = [["front", 0], ["left", Math.PI / 2], ["back", Math.PI], ["right", -Math.PI / 2]]
    .map(([text, yaw]) => {
      const [x, y] = at(yaw, RING + 16);
      return `<text x="${x}" y="${y}" dominant-baseline="middle" text-anchor="middle">${text}</text>`;
    })
    .join("");
  let pointers = "";
  if (direction) {
    const [hx, hy] = at(direction.head_yaw, RING * 0.6);
    const [sx, sy] = at(direction.head_yaw + direction.speaker_yaw_from_head, RING);
    pointers = `<line class="doa-head" x1="0" y1="0" x2="${hx}" y2="${hy}"/>
      <g class="doa-speaker${fresh ? "" : " stale"}">
        <line x1="0" y1="0" x2="${sx}" y2="${sy}"/>
        <circle cx="${sx}" cy="${sy}" r="7"/>
      </g>`;
  }
  return `<svg class="doa-dial" viewBox="-110 -110 220 220" role="img" aria-label="${esc(doaCaption(direction, 0))}">
    <circle class="doa-ring" r="${RING}"/>
    ${labels}
    ${pointers}
  </svg>`;
}

const timelineLabels = {
  speech_to_text: "Speech-to-text",
  speaker_embedding: "Voiceprint",
  chat: "LLM",
  execute_tool: "Tools",
  text_to_speech: "Text-to-speech",
};

const INPUT_STAGES = new Set(["speech_to_text", "speaker_embedding"]);

function failureTarget(failure) {
  return failure.fallback_to ? `${failure.model} → ${failure.fallback_to}` : failure.model || "";
}

function failureReason(failure) {
  return failure.message || failure.error_type || "";
}

function failuresMarkup(failures) {
  if (!failures.length) return "";
  return `<div class="failures">${failures
    .map((failure) => {
      const kind = failure.fallback_to ? "fallback" : "error";
      return `<div class="failure ${kind}"><span class="failure-kind">${kind}</span><span>${esc(timelineLabels[failure.stage] || failure.stage)}</span><span class="mono">${esc(failureTarget(failure))}</span><span class="failure-reason">${esc(failureReason(failure))}</span></div>`;
    })
    .join("")}</div>`;
}

function placedFailures(turn, onInput) {
  return (turn?.failures || []).filter((failure) => INPUT_STAGES.has(failure.stage) === onInput);
}

function errorRow(failure) {
  const session = failure.session_id ? `<a href="/conversations#${encodeURIComponent(failure.session_id)}">session</a>` : "";
  return `<tr>
    <td class="mono">${esc(moment(failure.at / 1e6))}</td>
    <td>${esc(timelineLabels[failure.stage] || failure.stage)}${failure.fallback_to ? ' <span class="failure-kind fallback">fallback</span>' : ""}</td>
    <td class="mono">${esc(failureTarget(failure))}</td>
    <td><span class="error">${esc(failureReason(failure))}</span></td>
    <td>${session}</td>
  </tr>`;
}

const timelineColors = {
  speech_to_text: "#83a598",
  speaker_embedding: "#fe8019",
  chat: "#fabd2f",
  execute_tool: "#a89984",
  text_to_speech: "#d3869b",
};

function timelineMarkup(timeline) {
  const total = timeline?.total || 0;
  const spans = timeline?.spans || [];
  const waits = timeline?.waits || [];
  const rows = ["speech_to_text", "speaker_embedding", "chat", "execute_tool", "text_to_speech"]
    .map((stage) => {
      const lane = {
        key: stage,
        label: timelineLabels[stage],
        color: timelineColors[stage],
        spans: spans.filter((span) => span.stage === stage),
        waits: waits.filter((wait) => wait.stage === stage),
      };
      return `<div class="timeline-row">
        <span class="timeline-name">${esc(lane.label)}</span>
        <div class="timeline-track">
          ${lane.waits.map((wait) => timelineBar(wait, lane, total, true)).join("")}
          ${lane.spans.map((span) => timelineBar(span, lane, total)).join("")}
          ${lane.key === "chat" ? timelineDividers(lane.spans, total) : ""}
        </div>
      </div>`;
    })
    .join("");
  return `<div class="timeline">
    ${rows}
    <div class="timeline-axis">
      <span class="timeline-name"></span>
      <span class="timeline-ticks"><span>0</span><span>${num(total / 2)}</span><span>${num(total)} ms</span></span>
    </div>
    <div class="plot-tip" hidden></div>
  </div>`;
}

function timelineBar(span, lane, total, wait = false) {
  const width = (span.ms / (total || 1)) * 100;
  const left = (span.start / (total || 1)) * 100;
  const label = wait ? `${lane.label} wait` : lane.label;
  const common = `data-stage="${lane.key}" data-label="${esc(label)}" data-start="${num(span.start)}" data-ms="${num(span.ms)}" data-tip="${esc(`${label} / ${num(span.ms)} ms / starts ${num(span.start)} ms`)}"`;
  if (width < 0.5 && lane.key !== "execute_tool") {
    return `<span class="timeline-mark" ${common} style="left:${left.toFixed(2)}%;background:${lane.color}"></span>`;
  }
  const display = Math.max(width, 0.5);
  const start = Math.min(left, 100 - display);
  const className = wait ? "timeline-bar is-wait" : "timeline-bar";
  const color = wait ? `--lane:${lane.color}` : `background:${lane.color}`;
  return `<span class="${className}" ${common} style="left:${start.toFixed(2)}%;width:${display.toFixed(2)}%;${color}"></span>`;
}

function timelineDividers(spans, total) {
  const ordered = [...spans].sort((left, right) => left.start - right.start);
  return ordered
    .slice(1)
    .map((span, index) => {
      const previous = ordered[index];
      if (span.start <= previous.start + previous.ms) return "";
      return `<span class="timeline-divider" style="left:${((span.start / (total || 1)) * 100).toFixed(2)}%"></span>`;
    })
    .join("");
}

function bindTimeline() {
  document.querySelectorAll(".timeline").forEach((timeline) => {
    if (timeline.dataset.bound) return;
    timeline.dataset.bound = "1";
    const tip = timeline.querySelector(".plot-tip");
    const legend = timeline.closest(".panel")?.querySelector(".breakdown-legend");
    const bars = [...timeline.querySelectorAll(".timeline-bar, .timeline-mark")];
    const items = legend ? [...legend.querySelectorAll(".breakdown-item[data-part]")] : [];
    const show = (stage, anchor) => {
      timeline.classList.add("has-hover");
      bars.forEach((bar) =>
        bar.classList.toggle("is-hot", anchor ? bar === anchor : bar.dataset.stage === stage),
      );
      items.forEach((item) => item.classList.toggle("is-hot", item.dataset.part === stage));
      const bar = anchor || bars.find((candidate) => candidate.dataset.stage === stage);
      if (!bar || !tip) {
        if (tip) tip.hidden = true;
        return;
      }
      tip.textContent =
        bar.dataset.tip || `${bar.dataset.label} / ${bar.dataset.ms} ms / starts ${bar.dataset.start} ms`;
      tip.hidden = false;
      const timelineBox = timeline.getBoundingClientRect();
      const barBox = bar.getBoundingClientRect();
      tip.style.left = `${barBox.left - timelineBox.left + barBox.width / 2}px`;
      tip.style.top = `${barBox.top - timelineBox.top}px`;
    };
    const hide = () => {
      timeline.classList.remove("has-hover");
      bars.forEach((bar) => bar.classList.remove("is-hot"));
      items.forEach((item) => item.classList.remove("is-hot"));
      if (tip) tip.hidden = true;
    };
    bars.forEach((bar) => {
      bar.addEventListener("mouseenter", () => show(bar.dataset.stage, bar));
      bar.addEventListener("mouseleave", hide);
    });
    items.forEach((item) => {
      item.addEventListener("mouseenter", () => show(item.dataset.part));
      item.addEventListener("mouseleave", hide);
    });
  });
}

function bindPlotTips() {
  document.querySelectorAll(".plot").forEach((plot) => {
    if (plot.dataset.bound) return;
    plot.dataset.bound = "1";
    const svg = plot.querySelector(".plot-svg");
    const tip = plot.querySelector(".plot-tip");
    const cross = plot.querySelector(".plot-cross");
    const dot = plot.querySelector(".plot-cross-dot");
    if (!svg || !tip) return;
    const points = JSON.parse(
      decodeURIComponent(plot.dataset.points || "%5B%5D"),
    ).filter((point) => point.y !== null);
    if (!points.length) return;
    svg.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const cursor = Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1) * 300;
      const nearest = points.reduce((best, point) =>
        Math.abs(point.x - cursor) < Math.abs(best.x - cursor) ? point : best,
      );
      cross.setAttribute("x1", nearest.x);
      cross.setAttribute("x2", nearest.x);
      cross.style.display = "";
      dot.setAttribute("cx", nearest.x);
      dot.setAttribute("cy", nearest.y);
      dot.style.display = "";
      tip.textContent = nearest.tip;
      tip.hidden = false;
      const scale = box.width / 300;
      tip.style.left = `${nearest.x * scale}px`;
      tip.style.top = `${(nearest.y / 100) * box.height}px`;
    });
    svg.addEventListener("mouseleave", () => {
      tip.hidden = true;
      cross.style.display = "none";
      dot.style.display = "none";
    });
  });
}

function sparkline(series, key, color) {
  const values = (series || [])
    .map((point) => point[key])
    .filter((value) => value !== null && value !== undefined)
    .map(Number);
  if (values.length < 2) return "";
  const width = 100;
  const height = 30;
  const max = Math.max(...values, 1);
  const min = Math.min(...values, 0);
  const span = max - min || 1;
  const step = width / (values.length - 1);
  const points = values
    .map((amount, index) => `${(index * step).toFixed(1)},${(height - 2 - ((amount - min) / span) * (height - 4)).toFixed(1)}`)
    .join(" ");
  const area = `0,${height} ${points} ${width},${height}`;
  const id = `spark-${(gradientId += 1)}`;
  return `<svg class="sparkline" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity="0.3"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs><polygon points="${area}" fill="url(#${id})"/><polyline points="${points}" fill="none" stroke="${color}" stroke-width="1.3" vector-effect="non-scaling-stroke"/></svg>`;
}

const CONVERSATION_POLL_MS = 10000;
const CACHE_PARTIAL_RATIO = 0.9;
let conversationStream = null;
let conversationPoll = null;
let listRefreshTimer;

async function conversations() {
  await refreshList();
  const linked = hashedSessionId();
  if (!state.session && state.sessionRows.has(linked)) {
    state.session = linked;
    renderSessionList();
  }
  if (!state.session && state.sessionRows.size) {
    state.session = [...state.sessionRows.values()][0].id;
    renderSessionList();
  }
  if (state.session) {
    await refreshDetail();
  } else {
    document.getElementById("session-detail").innerHTML = `<div class="empty">Select a session.</div>`;
  }
}

function hashedSessionId() {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch {
    return "";
  }
}

async function refreshList() {
  const data = await get(`/api/conversations?q=${encodeURIComponent(state.search)}`);
  state.sessionRows = new Map(data.sessions.map((session) => [session.id, session]));
  renderSessionList();
}

function renderSessionList() {
  const rows = [...state.sessionRows.values()].sort((left, right) => new Date(right.timestamp) - new Date(left.timestamp));
  updateView(document.getElementById("session-list"), rows.length ? rows.map(sessionItem).join("") : `<div class="empty">No sessions found.</div>`);
}

function sessionItem(session) {
  return `<button class="session-item" data-id="${esc(session.id)}" data-timestamp="${new Date(session.timestamp).getTime()}" aria-selected="${state.session === session.id}">
    <span class="session-title"><span class="session-mark"></span><strong>${esc(session.summary?.title || session.name)}</strong>${session.background ? '<span class="job">job</span>' : ""}${session.fallbacks ? `<span class="fallback">${num(session.fallbacks)} fallback</span>` : ""}${session.live ? '<span class="live">live</span>' : ""}</span>
    <small>${esc(date(session.timestamp))} / ${num(session.turns)} turns / ${Math.round(session.duration || 0)}s / ${num(session.tokens)} tok</small>
  </button>`;
}

async function refreshDetail() {
  const id = state.session;
  if (!id) return;
  const detail = await get(`/api/conversations/${encodeURIComponent(id)}`);
  if (state.session !== id) return;
  applyDetail(detail);
}

function selectSession(id) {
  if (state.session === id) return;
  state.session = id;
  state.sessionDetail = null;
  state.entryIds.clear();
  document.querySelectorAll("#session-list button[data-id]").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.id === id));
  });
  hideNewMessages();
  markBusy(document.getElementById("session-detail"), refreshDetail).catch(() => {});
}

function applyDetail(detail) {
  const previous = state.sessionDetail;
  if (!previous || previous.id !== detail.id) {
    renderDetail(detail);
    return;
  }
  const fetched = new Set(detail.entries.map((entry) => entry.id));
  if ([...state.entryIds].some((id) => !fetched.has(id))) return;
  const fresh = detail.entries.filter((entry) => !state.entryIds.has(entry.id));
  state.sessionDetail = detail;
  const added = appendEntries(fresh);
  updateSessionHead(detail);
  refreshMetadata(detail);
  followAdded(added);
}

function renderDetail(detail) {
  state.sessionDetail = detail;
  state.entryIds = new Set(detail.entries.map((entry) => entry.id));
  updateView(document.getElementById("session-detail"), renderSession(detail));
  bindTimeline();
  bindFilters();
  hideNewMessages();
  state.conversationPinned = pinnedToBottom();
}

function pinnedToBottom() {
  return window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 120;
}

function applyEntries(sessionId, entries) {
  const detail = state.sessionDetail;
  if (sessionId !== state.session || detail?.id !== sessionId) return;
  const fresh = entries.filter((entry) => !state.entryIds.has(entry.id));
  if (!fresh.length) return;
  detail.entries.push(...fresh);
  for (const entry of fresh) addUsage(detail.usage, entry.usage);
  const added = appendEntries(fresh);
  updateSessionHead(detail);
  followAdded(added);
}

function followAdded(added) {
  if (!added) return;
  if (state.conversationPinned) {
    requestAnimationFrame(() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" }));
  } else {
    showNewMessages();
  }
}

function applyRow(row) {
  state.sessionRows.set(row.id, row);
  if (row.id === state.session && state.sessionDetail) {
    state.sessionDetail.summary = row.summary;
    updateSessionHead(state.sessionDetail);
  }
  if (state.search.trim()) {
    clearTimeout(listRefreshTimer);
    listRefreshTimer = setTimeout(() => refreshList().catch(() => {}), 300);
    return;
  }
  const list = document.getElementById("session-list");
  if (!list) return;
  const existing = [...list.querySelectorAll("button[data-id]")].find((button) => button.dataset.id === row.id);
  if (existing) {
    existing.outerHTML = sessionItem(row);
  } else {
    list.querySelector(".loading, .empty")?.remove();
    const template = document.createElement("template");
    template.innerHTML = sessionItem(row);
    const button = template.content.firstElementChild;
    const stamp = Number(button.dataset.timestamp);
    const next = [...list.querySelectorAll("button[data-id]")].find((item) => Number(item.dataset.timestamp) < stamp);
    if (next) next.before(button);
    else list.append(button);
  }
  if (!state.session) selectSession(row.id);
}

function startConversationLive() {
  startConversationPoll();
  openConversationStream();
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      closeConversationStream();
      stopConversationPoll();
      return;
    }
    conversations().catch(() => {});
    startConversationPoll();
    openConversationStream();
  });
}

function startConversationPoll() {
  if (conversationPoll) return;
  conversationPoll = setInterval(() => conversations().catch(() => {}), CONVERSATION_POLL_MS);
}

function stopConversationPoll() {
  clearInterval(conversationPoll);
  conversationPoll = null;
}

function openConversationStream() {
  if (conversationStream || !("EventSource" in window)) return;
  conversationStream = new EventSource("/api/conversations/stream");
  conversationStream.addEventListener("session", (event) => {
    const payload = eventPayload(event);
    if (payload) applyRow(payload.session);
  });
  conversationStream.addEventListener("entries", (event) => {
    const payload = eventPayload(event);
    if (payload) applyEntries(payload.session_id, payload.entries);
  });
}

function closeConversationStream() {
  conversationStream?.close();
  conversationStream = null;
}

function eventPayload(event) {
  try {
    return JSON.parse(event.data);
  } catch {
    return null;
  }
}

function showNewMessages() {
  document.getElementById("new-messages")?.removeAttribute("hidden");
}

function hideNewMessages() {
  document.getElementById("new-messages")?.setAttribute("hidden", "");
}

function renderSession(session) {
  if (!session) return `<div class="empty">Session not found.</div>`;
  return `<div id="session-head">${renderSessionHead(session)}</div>
    <div class="filters"><span class="muted">show</span>
      <button type="button" data-filter="showTimings" aria-pressed="${state.showTimings}">timings</button>
      <button type="button" data-filter="showTools" aria-pressed="${state.showTools}">tool calls</button>
      <button type="button" data-filter="showThinking" aria-pressed="${state.showThinking}">reasoning</button>
      <button type="button" data-filter="showSystem" aria-pressed="${state.showSystem}">system prompt</button>
      <button type="button" data-filter="showToolDefs" aria-pressed="${state.showToolDefs}">tools</button>
    </div>
    <div class="transcript">${renderTranscript(session)}</div>`;
}

function renderSessionHead(session) {
  const stamps = session.entries.map((entry) => new Date(entry.timestamp).getTime());
  const duration = stamps.length ? (Math.max(...stamps) - Math.min(...stamps)) / 1000 : 0;
  const cacheHit = session.usage.input
    ? `${((session.usage.cache_read / session.usage.input) * 100).toFixed(0)}%`
    : "n/a";
  const stats = [
    ["Started", time(session.timestamp)],
    ["Duration", duration ? `${Math.round(duration)}s` : "n/a"],
    ["Turns", new Set(session.entries.filter((entry) => entry.role === "user").map((entry) => entry.trace_id ?? entry.id)).size],
    ["Input", num(session.usage.input)],
    ["Output", num(session.usage.output)],
    ["Cache hit", cacheHit],
    ["Cost", `$${Number(session.usage.cost || 0).toFixed(4)}`],
  ];
  return `<div class="detail-head">
      <div class="detail-title"><h2>${esc(session.summary?.title || session.name)}</h2>${session.summary ? `<p>${esc(session.name)}</p>` : ""}<span class="mono muted">${esc(session.id)}</span></div>
      <a class="action" href="/api/conversations/${encodeURIComponent(session.id)}/export">export .jsonl</a>
    </div>
    <div class="stats-grid">${stats.map(([key, value]) => `<div class="stat-cell"><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`).join("")}</div>
    ${session.summary ? `<ul class="summary-points">${session.summary.points.map((point) => `<li>${esc(point)}</li>`).join("")}</ul>` : ""}`;
}

function renderTranscript(session) {
  const context = transcriptContext(session);
  const messages = session.entries.map((entry) => renderTranscriptEntry(entry, context)).join("");
  const systemPrompt = state.showSystem && session.system_prompt ? renderContext("system-prompt", "system-prompt", "S", "System prompt", session.system_prompt) : "";
  const tools = state.showToolDefs && session.tools.length ? renderToolDefinitions(session.tools) : "";
  return `${systemPrompt}${tools}${messages}`;
}

function transcriptContext(session, rendered = new Set()) {
  const results = new Map(
    session.entries
      .filter((entry) => entry.role === "tool" && entry.tool_call_id)
      .map((entry) => [entry.tool_call_id, entry]),
  );
  const used = new Set();
  const measured = new Set();
  for (const entry of session.entries) {
    if (!rendered.has(entry.id)) continue;
    if (entry.role === "user" && entry.trace_id) measured.add(entry.trace_id);
    if (entry.role === "assistant") {
      for (const block of entry.blocks) {
        if (block.type === "tool_call") used.add(block.id);
      }
    }
  }
  return {
    results,
    used,
    measured,
    turns: new Map((session.turns || []).map((item) => [item.trace_id, item])),
    lastAnswers: lastAnswers(session.entries),
    recordingIds: session.recording_ids || {},
    cacheStatuses: cacheStatuses(session.entries),
  };
}

function lastAnswers(entries) {
  return new Map(entries.filter((entry) => entry.role === "assistant" && entry.text).map((entry) => [entry.trace_id, entry.id]));
}

function cacheStatuses(entries) {
  const statuses = new Map();
  let reusable = 0;
  for (const entry of entries) {
    if (entry.role !== "assistant" || !entry.usage) continue;
    const read = entry.usage.cache_read_tokens;
    if (!read) statuses.set(entry.id, "miss");
    else if (read < reusable * CACHE_PARTIAL_RATIO) statuses.set(entry.id, "partial");
    reusable = entry.usage.prompt_tokens;
  }
  return statuses;
}

function cacheBadge(entry, status) {
  if (!status) return "";
  const { cache_read_tokens: read, prompt_tokens: prompt } = entry.usage;
  const label = status === "miss" ? "cache miss" : "partial cache";
  return `<span class="cache-badge ${status}" title="${esc(`${num(read)} of ${num(prompt)} prompt tokens read from cache`)}">${label}</span>`;
}

function renderTranscriptEntry(entry, context) {
  const turn = context.turns.get(entry.trace_id) || null;
  if (entry.role === "user") {
    const first = !context.measured.has(entry.trace_id);
    if (first) context.measured.add(entry.trace_id);
    return renderUserMessage(entry, first ? turn : null, first ? context.recordingIds[entry.trace_id] || [] : [], context.lastAnswers.has(entry.trace_id));
  }
  if (entry.role === "assistant") {
    const calls = entry.blocks.filter((block) => block.type === "tool_call");
    const cache = cacheBadge(entry, context.cacheStatuses.get(entry.id));
    const rows = state.showTools
      ? calls
          .map((block, index) => {
            const result = context.results.get(block.id);
            if (result) context.used.add(block.id);
            return renderToolCallMessage(entry, block, result, !entry.text && index === 0 ? cache : "");
          })
          .join("")
      : "";
    const thinking = state.showThinking
      ? entry.blocks
          .filter((block) => block.type === "thinking" && block.content)
          .map((block, index) => renderContext("thinking", `thinking-${entry.id}-${index}`, "R", "Reasoning", block.content))
          .join("")
      : "";
    const answer = entry.text ? renderAssistantMessage(entry, turn, cache, context.lastAnswers.get(entry.trace_id) === entry.id) : "";
    return thinking + answer + rows;
  }
  if (entry.role === "tool") {
    if (!state.showTools || context.used.has(entry.tool_call_id)) return "";
    return renderToolResult(entry);
  }
  return "";
}

function visibleEntry(entry) {
  if (entry.role === "user") return true;
  if (entry.role === "assistant") {
    return (
      Boolean(entry.text) ||
      (state.showTools && entry.blocks.some((block) => block.type === "tool_call")) ||
      (state.showThinking && entry.blocks.some((block) => block.type === "thinking" && block.content))
    );
  }
  return entry.role === "tool" && state.showTools;
}

function appendEntries(entries) {
  const detail = state.sessionDetail;
  const transcript = document.querySelector("#session-detail .transcript");
  if (!detail || !transcript) return 0;
  const context = transcriptContext(detail, new Set(state.entryIds));
  let added = 0;
  for (const entry of entries) {
    if (state.entryIds.has(entry.id)) continue;
    state.entryIds.add(entry.id);
    if (entry.role === "tool" && entry.tool_call_id && updateToolResult(entry)) continue;
    const html = renderTranscriptEntry(entry, context);
    if (!html) continue;
    transcript.insertAdjacentHTML("beforeend", html);
    if (visibleEntry(entry)) added += 1;
  }
  bindTimeline();
  return added;
}

function updateToolResult(entry) {
  if (!state.showTools) return true;
  const row = [...document.querySelectorAll("#session-detail [data-tool-result]")].find((node) => node.dataset.toolResult === entry.tool_call_id);
  if (!row) return false;
  row.innerHTML = toolResultMarkup(entry.tool_call_id, entry);
  return true;
}

function addUsage(totals, usage) {
  if (!usage) return;
  totals.input += usage.prompt_tokens;
  totals.output += usage.completion_tokens;
  totals.cache_read += usage.cache_read_tokens;
  totals.cache_write += usage.cache_write_tokens;
  totals.cost += usage.cost || 0;
  totals.total = totals.input + totals.output;
}

function updateSessionHead(session) {
  const head = document.getElementById("session-head");
  if (head) updateView(head, renderSessionHead(session));
}

function refreshMetadata(detail) {
  const slots = new Map([...document.querySelectorAll("#session-detail [data-meta-entry]")].map((node) => [node.dataset.metaEntry, node]));
  const recordings = new Map([...document.querySelectorAll("#session-detail [data-recording-entry]")].map((node) => [node.dataset.recordingEntry, node]));
  const turns = new Map((detail.turns || []).map((item) => [item.trace_id, item]));
  const recordingIds = detail.recording_ids || {};
  const answers = lastAnswers(detail.entries);
  const measured = new Set();
  for (const entry of detail.entries) {
    if (entry.role === "user") {
      const first = !measured.has(entry.trace_id);
      if (first) measured.add(entry.trace_id);
      const slot = slots.get(entry.id);
      if (slot && first) slot.innerHTML = turns.has(entry.trace_id) ? userMeta(turns.get(entry.trace_id), answers.has(entry.trace_id)) : "";
      const controls = recordings.get(entry.id);
      if (controls && first) controls.innerHTML = (recordingIds[entry.trace_id] || []).map(recordingControls).join("");
    } else if (entry.role === "assistant") {
      const slot = slots.get(entry.id);
      if (slot) slot.innerHTML = assistantMetaMarkup(entry, turns.get(entry.trace_id), answers.get(entry.trace_id) === entry.id);
    }
  }
}

function bindFilters() {
  document.querySelectorAll("[data-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      state[button.dataset.filter] = !state[button.dataset.filter];
      button.setAttribute("aria-pressed", String(state[button.dataset.filter]));
      rerenderTranscript();
    });
  });
}

function rerenderTranscript() {
  const detail = state.sessionDetail;
  const transcript = document.querySelector("#session-detail .transcript");
  if (!detail || !transcript) return;
  updateView(transcript, renderTranscript(detail));
  bindTimeline();
  state.conversationPinned = pinnedToBottom();
}

function renderContext(kind, key, letter, label, text) {
  const markup = esc(text).replace(/&lt;\/?[a-z_]+(?:(?!&gt;).)*&gt;/g, (tag) => `<span class="markup">${tag}</span>`);
  return contextShell(kind, key, letter, label, `${num(text.split("\n").length)} lines`, `<pre class="context-card">${markup}</pre>`);
}

function renderToolDefinitions(tools) {
  const definitions = tools
    .map(
      (tool) => `<details class="tool-def" data-key="tool-def-${esc(tool.name)}">
        <summary><span class="tool-name">${esc(tool.name)}</span></summary>
        <p>${esc(tool.description)}</p>
        <pre>${esc(JSON.stringify(tool.parameters, null, 2))}</pre>
      </details>`,
    )
    .join("");
  return contextShell("tool-defs", "tool-defs", "T", "Tools", `${num(tools.length)} tools`, `<div class="context-card">${definitions}</div>`);
}

function contextShell(kind, key, letter, label, size, body) {
  return `<article class="message context ${kind}">
    <div class="avatar-col"><span class="role">${letter}</span><span class="thread"></span></div>
    <details class="message-body" data-key="${esc(key)}">
      <summary class="message-head"><strong>${esc(label)}</strong><span>${esc(size)}</span></summary>
      ${body}
    </details>
  </article>`;
}

function messageShell(entry, body, roleClass, letter, label, meta = "") {
  return `<article class="message ${roleClass}">
    <div class="avatar-col"><span class="role">${letter}</span><span class="thread"></span></div>
    <div class="message-body">
      <div class="message-head"><strong>${esc(label)}</strong><span>${esc(time(entry.timestamp))}</span>${meta}</div>
      ${body}
    </div>
  </article>`;
}

function renderUserMessage(entry, turn, recordingIds, answered) {
  const controls = `<span class="meta-slot" data-recording-entry="${esc(entry.id)}">${recordingIds.map(recordingControls).join("")}</span>`;
  const body = `<p>${esc(entry.text)}</p><span class="meta-slot" data-meta-entry="${esc(entry.id)}">${turn ? userMeta(turn, answered) : ""}</span>`;
  return messageShell(entry, body, "user", "U", "You", controls);
}

function recordingControls(recordingId) {
  const active = state.playing === recordingId;
  return `<button type="button" class="chip play" data-recording-id="${esc(recordingId)}" aria-pressed="${active}">${active ? "stop" : "play"}</button><a class="chip" href="/recordings#${encodeURIComponent(recordingId)}">open</a>`;
}

function userMeta(turn, answered) {
  const stt = turn.stages.find((stage) => stage.stage === "speech_to_text");
  const parts = [
    stt ? ["stt", ms(stt.ms)] : null,
    stt && turn.speech_seconds ? ["rtf", (stt.ms / 1000 / turn.speech_seconds).toFixed(2)] : null,
    turn.wait_ms !== null ? ["wait", ms(turn.wait_ms)] : null,
    turn.speech_seconds ? ["audio", `${turn.speech_seconds.toFixed(1)} s`] : null,
  ].filter(Boolean);
  const failures = answered ? placedFailures(turn, true) : turn.failures || [];
  return `<div class="chips">${parts.map(([key, value]) => `<span class="chip">${esc(key)} <b>${esc(value)}</b></span>`).join("")}</div>${failuresMarkup(failures)}`;
}

function renderAssistantMessage(entry, turn, cache, last) {
  const body = `<p>${esc(entry.text)}</p><span class="meta-slot" data-meta-entry="${esc(entry.id)}">${assistantMetaMarkup(entry, turn, last)}</span>`;
  const model = entry.model || turn?.model;
  const meta = `${cache}${model ? `<span class="model">${esc(model)}</span>` : ""}`;
  return messageShell(entry, body, "assistant", "R", "Me", meta);
}

function assistantMetaMarkup(entry, turn, last) {
  const timings = entry.text && turn && state.showTimings ? latencyBar(turn) : "";
  return timings + (last ? failuresMarkup(placedFailures(turn, false)) : "");
}

function latencyBar(turn) {
  const timeline = turn.timeline;
  if (!timeline?.total) return "";
  const tokens = turn.tokens;
  const tokenRow = tokens
    ? `<div class="latency-tokens">
        <span><em>in</em>${num(tokens.input)}</span>
        <span><em>cached</em>${num(tokens.cached)} (${tokens.input ? Math.round((tokens.cached / tokens.input) * 100) : 0}%)</span>
        <span><em>out</em>${num(tokens.output)}</span>
        ${turn.tokens_per_second ? `<span><em>speed</em>${turn.tokens_per_second} tok/s</span>` : ""}
      </div>`
    : "";
  return `<div class="latency-card">
    <div class="latency-head"><span>first audio</span><b>${num(timeline.total)} ms</b></div>
    ${timelineMarkup(timeline)}
    ${tokenRow}
  </div>`;
}

function pretty(value) {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function renderToolCallMessage(entry, block, result, cache) {
  const resultRow = result ? toolResultMarkup(block.id, result) : `<span class="label">result</span><pre>(no result)</pre>`;
  const body = `<div class="tool-card">
    <div class="tool-row"><span class="label">input</span><pre data-scroll="tool-input-${esc(block.id)}">${esc(pretty(block.arguments || "{}"))}</pre></div>
    <div class="tool-row" data-tool-result="${esc(block.id)}">${resultRow}</div>
  </div>`;
  return `<article class="message tool">
    <div class="avatar-col"><span class="role">T</span><span class="thread"></span></div>
    <div class="message-body">
      <div class="message-head"><strong>Tool call</strong><span class="tool-name">${esc(block.name)}()</span><span>${esc(time(entry.timestamp))}</span>${cache}</div>
      ${body}
    </div>
  </article>`;
}

function renderToolResult(entry) {
  const body = `<div class="tool-card">
    <div class="tool-row">${toolResultMarkup(entry.tool_call_id || entry.id, entry)}</div>
  </div>`;
  return `<article class="message tool">
    <div class="avatar-col"><span class="role">T</span><span class="thread"></span></div>
    <div class="message-body">
      <div class="message-head"><strong>Tool result</strong><span>${esc(time(entry.timestamp))}</span></div>
      ${body}
    </div>
  </article>`;
}

function toolResultMarkup(toolCallId, result) {
  const photos = result.blocks
    .filter((block) => block.type === "image")
    .map((block) => `<button type="button" class="photo" data-photo title="Show larger"><img src="/api/photos/${encodeURIComponent(block.id)}" alt="photo no longer kept" loading="lazy"></button>`)
    .join("");
  return `<span class="label">result</span><pre data-scroll="tool-result-${esc(toolCallId)}">${esc(pretty(result.text || "(empty)"))}</pre>${photos}`;
}
const player = new Audio();

function togglePlayback(recordingId) {
  if (state.playing === recordingId && !player.paused) {
    player.pause();
    state.playing = null;
  } else {
    player.src = `/api/recordings/${encodeURIComponent(recordingId)}/audio`;
    player.play().catch(() => {
      if (state.playing !== recordingId) return;
      state.playing = null;
      markPlaying();
    });
    state.playing = recordingId;
  }
  markPlaying();
}

function markPlaying() {
  document.querySelectorAll("[data-recording-id]").forEach((button) => {
    const active = button.dataset.recordingId === state.playing;
    button.setAttribute("aria-pressed", String(active));
    button.textContent = active ? "stop" : "play";
  });
}

player.addEventListener("ended", () => {
  state.playing = null;
  markPlaying();
});

document.addEventListener("click", (event) => {
  const button = event.target instanceof Element ? event.target.closest("[data-recording-id]") : null;
  if (button) togglePlayback(button.dataset.recordingId);
});

document.addEventListener("click", (event) => {
  const photo = event.target instanceof Element ? event.target.closest("[data-photo]") : null;
  if (photo) photo.classList.toggle("open");
});

const recordingKinds = {
  recordings: { empty: "Nothing recorded yet.", showsScore: false },
  "false-wakes": { empty: "No false wakes kept yet.", showsScore: true },
};

function recordingHash(recordingId) {
  const prefix = state.recordingKind === "recordings" ? "" : `${state.recordingKind}/`;
  return `#${prefix}${encodeURIComponent(recordingId)}`;
}

function hashedRecordingId() {
  const prefix = state.recordingKind === "recordings" ? "#" : `#${state.recordingKind}/`;
  return location.hash.startsWith(prefix) ? decodeURIComponent(location.hash.slice(prefix.length)) : "";
}

function selectRecordingKind(kindName) {
  state.recordingKind = kindName;
  state.recording = null;
  document.querySelectorAll("#recording-kinds button[data-kind]").forEach((item) => item.setAttribute("aria-pressed", String(item.dataset.kind === kindName)));
}

async function recordings() {
  const kindName = state.recordingKind;
  const kind = recordingKinds[kindName];
  const data = await get(`/api/${kindName}`);
  if (state.recordingKind !== kindName) return;
  document.getElementById("false-wake-count").textContent = data.false_wake_count;
  const list = document.getElementById("recording-list");
  const listed = data.recordings;
  const notice = data.enabled
    ? ""
    : `<div class="empty">Recording is off. Set stt.recordings.enabled to true to keep what the speech-to-text model hears.</div>`;
  const rows = listed
    .map(
      (item) => `<button class="session-item" data-id="${esc(item.id)}" aria-selected="${state.recording === item.id}">
        <span class="session-title"><span class="session-mark"></span><strong>${esc(item.transcript || "(empty transcript)")}</strong></span>
        <small>${esc(moment(item.started_at))} / ${num(item.duration, 1)} s${kind.showsScore ? ` / score ${num(item.score, 2)}` : ""}</small>
      </button>`,
    )
    .join("");
  updateView(list, notice + (rows || `<div class="empty">${kind.empty}</div>`));
  list.querySelectorAll("button[data-id]").forEach((button) => {
    button.addEventListener("click", () => {
      history.replaceState(null, "", recordingHash(button.dataset.id));
      showRecording(button.dataset.id);
    });
  });
  if (state.recording) return;
  const initial = hashedRecordingId() || listed[0]?.id;
  if (initial) await showRecording(initial);
  else document.getElementById("recording-detail").innerHTML = `<div class="empty">Select a recording.</div>`;
}

const hashedKind = location.hash.match(/^#([a-z-]+)\//)?.[1];
if (page === "recordings" && hashedKind in recordingKinds) selectRecordingKind(hashedKind);

document.querySelectorAll("#recording-kinds button[data-kind]").forEach((button) => {
  button.addEventListener("click", () => {
    if (state.recordingKind === button.dataset.kind) return;
    selectRecordingKind(button.dataset.kind);
    history.replaceState(null, "", location.pathname);
    document.getElementById("recording-detail").innerHTML = `<div class="empty">Select a recording.</div>`;
    markBusy(document.getElementById("recording-list"), recordings).catch(() => {});
  });
});

async function showRecording(recordingId) {
  const kindName = state.recordingKind;
  state.recording = recordingId;
  document.querySelectorAll("#recording-list button[data-id]").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.id === recordingId));
  });
  const detail = document.getElementById("recording-detail");
  const path = `/api/${kindName}/${encodeURIComponent(recordingId)}`;
  const recording = await markBusy(detail, () => get(path)).catch(() => null);
  if (state.recording !== recordingId || state.recordingKind !== kindName) return;
  detail.innerHTML = recording
    ? renderRecording(recording, kindName)
    : `<div class="empty">Recording not found.</div>`;
}

function renderRecording(recording, kindName) {
  const audio = `/api/${kindName}/${encodeURIComponent(recording.id)}/audio`;
  const stats = [
    ["Started", moment(recording.started_at)],
    ["Duration", `${num(recording.duration, 2)} s`],
    ...(recordingKinds[kindName].showsScore ? [["Wake score", num(recording.score, 3)]] : []),
  ];
  return `<div class="detail-head">
      <div class="detail-title"><h2>${esc(recording.transcript || "(empty transcript)")}</h2><span class="mono muted">${esc(recording.trace_id ? `trace ${recording.trace_id}` : recording.id)}</span></div>
      <a class="action" href="${audio}" download="${esc(recording.id)}.wav">download .wav</a>
    </div>
    <div class="stats-grid">${stats.map(([key, value]) => `<div class="stat-cell"><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`).join("")}</div>
    <div class="recording-body">
      <audio class="recording-audio" controls preload="metadata" src="${audio}"></audio>
    </div>`;
}

async function schedule() {
  const filter = state.jobFilter;
  const [data, history] = await Promise.all([get("/api/jobs"), get(`/api/jobs/history?job=${encodeURIComponent(filter)}`)]);
  if (filter !== state.jobFilter) return;
  const root = document.getElementById("schedule");
  const when = (value) => (value ? new Date(value).toLocaleString([], { weekday: "short", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "never");
  const options = history.filters
    .map((job) => `<option value="${esc(job.job)}"${job.job === state.jobFilter ? " selected" : ""}>${esc(jobLabel(job))}${job.kind === "system" ? "" : `: ${esc(shorten(job.text, 40))}`}</option>`)
    .join("");
  updateView(root, `
    <section class="panel">
      <div class="panel-title"><h2>System jobs</h2><span>${history.system_jobs.length} entries</span></div>
      <div class="note-list">
        ${history.error ? `<div class="empty">Last runs could not be read: ${esc(history.error)}</div>` : ""}
        ${history.system_jobs
          .map(
            (job) => `<article class="note note-row expanded"><div class="note-head"><span class="note-topic">${esc(job.name)} system</span><span>cron ${esc(job.schedule)}</span></div><p>${esc(job.description)}</p><div class="note-foot"><span>next ${esc(job.next_run ? when(job.next_run) : "now")}</span><span>last ${job.last_run ? `${esc(when(job.last_run.started))} ${runStatus(job.last_run)}` : "never"}</span></div></article>`,
          )
          .join("") || '<div class="empty">No system jobs.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>Jobs</h2><span>${esc(data.path)} / ${data.jobs.length} entries</span></div>
      <div class="note-list">
        ${data.error
          ? `<div class="empty">Jobs could not be read: ${esc(data.error)}</div>`
          : data.jobs
              .map(
                (job) => `<article class="note note-row expanded"><div class="note-head"><span class="note-topic">#${esc(job.id)} ${esc(job.kind)}</span><span>${esc(job.cron ? `cron ${job.cron}` : `at ${when(job.at)}`)}</span></div><p>${esc(job.text)}</p><div class="note-foot"><span>next ${esc(when(job.next_fire))}</span><span>last ${esc(when(job.last_fired))}</span></div></article>`,
              )
              .join("") || '<div class="empty">No scheduled jobs.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>Run history</h2><span class="run-filter">${esc(history.path)} / ${history.runs.length} shown<select id="job-filter" aria-label="Job"><option value="">all jobs</option>${options}</select></span></div>
      ${history.error
        ? `<div class="empty">Run history could not be read: ${esc(history.error)}</div>`
        : `<table><thead><tr><th>started</th><th>job</th><th>status</th><th>took</th><th>result</th></tr></thead>
            <tbody>${history.runs.map(runRow).join("") || '<tr><td colspan="5" class="empty">No runs yet.</td></tr>'}</tbody>
          </table>`}
    </section>`);
  document.getElementById("job-filter")?.addEventListener("change", (event) => {
    state.jobFilter = event.target.value;
    markBusy(root, schedule).catch(() => {});
  });
}

function jobLabel(entry) {
  return entry.kind === "system" ? entry.job : `#${entry.job} ${entry.kind}`;
}

function shorten(text, max) {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

function runStatus(run) {
  return `<span class="run-status ${esc(run.status)}">${esc(run.status)}</span>`;
}

function runRow(run) {
  const seconds = run.finished ? (new Date(run.finished) - new Date(run.started)) / 1000 : null;
  const took = seconds === null ? "n/a" : seconds < 60 ? `${Math.round(seconds)} s` : duration(seconds);
  const session = run.session_id ? `<a href="/conversations#${encodeURIComponent(run.session_id)}">session</a>` : "";
  return `<tr>
    <td class="mono">${esc(moment(run.started))}</td>
    <td><strong>${esc(jobLabel(run))}</strong><div class="muted">${esc(shorten(run.text, 80))}</div></td>
    <td>${runStatus(run)}</td>
    <td class="mono">${esc(took)}</td>
    <td>${run.error ? `<span class="error">${esc(run.error)}</span>` : ""} ${session}</td>
  </tr>`;
}

const VOICE_COLORS = ["#3987e5", "#d95926", "#199e70"];
const VOICE_OTHER_PERSON = "#d5c4a1";
const VOICE_UNKNOWN = "#7c6f64";
const VOICE_SAMPLE_SIZE = 10;
const SCORE_BIN = 0.05;
const VOICE_PAGE = 50;
const VOICE_PROFILE_LIMIT = 50;
const VOICE_MAP_WIDTH = 900;
const VOICE_MAP_HEIGHT = 360;
const VOICE_MAP_MIN_ZOOM = 0.25;
const VOICE_MAP_FIT_ZOOM = 0.8;
const VOICE_MAP_MAX_ZOOM = 40;
const VOICE_MAP_WHEEL_SPEED = 0.002;
const VOICE_MAP_DRAG_PX = 3;
const VOICE_DOT_RADIUS = 3.5;
const voiceMap = { started: false, worker: null, points: [], names: {}, positions: null, anchors: [], step: 0, done: false, view: voiceMapFit(), drag: null, dragged: false, hovered: null };

function voiceColors(people) {
  const ids = people.map((person) => person.id).sort();
  return new Map(ids.map((id, index) => [id, VOICE_COLORS[index] || VOICE_OTHER_PERSON]));
}

function voiceSwatch(color, hollow = false) {
  return `<span class="voice-swatch${hollow ? " hollow" : ""}" style="--swatch:${color}"></span>`;
}

function isUnknownVoice(speaker) {
  return !speaker || speaker.startsWith("unknown-");
}

function rate(part, whole) {
  return whole ? percent((100 * part) / whole) : "n/a";
}

async function voices() {
  const data = await get("/api/voices");
  state.voices = data;
  if (!state.voiceSample) state.voiceSample = voiceSample(data.messages);
  updateView(document.getElementById("voices"), voiceSummary(data));
  updateView(document.getElementById("voice-messages"), voiceMessages(data));
  document.getElementById("voice-message-note").textContent = `${data.messages.length} kept on the robot`;
  refreshVoiceViews();
  if (voiceMap.started) return;
  voiceMap.started = true;
  drawVoiceMap().catch((error) => showVoiceError(error.message));
}

function refreshVoiceViews() {
  if (!state.voices) return;
  updateView(document.getElementById("voice-details"), voiceDetails(state.voices));
  applyVoiceFocus();
}

function toggleVoice(kind, id) {
  const open = state.voiceOpen;
  state.voiceOpen = open?.kind === kind && open.id === id ? null : { kind, id };
  refreshVoiceViews();
}

function voiceSample(messages) {
  const unchecked = messages.filter((message) => !isUnknownVoice(message.heard_as) && !message.checked);
  const shuffled = [...unchecked].sort(() => Math.random() - 0.5);
  return new Set(shuffled.slice(0, VOICE_SAMPLE_SIZE).map((message) => message.key));
}

function voiceSummary(data) {
  if (data.problem) {
    return `<section class="panel"><div class="empty error">I cannot read the voices yet: ${esc(data.problem)}.</div></section>`;
  }
  if (!data.enabled && !data.people.length) {
    return '<section class="panel"><div class="empty">Speaker recognition is off. Set speakers.enabled to true.</div></section>';
  }
  return `
    <div class="voice-error" id="voice-error" role="alert"></div>
    ${voiceAccuracy(data.accuracy)}`;
}

function voiceDetails(data) {
  if (data.problem || (!data.enabled && !data.people.length)) return "";
  const colors = voiceColors(data.people);
  return `
    ${voicePeople(data.people, colors)}
    ${voiceGroups(data.groups, data.people)}
    ${voiceScores(data.messages, data.thresholds)}`;
}

function voiceAccuracy(accuracy) {
  const checked = accuracy.checked_right + accuracy.checked_wrong;
  const interval = accuracy.wrong_interval;
  const wrong = accuracy.wrong_rate === null
    ? "n/a"
    : `${percent(100 * accuracy.wrong_rate)}`;
  return `<section class="panel">
    <div class="panel-title"><h2>how often I am right</h2><span>the last ${accuracy.messages} spoken messages</span></div>
    <div class="grid three">
      ${stat("named", rate(accuracy.named, accuracy.messages), `${accuracy.named} named, ${accuracy.unknown} unknown`)}
      ${stat("wrong names", wrong, checked ? `${accuracy.checked_wrong} of ${checked} you checked${interval ? `, 95% between ${percent(100 * interval[0])} and ${percent(100 * interval[1])}` : ""}` : "pick to check in the messages below")}
      ${stat("corrected by people", String(accuracy.answered_corrected), `${accuracy.answered_confirmed} names that people confirmed`)}
    </div>
  </section>`;
}

function voicePeople(people, colors) {
  const rows = people.map((person) => {
    const checked = person.checked_right + person.checked_wrong;
    const row = `<tr ${voiceOpener("person", person.id)}>
      <td class="nowrap">${voiceSwatch(colors.get(person.id))}<b>${esc(person.name)}</b></td>
      <td>${voiceFill(person.voiceprints, VOICE_PROFILE_LIMIT, `${person.voiceprints} / ${VOICE_PROFILE_LIMIT}`)}</td>
      <td class="mono nowrap">${esc(moment(person.learned_at_ns / 1e6))}</td>
      <td class="mono nowrap">${checked ? `${person.checked_wrong} of ${checked} wrong` : '<span class="muted">none</span>'}</td>
      <td><div class="actions nowrap row-actions">
        <button type="button" class="action small" data-voice-action="rename" data-speaker-id="${esc(person.id)}" data-name="${esc(person.name)}">rename</button>
        <button type="button" class="action small" data-voice-action="forget" data-speaker-id="${esc(person.id)}" data-name="${esc(person.name)}">forget</button>
      </div></td>
    </tr>`;
    return voiceIsOpen("person", person.id) ? row + voicePersonVoices(person, people) : row;
  });
  return `<section class="panel">
    <div class="panel-title"><h2>people</h2><span>${people.length} known by voice</span></div>
    ${people.length
      ? `<table class="voice-list"><thead><tr><th>person</th><th>voiceprints</th><th>last learned</th><th>your checks</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table>`
      : '<div class="empty">I know no voices yet. Tell me who speaks, or name an unknown voice below.</div>'}
  </section>`;
}

function voicePersonVoices(person, people) {
  const others = people.filter((other) => other.id !== person.id);
  const rows = person.voices.map((voice) => `<tr data-key="${esc(voice.key)}">
      <td class="mono nowrap">${esc(moment(voice.at_ns / 1e6))}</td>
      <td>${voice.transcript === null ? '<span class="muted">message no longer kept</span>' : voiceSaid(voice.transcript, voice.recording_id)}</td>
      <td class="mono">${num(voice.fit, 2)}</td>
      <td><div class="chips voice-assign">${others.map((other) => voiceAssign("assign", voice.key, other.id, other.name)).join("")}${voiceAssign("unassign", voice.key, "", "nobody")}${voiceAssign("check", voice.key, "", "new…")}</div></td>
    </tr>`);
  return voiceExpansion(5, `
    <table><thead><tr><th>heard</th><th>transcript</th><th title="Similarity to the rest of the profile. A low fit is probably someone else">fit</th><th>move to</th></tr></thead><tbody>${rows.join("")}</tbody></table>`);
}

function voicePlay(recordingId) {
  const playing = state.playing === recordingId;
  return `<button type="button" class="chip play" data-recording-id="${esc(recordingId)}" aria-pressed="${playing}">${playing ? "stop" : "play"}</button>`;
}

function voiceGroups(groups, people) {
  const row = (group) => {
    const closest = group.similarities[0];
    const newest = group.voices[0];
    const line = `<tr ${voiceOpener("group", group.key)}>
      <td class="mono nowrap">${voiceSwatch(VOICE_UNKNOWN)}${esc(group.tag)}</td>
      <td class="mono">${group.size}</td>
      <td class="mono nowrap">${esc(moment(group.last_at_ns / 1e6))}</td>
      <td class="mono nowrap">${closest ? `${esc(closest.name)} <span class="muted">${num(closest.similarity, 2)}</span>` : '<span class="muted">none</span>'}</td>
      <td class="mono nowrap">${group.answers.map((answer) => `${esc(answer.name)} <span class="muted">×${answer.count}</span>`).join(", ") || '<span class="muted">none</span>'}</td>
      <td class="voice-newest">${newest?.transcript ? voiceSaid(newest.transcript, newest.recording_id) : ""}</td>
    </tr>`;
    return voiceIsOpen("group", group.key) ? line + voiceGroupVoices(group, people) : line;
  };
  const head = '<thead><tr><th>tag</th><th>messages</th><th>last heard</th><th title="The profile most similar to this voice">closest person</th><th title="A group gets a name at 3 messages and 2 answers with that name">answers</th><th>newest</th></tr></thead>';
  return `<section class="panel">
    <div class="panel-title"><h2>unknown voices</h2><span>${groups.length} groups in the pool</span></div>
    ${groups.length
      ? `<table class="voice-list">${head}<tbody>${groups.map(row).join("")}</tbody></table>`
      : '<div class="empty">No unknown voices.</div>'}
  </section>`;
}

function voiceGroupVoices(group, people) {
  const everyone = group.similarities.map((item) => `<button type="button" class="chip" data-voice-action="promote" data-key="${esc(group.key)}" data-speaker-id="${esc(item.id)}" data-name="${esc(item.name)}" data-size="${group.size}"><b>${esc(item.name)}</b> ${num(item.similarity, 2)}</button>`).join("");
  const rows = group.voices.map((voice) => `<tr data-key="${esc(voice.key)}">
      <td class="mono nowrap">${esc(moment(voice.at_ns / 1e6))}</td>
      <td>${voiceSaid(voice.transcript || "", voice.recording_id)}</td>
      <td class="mono">${num(voice.score, 2)}</td>
      <td><div class="chips voice-assign">${people.map((person) => voiceAssign("assign", voice.key, person.id, person.name)).join("")}${voiceAssign("check", voice.key, "", "new…")}</div></td>
    </tr>`);
  const all = group.voices.length < 2 ? "" : `<tr class="voice-all">
      <td></td>
      <td>all ${group.size} voices</td>
      <td></td>
      <td><div class="chips voice-assign">${everyone}<button type="button" class="chip" data-voice-action="name-group" data-key="${esc(group.key)}">new…</button></div></td>
    </tr>`;
  return voiceExpansion(6, `
    <table><thead><tr><th>heard</th><th>transcript</th><th title="Best score against the profiles when I heard it">score</th><th>move to</th></tr></thead><tbody>${all}${rows.join("")}</tbody></table>`);
}

function voiceExpansion(columns, content) {
  return `<tr class="voice-expand"><td colspan="${columns}">${content}</td></tr>`;
}

function voiceAssign(action, key, speakerId, label) {
  return `<button type="button" class="chip" data-voice-action="${action}" data-key="${esc(key)}" data-speaker-id="${esc(speakerId)}" data-name="${esc(label)}">${esc(label)}</button>`;
}

function voiceIsOpen(kind, id) {
  const open = state.voiceOpen;
  return open?.kind === kind && open.id === id;
}

function voiceOpener(kind, id) {
  const open = voiceIsOpen(kind, id);
  return `class="voice-row${open ? " selected" : ""}" tabindex="0" aria-expanded="${open}" data-voice-open="${kind}" data-id="${esc(id)}"`;
}

function voiceFill(value, whole, label) {
  const share = Math.max(0, Math.min(1, value / whole));
  return `<span class="voice-fill"><span class="voice-fill-track"><span style="width:${(100 * share).toFixed(1)}%"></span></span><span class="mono">${esc(label)}</span></span>`;
}

function voiceSaid(text, recordingId) {
  return `<div class="voice-said">${recordingId ? voicePlay(recordingId) : ""}<span>${esc(text)}</span></div>`;
}

function voiceScores(messages, thresholds) {
  return `<section class="panel">
    <div class="panel-title"><h2>match scores</h2><span>best score of each message against the nearest profile</span></div>
    ${scoreHistogram(messages, thresholds)}
  </section>`;
}

function scoreHistogram(messages, thresholds) {
  const scores = messages.map((message) => message.score).filter((score) => score !== null);
  if (!scores.length) return '<div class="empty">No scores yet.</div>';
  const low = Math.min(0, Math.floor(Math.min(...scores) / SCORE_BIN) * SCORE_BIN);
  const bins = Array.from({ length: Math.round((1 - low) / SCORE_BIN) }, (_, index) => ({ from: low + index * SCORE_BIN, count: 0 }));
  scores.forEach((score) => {
    const index = Math.min(bins.length - 1, Math.max(0, Math.floor((score - low) / SCORE_BIN)));
    bins[index].count += 1;
  });
  const top = niceMax(bins.map((bin) => bin.count));
  const at = (value) => `${(((value - low) / (1 - low)) * 100).toFixed(2)}%`;
  const share = (part) => percent((100 * part) / scores.length);
  const named = scores.filter((score) => score >= thresholds.match).length;
  const bars = bins
    .map((bin) => {
      const kind = bin.from + SCORE_BIN / 2 >= thresholds.match ? "named" : "unknown";
      return `<div class="score-bar ${kind}" style="left:calc(${at(bin.from)} + 1px);width:calc(${at(low + SCORE_BIN)} - 2px);height:${((100 * bin.count) / top).toFixed(1)}%" title="${bin.from.toFixed(2)} to ${(bin.from + SCORE_BIN).toFixed(2)}: ${bin.count} messages"></div>`;
    })
    .join("");
  const grid = [top, top / 2]
    .map((value) => `<div class="score-grid" style="bottom:${((100 * value) / top).toFixed(1)}%"><span>${compact(value)}</span></div>`)
    .join("");
  const rules = [["match", thresholds.match], ["learn", thresholds.learn]]
    .map(([label, value]) => `<div class="score-rule ${label}" style="left:${at(value)}"><span>${label} ${value.toFixed(2)}</span></div>`)
    .join("");
  const ticks = Array.from({ length: Math.round((1 - low) / 0.2) + 1 }, (_, index) => low + index * 0.2)
    .map((value) => `<span style="left:${at(value)}">${value.toFixed(1)}</span>`)
    .join("");
  return `<div class="score-chart">
      <div class="score-plot">${grid}${bars}${rules}</div>
      <div class="score-ticks mono">${ticks}</div>
    </div>
    <div class="grid two score-stats">
      ${stat("named by score", share(named), `${named} at or above match`)}
      ${stat("unknown", share(scores.length - named), `${scores.length - named} below match: they wait in the pool`)}
    </div>`;
}

function voiceMessages(data) {
  const colors = voiceColors(data.people);
  const names = voiceNames(data);
  const filter = state.voiceFilter || "all";
  const shown = data.messages.filter((message) => {
    if (filter === "named") return !isUnknownVoice(message.heard_as);
    if (filter === "unknown") return isUnknownVoice(message.heard_as);
    if (filter === "check") return state.voiceSample.has(message.key);
    return true;
  });
  const buttons = [["all", "all"], ["named", "named"], ["unknown", "unknown"], ["check", "to check"]]
    .map(([value, label]) => `<button type="button" data-voice-filter="${value}" aria-pressed="${filter === value}">${label}</button>`)
    .join("");
  const limit = state.voiceShown || VOICE_PAGE;
  const rows = shown.slice(0, limit).map((message) => {
    const named = !isUnknownVoice(message.heard_as);
    return `<tr class="voice-message">
      <td class="mono nowrap">${esc(moment(message.at_ns / 1e6))}</td>
      <td>${voiceSaid(message.transcript, message.recording_id)}</td>
      <td class="mono nowrap">${voiceHeardAs(message, names, colors)}</td>
      <td class="mono">${num(message.score, 2)}</td>
      <td class="mono nowrap">${voiceCorrection(message, names)}</td>
      <td><div class="actions nowrap row-actions">
        ${named ? `<button type="button" class="action small" data-voice-action="right" data-key="${esc(message.key)}" data-name="${esc(message.heard_as)}">right</button>` : ""}
        <button type="button" class="action small" data-voice-action="check" data-key="${esc(message.key)}">${named ? "wrong" : "who"}</button>
      </div></td>
    </tr>`;
  });
  return `<div class="voice-filters"><div class="range compact" role="group" aria-label="Messages">${buttons}</div>${filter === "check" ? '<button type="button" class="action small" data-voice-action="new-sample">new sample</button>' : ""}</div>
    ${rows.length
      ? `<table class="voice-table"><thead><tr><th>heard</th><th>transcript</th><th title="The name I gave, and where the voiceprint is now when that changed">I said</th><th>score</th><th title="The name that people or you gave later">correction</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table>`
      : '<div class="empty">No messages here.</div>'}
    ${shown.length > limit ? `<div class="voice-more"><button type="button" class="action small" data-voice-action="more">show ${Math.min(VOICE_PAGE, shown.length - limit)} more of ${shown.length - limit}</button></div>` : ""}`;
}

function voiceNames(data) {
  return new Map([
    ...data.people.map((person) => [person.id, person.name]),
    ...data.groups.map((group) => [group.key, group.tag]),
  ]);
}

function voiceHeardAs(message, names, colors) {
  const color = isUnknownVoice(message.heard_as) ? VOICE_UNKNOWN : colors.get(message.heard_as) || VOICE_OTHER_PERSON;
  const heard = names.get(message.heard_as) || message.heard_as;
  const now = message.profile || message.group;
  const moved = now ? names.get(now) || now : heard;
  const said = `${voiceSwatch(color)}${esc(heard)}`;
  return moved === heard ? said : `${said} <span class="muted">→ ${esc(moved)}</span>`;
}

function voiceCorrection(message, names) {
  const parts = [];
  if (message.answered_name) parts.push(`<span class="muted">people:</span> ${esc(message.answered_name)}`);
  if (message.checked) {
    parts.push(message.checked === message.heard_as
      ? '<span class="muted">you:</span> <span class="voice-right">right</span>'
      : `<span class="muted">you:</span> <span class="voice-wrong">${esc(names.get(message.checked) || message.checked)}</span>`);
  }
  return parts.join(" · ");
}

function voiceFocus() {
  if (voiceMap.hovered !== null) return (point) => point.key === voiceMap.hovered;
  const open = state.voiceOpen;
  if (open?.kind === "person") return (point) => point.kind === "profile" && point.label === open.id;
  if (open?.kind === "group") return (point) => point.group === open.id;
  return null;
}

function applyVoiceFocus() {
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!svg) return;
  const focus = voiceFocus();
  svg.classList.toggle("focus", Boolean(focus));
  svg.querySelectorAll(".voice-dot").forEach((dot) => {
    dot.classList.toggle("focused", Boolean(focus?.(voiceMap.points[Number(dot.dataset.index)])));
  });
}

async function drawVoiceMap() {
  startVoiceMap(await get("/api/voices/map"));
}

async function refreshVoiceMap() {
  const data = await get("/api/voices/map");
  const sameNames = JSON.stringify(data.names) === JSON.stringify(voiceMap.names);
  const samePoints = data.points.length === voiceMap.points.length && data.points.every((point, index) => point.key === voiceMap.points[index].key);
  if (!voiceMap.positions || !sameNames || !samePoints) return startVoiceMap(data);
  voiceMap.points = data.points;
  renderVoiceMap();
}

function startVoiceMap(data) {
  const root = document.getElementById("voice-map");
  voiceMap.worker?.terminate();
  Object.assign(voiceMap, { worker: null, points: data.points, names: data.names, positions: null, anchors: [], step: 0, done: false, view: voiceMapFit() });
  if (data.problem || data.points.length < 3) {
    root.innerHTML = `<div class="empty">${data.problem ? "No map until I can read the voices." : "The map needs at least 3 voiceprints."}</div>`;
    return;
  }
  const dimensions = voiceVector(data.points[0].vector).length;
  const vectors = new Float32Array(data.points.length * dimensions);
  data.points.forEach((point, index) => vectors.set(voiceVector(point.vector), index * dimensions));
  root.innerHTML = voiceMapShell();
  const worker = new Worker("/static/tsne.js");
  voiceMap.worker = worker;
  worker.onmessage = (event) => {
    voiceMap.positions = event.data.positions;
    voiceMap.step = event.data.step;
    voiceMap.done = event.data.done;
    renderVoiceMap();
  };
  worker.postMessage({ vectors, dimensions });
}

function voiceVector(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let index = 0; index < raw.length; index += 1) bytes[index] = raw.charCodeAt(index);
  return new Float32Array(bytes.buffer);
}

function voiceMapPeople() {
  const people = Object.keys(voiceMap.names).sort();
  return new Map(people.map((id, index) => [id, VOICE_COLORS[index] || VOICE_OTHER_PERSON]));
}

function voiceMapShell() {
  const legend = [
    ...[...voiceMapPeople()].map(([id, color]) => `<span class="chip">${voiceSwatch(color)}<b>${esc(voiceMap.names[id])}</b></span>`),
    `<span class="chip">${voiceSwatch(VOICE_UNKNOWN)}unknown voices</span>`,
    `<span class="chip">${voiceSwatch(VOICE_OTHER_PERSON, true)}named by score, not in the profile</span>`,
  ].join("");
  return `
    <div class="voice-map-head">
      <div class="chips">${legend}</div>
      <div class="voice-map-tools">
        <span class="voice-map-status">computing the map</span>
        <div class="range compact" role="group" aria-label="Zoom">
          <button type="button" data-voice-action="zoom-out" aria-label="Zoom out">−</button>
          <button type="button" data-voice-action="zoom-fit">fit</button>
          <button type="button" data-voice-action="zoom-in" aria-label="Zoom in">+</button>
        </div>
        <button type="button" class="action small" data-voice-action="redraw-map">redraw</button>
      </div>
    </div>
    <div class="voice-map-body">
      <svg class="voice-map" viewBox="0 0 ${VOICE_MAP_WIDTH} ${VOICE_MAP_HEIGHT}" role="img" aria-label="Map of voiceprints. Drag to move, scroll to zoom.">
        <g class="voice-map-view"></g>
        <g class="voice-map-labels"></g>
      </svg>
      <div class="plot-tip voice-tip" hidden></div>
    </div>`;
}

function renderVoiceMap() {
  const { points, positions, names } = voiceMap;
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!positions || !svg) return;
  const colors = voiceMapPeople();
  const xs = points.map((_, index) => positions[index * 2]);
  const ys = points.map((_, index) => positions[index * 2 + 1]);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const margin = 16;
  const scaleX = (value) => margin + ((value - minX) / (maxX - minX || 1)) * (VOICE_MAP_WIDTH - 2 * margin);
  const scaleY = (value) => margin + ((value - minY) / (maxY - minY || 1)) * (VOICE_MAP_HEIGHT - 2 * margin);
  const layer = { heard: 0, pool: 1, profile: 2 };
  const order = points.map((_, index) => index).sort((a, b) => layer[points[a].kind] - layer[points[b].kind]);
  const radius = (VOICE_DOT_RADIUS / voiceMap.view.k).toFixed(3);
  const marks = order.map((index) => {
    const point = points[index];
    const color = point.kind === "pool" ? VOICE_UNKNOWN : colors.get(point.label) || VOICE_OTHER_PERSON;
    const hollow = point.kind === "heard";
    return `<circle cx="${scaleX(xs[index]).toFixed(1)}" cy="${scaleY(ys[index]).toFixed(1)}" r="${radius}" class="voice-dot${hollow ? " hollow" : ""}" style="--dot:${color}" data-index="${index}"/>`;
  });
  voiceMap.anchors = [...colors.keys()].flatMap((id) => {
    const own = points.flatMap((point, index) => (point.kind === "profile" && point.label === id ? [index] : []));
    if (!own.length) return [];
    const x = own.reduce((total, index) => total + scaleX(xs[index]), 0) / own.length;
    const y = own.reduce((total, index) => total + scaleY(ys[index]), 0) / own.length;
    return [{ name: names[id], x, y }];
  });
  svg.querySelector(".voice-map-view").innerHTML = marks.join("");
  document.querySelector("#voice-map .voice-map-status").textContent = voiceMap.done ? `${points.length} voiceprints` : `computing, step ${voiceMap.step}`;
  placeVoiceMap();
  applyVoiceFocus();
}

function placeVoiceMap() {
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!svg) return;
  const { x, y, k } = voiceMap.view;
  svg.querySelector(".voice-map-view").setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${k.toFixed(4)})`);
  svg.querySelector(".voice-map-labels").innerHTML = voiceMap.anchors
    .map((anchor) => `<text x="${(anchor.x * k + x).toFixed(1)}" y="${(anchor.y * k + y - 12).toFixed(1)}" class="voice-label" text-anchor="middle">${esc(anchor.name)}</text>`)
    .join("");
}

function zoomVoiceMap(factor, center = { x: VOICE_MAP_WIDTH / 2, y: VOICE_MAP_HEIGHT / 2 }) {
  const { view } = voiceMap;
  const k = Math.min(Math.max(view.k * factor, VOICE_MAP_MIN_ZOOM), VOICE_MAP_MAX_ZOOM);
  setVoiceMapView({ x: center.x - ((center.x - view.x) * k) / view.k, y: center.y - ((center.y - view.y) * k) / view.k, k });
}

function setVoiceMapView(view) {
  voiceMap.view = view;
  const radius = (VOICE_DOT_RADIUS / view.k).toFixed(3);
  document.querySelectorAll("#voice-map .voice-dot").forEach((dot) => dot.setAttribute("r", radius));
  placeVoiceMap();
}

function voiceMapFit() {
  return { x: (VOICE_MAP_WIDTH * (1 - VOICE_MAP_FIT_ZOOM)) / 2, y: (VOICE_MAP_HEIGHT * (1 - VOICE_MAP_FIT_ZOOM)) / 2, k: VOICE_MAP_FIT_ZOOM };
}

function voiceMapCoordinates(svg, event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function voiceMapPoint(event) {
  const dot = event.target instanceof Element ? event.target.closest(".voice-dot") : null;
  return dot ? voiceMap.points[Number(dot.dataset.index)] : null;
}

function showVoiceMapTip(event) {
  const tip = document.querySelector(".voice-tip");
  if (!tip) return;
  const point = voiceMap.drag ? null : voiceMapPoint(event);
  if (!point) {
    tip.hidden = true;
    return;
  }
  const where = point.kind === "profile" ? "in the profile" : point.kind === "pool" ? "in the pool" : "named by score";
  tip.textContent = `${voiceMap.names[point.label] || point.label}, ${where}, ${moment(point.at_ns / 1e6)}: ${point.transcript || "no transcript"}`;
  const box = document.querySelector("#voice-map .voice-map-body").getBoundingClientRect();
  tip.style.left = `${event.clientX - box.left}px`;
  tip.style.top = `${event.clientY - box.top}px`;
  tip.hidden = false;
}

function dragVoiceMap(event) {
  const { drag } = voiceMap;
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!drag || !svg) return;
  if (!event.buttons) {
    endVoiceMapDrag();
    return;
  }
  if (!drag.moved && Math.hypot(event.clientX - drag.clientX, event.clientY - drag.clientY) < VOICE_MAP_DRAG_PX) return;
  if (!drag.moved) {
    drag.moved = true;
    svg.setPointerCapture(event.pointerId);
    svg.classList.add("dragging");
  }
  const point = voiceMapCoordinates(svg, event);
  voiceMap.view = { ...voiceMap.view, x: voiceMap.view.x + point.x - drag.x, y: voiceMap.view.y + point.y - drag.y };
  drag.x = point.x;
  drag.y = point.y;
  placeVoiceMap();
}

function endVoiceMapDrag() {
  voiceMap.dragged = Boolean(voiceMap.drag?.moved);
  voiceMap.drag = null;
  document.querySelector("#voice-map svg.voice-map")?.classList.remove("dragging");
}

const voiceMapRoot = document.getElementById("voice-map");

voiceMapRoot?.addEventListener("pointerdown", (event) => {
  const svg = event.target instanceof Element ? event.target.closest("svg.voice-map") : null;
  if (!svg || event.button !== 0) return;
  const point = voiceMapCoordinates(svg, event);
  voiceMap.drag = { clientX: event.clientX, clientY: event.clientY, x: point.x, y: point.y, moved: false };
});

voiceMapRoot?.addEventListener("pointermove", (event) => {
  dragVoiceMap(event);
  showVoiceMapTip(event);
});

voiceMapRoot?.addEventListener("pointerup", endVoiceMapDrag);
voiceMapRoot?.addEventListener("pointercancel", endVoiceMapDrag);

voiceMapRoot?.addEventListener(
  "wheel",
  (event) => {
    const svg = event.target instanceof Element ? event.target.closest("svg.voice-map") : null;
    if (!svg) return;
    event.preventDefault();
    zoomVoiceMap(Math.exp(-event.deltaY * VOICE_MAP_WHEEL_SPEED), voiceMapCoordinates(svg, event));
  },
  { passive: false },
);

voiceMapRoot?.addEventListener("click", (event) => {
  if (voiceMap.dragged) {
    voiceMap.dragged = false;
    return;
  }
  const point = voiceMapPoint(event);
  if (point?.recording_id) togglePlayback(point.recording_id);
});

function showVoiceError(message) {
  const node = document.getElementById("voice-error");
  if (node) node.textContent = message;
}

async function voicePost(path, body) {
  const response = await fetch(`/api/voices/${path}`, {
    method: "POST",
    headers: { "X-Dashboard": "1", "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(errorText(await response.text()));
}

function errorText(body) {
  try {
    return JSON.parse(body).error || body;
  } catch {
    return body;
  }
}

async function runVoiceAction(button) {
  const { voiceAction: action, key, speakerId, name } = button.dataset;
  if (action === "redraw-map") return drawVoiceMap();
  if (action === "zoom-in") return zoomVoiceMap(2);
  if (action === "zoom-out") return zoomVoiceMap(0.5);
  if (action === "zoom-fit") return setVoiceMapView(voiceMapFit());
  if (action === "more") {
    state.voiceShown = (state.voiceShown || VOICE_PAGE) + VOICE_PAGE;
    return updateView(document.getElementById("voice-messages"), voiceMessages(state.voices));
  }
  if (action === "new-sample") {
    state.voiceSample = voiceSample(state.voices.messages);
    return voices();
  }
  if (action === "right") {
    await voicePost("check", { key, name });
  } else if (action === "check") {
    const answer = window.prompt("Who spoke this message? Give a name or an id.");
    if (!answer) return;
    await voicePost("check", { key, name: answer });
  } else if (action === "assign") {
    await voicePost("assign", { key, speaker_id: speakerId });
  } else if (action === "unassign") {
    await voicePost("unassign", { key });
  } else if (action === "name-group") {
    const answer = window.prompt("Who is this voice? All its messages go into that person's profile.");
    if (!answer) return;
    await voicePost("name-group", { key, name: answer });
  } else if (action === "promote") {
    const count = Number(button.dataset.size);
    if (!window.confirm(`Put ${count} message${count === 1 ? "" : "s"} of this voice into the profile of ${name}?`)) return;
    await voicePost("promote-group", { key, speaker_id: speakerId });
  } else if (action === "rename") {
    const answer = window.prompt(`New name for ${name}:`, name);
    if (!answer || answer === name) return;
    await voicePost("rename", { speaker_id: speakerId, name: answer });
  } else if (action === "forget") {
    if (!window.confirm(`Forget the voice of ${name}? Ricky deletes the profile. The messages stay.`)) return;
    await voicePost("forget", { speaker_id: speakerId });
  }
  showVoiceError("");
  voiceMap.hovered = null;
  await voices();
  await refreshVoiceMap();
}

function hoverVoice(key) {
  if (voiceMap.hovered === key) return;
  voiceMap.hovered = key;
  applyVoiceFocus();
}

document.getElementById("voice-details")?.addEventListener("mouseover", (event) => {
  const row = event.target instanceof Element ? event.target.closest(".voice-expand tr[data-key]") : null;
  hoverVoice(row ? row.dataset.key : null);
});

document.getElementById("voice-details")?.addEventListener("mouseleave", () => hoverVoice(null));

document.addEventListener("keydown", (event) => {
  const row = event.target instanceof Element ? event.target.closest("[data-voice-open]") : null;
  if (row && event.key === "Enter") toggleVoice(row.dataset.voiceOpen, row.dataset.id);
});

["voices", "voice-details", "voice-messages", "voice-map"].forEach((id) => {
  document.getElementById(id)?.addEventListener("click", (event) => {
    const button = event.target instanceof Element ? event.target.closest("button[data-voice-action]") : null;
    if (button) markBusy(button, () => runVoiceAction(button)).catch((error) => showVoiceError(error.message));
    const row = event.target instanceof Element && !event.target.closest("button") ? event.target.closest("[data-voice-open]") : null;
    if (row) toggleVoice(row.dataset.voiceOpen, row.dataset.id);
    const filter = event.target instanceof Element ? event.target.closest("button[data-voice-filter]") : null;
    if (filter) {
      state.voiceFilter = filter.dataset.voiceFilter;
      state.voiceShown = VOICE_PAGE;
      updateView(document.getElementById("voice-messages"), voiceMessages(state.voices));
    }
  });
});

async function memory() {
  const data = await get("/api/memory");
  const root = document.getElementById("memory");
  updateView(root, `
    <section class="panel">
      <div class="panel-title"><h2>Pinned</h2><span>memory.md to system prompt</span></div>
      <pre class="memory-pinned" data-scroll="pinned">${esc(data.pinned || "Pinned memory is empty.")}</pre>
      <div class="memory-foot"><span>≈${Math.ceil((data.pinned || "").length / 4)} tokens</span><span>${data.pinned_modified ? `saved ${date(data.pinned_modified * 1000)}` : "not saved"}</span></div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>Notes</h2><span>${esc(data.notes_path)} / ${data.notes.length} entries</span></div>
      <div class="note-list">
        ${data.notes_error
          ? `<div class="empty">Notes could not be read: ${esc(data.notes_error)}</div>`
          : data.notes
              .map(
                (note) => `<article class="note note-row expanded"><div class="note-head"><span class="note-topic">#${esc(note.id)}</span><span>${esc([note.due ? `due ${note.due}` : null, note.expires ? `until ${note.expires}` : "no expiry"].filter(Boolean).join(" / "))}</span></div><p>${esc(note.text)}</p><div class="note-foot"><span>${esc(note.created)}</span></div></article>`,
              )
              .join("") || '<div class="empty">No notes yet.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>Topics</h2><span>${esc(data.topics_path)} / ${data.topics.length} entries</span></div>
      <div class="memory-search"><label class="search"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg><input id="memory-search" type="search" value="${esc(state.memory)}" placeholder="Search what I remember"></label></div>
      <div class="note-list">
        ${data.topics
          .map(
            (topic) => `<article class="note note-row topic-row" data-topic="${esc(topic.topic)}" data-search="${esc(`${topic.topic} ${topic.content}`.toLowerCase())}"><div class="note-head"><span class="note-topic">${esc(topic.topic)}</span><span>${topic.content.trim().split(/\s+/).length} words</span></div><p>${esc(topic.content)}</p><div class="note-foot"><button type="button" class="note-toggle">read all</button><span>${esc(date(topic.modified * 1000))}</span></div></article>`,
          )
          .join("") || '<div class="empty">No topics yet.</div>'}
      </div>
    </section>`);
  const apply = () => {
    const needle = state.memory.toLowerCase();
    document.querySelectorAll(".topic-row").forEach((topic) => {
      topic.classList.toggle("hidden", Boolean(needle) && !topic.dataset.search.includes(needle));
    });
  };
  document.getElementById("memory-search")?.addEventListener("input", (event) => {
    state.memory = event.target.value;
    apply();
  });
  apply();
  document.querySelectorAll(".topic-row").forEach((topic) => {
    if (!state.expandedTopics.has(topic.dataset.topic)) return;
    topic.classList.add("expanded");
    topic.querySelector(".note-toggle").textContent = "show less";
  });
  document.querySelectorAll(".note-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const row = button.closest(".note");
      const topic = row.dataset.topic;
      row.classList.toggle("expanded");
      const expanded = row.classList.contains("expanded");
      if (expanded) state.expandedTopics.add(topic);
      else state.expandedTopics.delete(topic);
      button.textContent = expanded ? "show less" : "read all";
    });
  });
}

async function system() {
  const levels = state.logsLevel === "all" ? "" : `?levels=${state.logsLevel}`;
  const data = await get(`/api/system${levels}`);
  const health = data.health;
  const service = data.system;
  const memory = health.memory;
  const disk = health.disk;
  document.getElementById("system-health").innerHTML = `
    <div class="grid three">
      ${stat("CPU", percent(health.cpu_percent), health.load ? `load ${health.load.join(" / ")}` : "")}
      ${stat("Memory", bytes(memory.used), `${bytes(memory.total)} total`)}
      ${stat("Swap", bytes(memory.swap_used), `${bytes(memory.swap_total)} total`)}
      ${stat("Disk", bytes(disk.data.used), `${bytes(disk.data.total)} data root`)}
      ${stat("Temperature", health.temperature_c === null ? "n/a" : `${health.temperature_c} °C`, "CPU")}
      ${stat("Uptime", health.uptime_seconds ? `${Math.floor(health.uptime_seconds / 3600)} h` : "n/a", "since boot")}
    </div>
    <table><thead><tr><th>interface</th><th>address</th><th>mac</th></tr></thead><tbody>
      ${health.interfaces.map((item) => `<tr><td>${esc(item.name)}</td><td class="mono">${esc(item.address)}</td><td class="mono">${esc(item.mac || "n/a")}</td></tr>`).join("") || '<tr><td colspan="3" class="empty">No interfaces.</td></tr>'}
    </tbody></table>`;
  renderHistory(data.history || {});
  const reachy = health.reachy;
  const previousLogs = document.getElementById("logs");
  const previousScroll = previousLogs?.scrollTop || 0;
  document.getElementById("system-service").innerHTML = `
    <div class="grid two">
      ${stat("Assistant", esc(service.assistant_service?.state || "unavailable"), service.assistant_service?.substate || "")}
      ${stat("Privacy mode", esc(service.privacy), service.privacy === "on" ? "not listening, not seeing, not speaking" : "")}
      ${stat("Reachy daemon", esc(reachy?.state || "unavailable"), reachy?.substate || "")}
      ${stat("Assistant process", health.assistant_process ? `PID ${health.assistant_process.pid}` : "n/a", health.assistant_process?.rss ? `${bytes(health.assistant_process.rss)} RSS / ${percent(health.assistant_process.cpu_percent)} CPU` : "")}
      ${stat("Actions", `<div class="actions">
        <button class="action" id="wake"${service.privacy === "on" ? " disabled" : ""}>wake</button>
        <button class="action" id="sleep">sleep</button>
        <button class="action danger" id="restart">restart assistant</button>
      </div><div class="muted" id="action-error"></div>`)}
    </div>
    <div class="logs" id="logs">${data.logs.failure ? `<div class="log-line error">${esc(data.logs.failure)}</div>` : ""}${(data.logs.entries || [])
      .filter((entry) => !state.logs || `${entry.time} ${entry.level} ${entry.service} ${entry.message}`.toLowerCase().includes(state.logs.toLowerCase()))
      .map(renderLogEntry)
      .join("") || (data.logs.failure ? "" : '<div class="log-line">No log lines.</div>')}</div>`;
  const logs = document.getElementById("logs");
  if (logs) {
    logs.scrollTop = state.logsPinned ? logs.scrollHeight : previousScroll;
    logs.addEventListener("scroll", () => {
      state.logsPinned = logs.scrollHeight - logs.scrollTop - logs.clientHeight < 8;
    });
    if (!state.logsScrolled && location.hash === "#logs") {
      state.logsScrolled = true;
      logs.scrollIntoView();
    }
  }
  const command = async (action) => {
    const response = await fetch(`/api/system/${action}`, {
      method: "POST",
      headers: { "X-Dashboard": "1" },
    });
    if (!response.ok) throw new Error(await response.text());
    document.getElementById("action-error").textContent = "";
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await system();
  };
  ["wake", "sleep", "restart"].forEach((action) => {
    const button = document.getElementById(action);
    button?.addEventListener("click", () => {
      markBusy(button, () => command(action)).catch((error) => {
        document.getElementById("action-error").textContent = error.message;
      });
    });
  });
}

function temperatureRange(samples) {
  const readings = samples
    .map((sample) => sample.temperature_c)
    .filter((value) => value !== null && value !== undefined);
  if (!readings.length) return { format: (value) => `${Number(value).toFixed(1)} °C` };
  return {
    min: Math.floor(Math.min(...readings)) - 2,
    max: Math.ceil(Math.max(...readings)) + 2,
    format: (value) => `${Number(value).toFixed(1)} °C`,
  };
}

function downsample(series, limit = MAX_POINTS) {
  if (series.length <= limit) return series;
  const step = Math.ceil(series.length / limit);
  return series.filter((_, index) => (series.length - 1 - index) % step === 0);
}

function bucketMillis(series) {
  if (series.length < 2) return null;
  return (series[series.length - 1].at - series[0].at) / (series.length - 1);
}

function renderHistory(history) {
  const interval = history.interval || 30;
  const raw = (history.samples || []).map((sample) => ({ ...sample, at: sample.at * 1000 }));
  const samples = downsample(raw);
  const bucket = bucketMillis(samples) ?? interval * 1000;
  const memory = samples.map((sample) => ({
    at: sample.at,
    used_percent: sample.memory_total ? (sample.memory_used / sample.memory_total) * 100 : null,
  }));
  const end = (history.until ?? Date.now() / 1000) * 1000;
  const span = Math.max((MAX_POINTS - 1) * bucket, end - (samples[0]?.at ?? end));
  const axis = { start: end - span, end };
  const xLabels = [`${duration(span / 1000)} ago`, `${duration(span / 2000)} ago`, "now"];
  const card = (label, color, series, key, options) => {
    const latest = series.length ? series[series.length - 1][key] : null;
    const shown = latest === null || latest === undefined ? null : latest;
    const format = options.format || ms;
    return `<article class="stage-chart">
      <div class="stage-chart-head"><i style="background:${color}"></i><h3>${esc(label)}</h3><span>now ${shown === null ? "n/a" : format(shown)}</span></div>
      ${chart(series, key, color, {
        height: 110,
        time: axis,
        maxGap: bucket * 2,
        xLabels,
        format,
        min: options.min,
        max: options.max,
        yLabels: options.yLabels,
        empty: "No samples yet.",
        tip: (point, value) => `${time(point.at)} / ${format(value)}`,
      })}
    </article>`;
  };
  document.getElementById("system-history").innerHTML = `
    <div class="stage-grid">
      ${card("CPU", "#fabd2f", samples, "cpu_percent", { max: 100, format: percent, yLabels: ["100%", "50%", "0%"] })}
      ${card("Memory", "#83a598", memory, "used_percent", { max: 100, format: percent, yLabels: ["100%", "50%", "0%"] })}
      ${card("Temperature", "#d3869b", samples, "temperature_c", temperatureRange(samples))}
    </div>`;
  bindPlotTips();
}

function renderLogEntry(entry) {
  const source = entry.source ? entry.source.split(".").pop().replace(/^_/, "") : "";
  return `<div class="log-line ${esc(entry.level)}">
    <span class="log-time">${esc(entry.time)}</span>
    <span class="log-level">${esc(entry.level || "info")}</span>
    <span class="log-message">${esc(entry.message)}</span>
    <span class="log-service">${esc(entry.service)}</span>
    ${source ? `<span class="log-source" title="${esc(entry.source)}">${esc(source)}</span>` : ""}
  </div>`;
}

async function config() {
  const data = await get("/api/config");
  const sections = new Map();
  data.options.forEach((option) => {
    const name = option.section || "general";
    if (!sections.has(name)) sections.set(name, []);
    sections.get(name).push(option);
  });
  configSections = sections;
  const root = document.getElementById("config-body");
  if (state.configView === "json" || state.configView === "yaml") {
    updateView(root, renderRawConfig(sections));
    return;
  }
  if (!sections.has(state.configSection)) {
    state.configSection = sections.keys().next().value || "general";
  }
  updateView(
    root,
    `<div class="two-col config-layout">
      <div class="list-pane">
        <div class="list-head"><span>sections</span><span>${sections.size}</span></div>
        <div class="session-list" id="config-sections" data-scroll="config-sections">
          ${[...sections]
            .map(
              ([name, options]) => `<button class="session-item" data-section="${esc(name)}" aria-selected="${name === state.configSection}">
                <strong>${esc(name)}</strong>
                <small>${options.length} settings</small>
              </button>`,
            )
            .join("")}
        </div>
      </div>
      <div class="detail" id="config-detail">${configSection(sections.get(state.configSection) || [])}</div>
    </div>`,
  );
  document.querySelectorAll("#config-sections .session-item").forEach((button) => {
    button.addEventListener("click", () => {
      state.configSection = button.dataset.section;
      state.configQuery = "";
      document.querySelectorAll("#config-sections .session-item").forEach((item) => {
        item.setAttribute("aria-selected", String(item === button));
      });
      const scrollY = window.scrollY;
      updateView(
        document.getElementById("config-detail"),
        configSection(configSections.get(state.configSection) || []),
      );
      bindConfigSearch();
      requestAnimationFrame(() => window.scrollTo(0, scrollY));
    });
  });
  bindConfigSearch();
}

function configSection(options) {
  return `
    <div class="config-head">
      <div><h2>${esc(state.configSection)}</h2><span class="muted">${options.length} settings</span></div>
      <label class="search"><input id="config-search" type="search" value="${esc(state.configQuery)}" placeholder="Filter keys"></label>
    </div>
    <div class="config-table">
      <table><thead><tr><th>key</th><th>value</th><th>type</th></tr></thead><tbody>
        ${options
          .map(
            (option) => `<tr data-key="${esc(option.name.toLowerCase())}"><td class="mono">${esc(option.name)}</td><td class="mono config-value ${esc(option.type)}">${esc(typeof option.value === "string" ? option.value : JSON.stringify(option.value))}</td><td class="mono muted">${esc(option.type)}</td></tr>`,
          )
          .join("")}
      </tbody></table>
    </div>`;
}

function bindConfigSearch() {
  const search = document.getElementById("config-search");
  const apply = (needle) => {
    document.querySelectorAll("#config-detail tbody tr").forEach((row) => {
      row.classList.toggle("hidden", Boolean(needle) && !row.dataset.key.includes(needle));
    });
  };
  search?.addEventListener("input", (event) => {
    state.configQuery = event.target.value;
    apply(state.configQuery.toLowerCase());
  });
  apply(state.configQuery.toLowerCase());
}

function yamlScalar(value) {
  if (value === null) return "null";
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

function renderRawConfig(sections) {
  const tree = {};
  sections.forEach((options, name) => {
    tree[name] = {};
    options.forEach((option) => {
      tree[name][option.name] = option.value;
    });
  });
  const text =
    state.configView === "json"
      ? JSON.stringify(tree, null, 2)
      : Object.entries(tree)
          .map(([name, options]) => {
            const rows = Object.entries(options).map(
              ([key, value]) => `  ${key}: ${yamlScalar(value)}`,
            );
            return [name + ":", ...rows].join("\n");
          })
          .join("\n");
  return `<section class="panel">
    <div class="panel-title"><h2>config.${esc(state.configView)}</h2><span>read only / secrets masked</span></div>
    <pre>${esc(text)}</pre>
  </section>`;
}


async function status() {
  try {
    const data = await get("/api/status");
    document.querySelectorAll(".status-card .dot").forEach((dot) => dot.classList.toggle("off", !data.online));
    const text = document.querySelector(".status-card .row > span:not(.dot):not(.host)");
    if (text) text.textContent = data.online ? "Online" : "Offline";
    renderPrivacy(data.privacy);
    renderErrorChip(data.logs || {});
  } catch {
    /* the page already reports its own errors */
  }
}

function renderPrivacy(privacy) {
  const chip = document.getElementById("privacy-chip");
  const button = document.getElementById("privacy-toggle");
  if (!chip || !button) return;
  const isPrivate = privacy === "on";
  chip.hidden = !isPrivate;
  chip.classList.remove("failed");
  chip.textContent = "privacy mode";
  button.hidden = false;
  button.textContent = isPrivate ? "privacy off" : "privacy on";
  button.dataset.privacy = isPrivate ? "off" : "on";
}

document.getElementById("privacy-toggle")?.addEventListener("click", (event) => {
  const button = event.currentTarget;
  markBusy(button, async () => {
    const response = await fetch(`/api/privacy/${button.dataset.privacy}`, {
      method: "POST",
      headers: { "X-Dashboard": "1" },
    });
    if (!response.ok) throw new Error((await response.json()).error || response.statusText);
    await status();
    if (page === "system") await system();
  }).catch((error) => {
    const chip = document.getElementById("privacy-chip");
    chip.hidden = false;
    chip.classList.add("failed");
    chip.textContent = error.message;
  });
});

function renderErrorChip(logs) {
  const chip = document.getElementById("error-chip");
  if (!chip) return;
  const errors = Number(logs.errors || 0);
  const warnings = Number(logs.warnings || 0);
  chip.hidden = errors === 0 && warnings === 0;
  chip.classList.toggle("has-errors", errors > 0);
  chip.classList.toggle("has-warnings", errors === 0 && warnings > 0);
  chip.textContent = [
    errors ? `${errors} ${errors === 1 ? "error" : "errors"}` : "",
    warnings ? `${warnings} ${warnings === 1 ? "warning" : "warnings"}` : "",
  ].filter(Boolean).join(" / ");
}

const renderers = { vitals, listening, conversations, recordings, voices, memory, schedule, system, config };
const refreshEvery = Number(document.body.dataset.refreshMs);
const render = renderers[page];

if (render) {
  if (page === "conversations") startConversationLive();
  render().catch((error) => {
    const target = document.querySelector(".content");
    document.querySelectorAll(".loading").forEach((node) => node.remove());
    if (target) target.insertAdjacentHTML("beforeend", `<div class="panel"><div class="empty error">${esc(error.message)}</div></div>`);
  });
  if (page !== "conversations" && refreshEvery) setInterval(() => render().catch(() => {}), refreshEvery);
  setInterval(status, 10000);
  status();
}

const search = document.getElementById("session-search");
search?.addEventListener("input", (event) => {
  state.search = event.target.value;
  clearTimeout(search._timer);
  search._timer = setTimeout(() => markBusy(document.getElementById("session-list"), refreshList).catch(() => {}), 200);
});

document.getElementById("session-list")?.addEventListener("click", (event) => {
  const button = event.target instanceof Element ? event.target.closest("button[data-id]") : null;
  if (button) selectSession(button.dataset.id);
});

document.getElementById("new-messages")?.addEventListener("click", () => {
  window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
  hideNewMessages();
});


document.getElementById("log-search")?.addEventListener("input", (event) => {
  state.logs = event.target.value;
  markBusy(document.getElementById("system-service"), system).catch(() => {});
});

levelButtons.forEach((button) => {
  button.setAttribute("aria-pressed", String(button.dataset.levels === state.logsLevel));
  button.addEventListener("click", () => {
    state.logsLevel = button.dataset.levels;
    levelButtons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    const url = new URL(location.href);
    if (state.logsLevel === "all") url.searchParams.delete("levels");
    else url.searchParams.set("levels", state.logsLevel);
    url.hash = "logs";
    history.replaceState(null, "", url);
    state.logsScrolled = false;
    markBusy(document.getElementById("system-service"), system).catch(() => {});
  });
});

document.getElementById("refresh-logs")?.addEventListener("click", (event) => {
  markBusy(event.currentTarget, system).catch(() => {});
});


document.querySelectorAll(".range button[data-view]").forEach((button) => {
  button.addEventListener("click", () => {
    state.configView = button.dataset.view;
    document.querySelectorAll(".range button[data-view]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    markBusy(document.getElementById("config-body"), config).catch(() => {});
  });
});


window.addEventListener(
  "scroll",
  () => {
    if (document.body.dataset.page !== "conversations") return;
    state.conversationPinned = pinnedToBottom();
    if (state.conversationPinned) hideNewMessages();
  },
  { passive: true },
);
