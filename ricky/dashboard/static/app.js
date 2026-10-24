const page = document.body.dataset.page;
const state = { period: "1h", session: null, search: "", memory: "", configSection: "general", configQuery: "", configView: "table", showTimings: true, showTools: true, showSystem: false, logs: "", logsPinned: true, conversationPinned: true, lastMessageKey: null, expandedNotes: new Set() };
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

const rangeLabels = {
  "15m": ["−15m", "−7m", "now"],
  "1h": ["−60m", "−30m", "now"],
  "24h": ["−24h", "−12h", "now"],
  "7d": ["−7d", "−3d", "now"],
};

function rangeStart(period) {
  return (rangeLabels[period] || rangeLabels["1h"])[0];
}

let gradientId = 0;

function plotFrame(content, max, series, options = {}) {
  const tips = options.tips || [];
  const ys = options.ys || [];
  const labels = options.yLabels || [num(max), num(max / 2), "0"];
  const xs = options.xLabels || rangeLabels[state.period] || rangeLabels["1h"];
  const height = options.height || 120;
  return `<div class="plot" data-tips="${esc(encodeURIComponent(JSON.stringify(tips)))}" data-ys="${esc(encodeURIComponent(JSON.stringify(ys)))}">
    <div class="plot-body">
      <div class="plot-yaxis" aria-hidden="true">${labels.map((label) => `<span>${esc(label)}</span>`).join("")}</div>
      <div class="plot-main">
        <svg class="plot-svg" viewBox="0 0 300 100" preserveAspectRatio="none" style="height:${height}px">
          <line x1="0" y1="0" x2="300" y2="0" stroke="rgba(235,219,178,0.07)" stroke-dasharray="2 4" vector-effect="non-scaling-stroke"/>
          <line x1="0" y1="50" x2="300" y2="50" stroke="rgba(235,219,178,0.07)" stroke-dasharray="2 4" vector-effect="non-scaling-stroke"/>
          <line x1="0" y1="100" x2="300" y2="100" stroke="rgba(235,219,178,0.16)" vector-effect="non-scaling-stroke"/>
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
  if (!series || series.length < 2) {
    return `<div class="empty">Not enough data in this range.</div>`;
  }
  const p50 = series.map((point) => Number(point[valueKey] || 0));
  const p95 = series.map((point) => Number(point.p95 ?? point[valueKey] ?? 0));
  const hasP95 = series.some((point) => point.p95 !== undefined);
  const max = options.max || niceMax([...p50, ...p95]);
  const min = options.min ?? 0;
  const span = max - min || 1;
  const last = series.length - 1;
  const points = (values) =>
    values.map((value, index) => [
      index / last * 300,
      100 - ((Math.min(Math.max(value, min), max) - min) / span) * 100,
    ]);
  const line = (values) =>
    points(values)
      .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`)
      .join(" ");
  const area = `0,100 ${line(p50)} 300,100`;
  const id = `grad-${(gradientId += 1)}`;
  const format = (value) => (valueKey === "hit" ? percent(value) : ms(value));
  const tips = series.map((point, index) =>
    `${time(point.start / 1e6)} / p50 ${format(p50[index])}${hasP95 ? ` / p95 ${format(p95[index])}` : ""}`,
  );
  const p95line = hasP95
    ? `<polyline points="${line(p95)}" fill="none" stroke="#fb4934" stroke-width="1.2" stroke-dasharray="3 3" vector-effect="non-scaling-stroke" opacity="0.85"/>`
    : "";
  const content = `<defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity="0.3"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>
    <polygon points="${area}" fill="url(#${id})" stroke="none"/>
    ${p95line}
    <polyline points="${line(p50)}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>`;
  return plotFrame(content, max, series, {
    ...options,
    tips,
    ys: points(p50).map(([, y]) => y),
  });
}

function stat(label, value, note = "") {
  return `<div class="cell"><div class="label">${esc(label)}</div><div class="value">${value}</div>${note ? `<div class="muted">${esc(note)}</div>` : ""}</div>`;
}

async function vitals() {
  const data = await get(`/api/vitals?period=${state.period}`);
  const root = document.getElementById("vitals");
  if (!data.telemetry_available) {
    root.innerHTML = `<div class="panel"><div class="empty">Local telemetry is off. Set <span class="mono">telemetry.local_storage</span> to true.</div></div>`;
    return;
  }
  const last = data.last;
  const latency = data.latency || [];
  const tokens = data.tokens || {};
  const series = data.stage_series || {};
  const responseP50 = data.response?.p50;
  const value = (stage) => (last?.stages || []).find((item) => item.stage === stage)?.ms || 0;
  const stt = value("speech_to_text");
  const chat = value("chat");
  const tools = value("execute_tool");
  const tts = value("text_to_speech");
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
    other: "rgba(235,219,178,0.12)",
    input: "#fabd2f",
    cacheRead: "#83a598",
    cacheWrite: "#d3869b",
    output: "#fb4934",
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
  const basis = "last turn";
  const audioP50 = data.audio?.p50;
  const total = (tokens.input || 0) + (tokens.output || 0);
  const cacheSeries = (data.token_series || [])
    .filter((point) => point.input > 0)
    .map((point) => ({
      ...point,
      hit: Math.min(Math.max((point.cache_read / point.input) * 100, 0), 100),
    }));
  const tokenSeries = (data.token_series || []).map((point) => ({
    ...point,
    total: (point.input || 0) + (point.output || 0),
  }));
  const stageMeta = {
    speech_to_text: { label: "Speech-to-text", color: colors.stt, p50: "Transcription", speed: "Real-time factor" },
    chat: { label: "LLM", color: colors.llm, p50: "Completion", speed: "Output speed" },
    text_to_speech: { label: "Text-to-speech", color: colors.tts, p50: "Synthesis", speed: "Real-time factor" },
    execute_tool: { label: "Tools", color: colors.tools, p50: "Duration", speed: "Calls" },
  };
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
      <div class="vitals-stats">
        <div class="vital-stat">
          <span class="vital-label">Response time, p50</span>
          ${figure(ms(responseP50))}
          ${sparkline(series.turn, "ms", colors.llm)}
          <span class="vital-note">end of speech → audio ready</span>
        </div>
        <div class="vital-stat">
          <span class="vital-label">Turns</span>
          ${figure(num(data.turns))}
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
          ${sparkline(tokenSeries, "total", colors.llm)}
          <span class="vital-note">input + output</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>where a turn's time goes</h2><span>${basis} / end of speech → audio ready</span></div>
      <div class="breakdown">
        <div class="breakdown-total">${figure(`${num(totalMs)} ms`)}</div>
        ${timelineMarkup(timeline)}
      </div>
      <div class="breakdown-legend">
        ${breakdown.map((part) => `<div class="breakdown-item" data-part="${part.key}"><span class="legend-label"><i style="background:${part.color}"></i>${esc(part.label)}</span><span class="legend-value">${num(part.amount)} ms <span class="pct">${part.percent}%</span></span></div>`).join("")}
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>each stage over time</h2>
        <span class="panel-legend"><span><i></i>p50</span><span><i class="dashed"></i>p95</span></span>
      </div>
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
            return `<article class="stage-chart">
              <div class="stage-chart-head"><i style="background:${meta.color}"></i><h3>${esc(meta.label)}</h3><span>${summary?.model ? `[${esc(summary.model)}]` : ""}</span></div>
              <div class="stage-stats">
                <div><span>${esc(meta.p50)} / p50</span><span class="stage-value">${figure(ms(summary?.p50))}</span></div>
                <div><span>p95</span><span class="stage-value red">${figure(ms(summary?.p95))}</span></div>
                <div><span>${esc(meta.speed)}</span><span class="stage-value">${figure(speedValue)}</span>${sub ? `<small>${esc(sub)}</small>` : ""}</div>
              </div>
              ${chart(series[stage] || [], "p50", meta.color, { height: 120 })}
            </article>`;
          })
          .join("")}
      </div>
    </section>

    <section class="panel">
      <div class="panel-title"><h2>tokens &amp; prompt cache</h2><span>${esc(rangeStart(state.period))} → now</span></div>
      <div class="token-grid">
        <article class="token-chart">
          <div class="chart-head">
            <div><h3>Token usage</h3><span>per interval, stacked</span></div>
            <span class="chart-figure">${compact(total)}</span>
          </div>
          ${stackedTokens(data.token_series || [])}
          <div class="token-legend">
            ${tokenLegendItem("Input, uncached", colors.input, tokens.input - tokens.cache_read - tokens.cache_write)}
            ${tokenLegendItem("Cache read", colors.cacheRead, tokens.cache_read)}
            ${tokenLegendItem("Cache write", colors.cacheWrite, tokens.cache_write)}
            ${tokenLegendItem("Output", colors.output, tokens.output)}
          </div>
        </article>
        <article class="token-chart">
          <div class="chart-head">
            <div><h3>Prompt cache hit rate</h3><span>cache read / all input tokens</span></div>
            <span class="chart-figure">${figure(`${Math.round(tokens.cache_hit_percent || 0)}%`)}</span>
          </div>
          ${chart(cacheSeries, "hit", colors.stt, { max: 100, yLabels: ["100%", "50%", "0%"], height: 150 })}
        </article>
      </div>
    </section>
  `;
  bindPlotTips();
  bindTokenTips();
  bindTimeline();
}

const timelineLabels = {
  speech_to_text: "Speech-to-text",
  chat: "LLM",
  execute_tool: "Tools",
  text_to_speech: "Text-to-speech",
};

const timelineColors = {
  speech_to_text: "#83a598",
  chat: "#fabd2f",
  execute_tool: "#a89984",
  text_to_speech: "#d3869b",
};

function timelineMarkup(timeline) {
  const total = timeline?.total || 0;
  const spans = timeline?.spans || [];
  const rows = ["speech_to_text", "chat", "execute_tool", "text_to_speech"]
    .map((stage) => {
      const lane = {
        key: stage,
        label: timelineLabels[stage],
        color: timelineColors[stage],
        spans: spans.filter((span) => span.stage === stage),
      };
      return `<div class="timeline-row">
        <span class="timeline-name">${esc(lane.label)}</span>
        <div class="timeline-track">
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

function timelineBar(span, lane, total) {
  const width = (span.ms / (total || 1)) * 100;
  const left = (span.start / (total || 1)) * 100;
  const common = `data-stage="${lane.key}" data-label="${esc(lane.label)}" data-start="${num(span.start)}" data-ms="${num(span.ms)}"`;
  if (width < 0.5 && lane.key !== "execute_tool") {
    return `<span class="timeline-mark" ${common} style="left:${left.toFixed(2)}%;background:${lane.color}"></span>`;
  }
  const display = Math.max(width, 0.5);
  const start = Math.min(left, 100 - display);
  return `<span class="timeline-bar" ${common} style="left:${start.toFixed(2)}%;width:${display.toFixed(2)}%;background:${lane.color}"></span>`;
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

function tokenLegendItem(label, color, value) {
  return `<div class="token-legend-item"><span class="legend-label"><i style="background:${color}"></i>${esc(label)}</span><span class="legend-value">${compact(Math.max(value || 0, 0))}</span></div>`;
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
      tip.textContent = `${bar.dataset.label} / ${bar.dataset.ms} ms / starts ${bar.dataset.start} ms`;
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
    const tips = JSON.parse(decodeURIComponent(plot.dataset.tips || "%5B%5D"));
    const ys = JSON.parse(decodeURIComponent(plot.dataset.ys || "%5B%5D"));
    if (!tips.length) return;
    svg.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const ratio = Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1);
      const index = Math.round(ratio * (tips.length - 1));
      const x = (index / Math.max(tips.length - 1, 1)) * 300;
      const y = Number(ys[index] ?? 0);
      cross.setAttribute("x1", x);
      cross.setAttribute("x2", x);
      cross.style.display = "";
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", y);
      dot.style.display = "";
      tip.textContent = tips[index];
      tip.hidden = false;
      const scale = box.width / 300;
      tip.style.left = `${x * scale}px`;
      tip.style.top = `${(y / 100) * box.height}px`;
    });
    svg.addEventListener("mouseleave", () => {
      tip.hidden = true;
      cross.style.display = "none";
      dot.style.display = "none";
    });
  });
}

function bindTokenTips() {
  document.querySelectorAll(".token-bars").forEach((bars) => {
    if (bars.dataset.bound) return;
    bars.dataset.bound = "1";
    const tip = bars.querySelector(".plot-tip");
    bars.querySelectorAll(".token-segment").forEach((segment) => {
      segment.addEventListener("mouseenter", () => {
        const bar = segment.closest(".token-bar");
        if (!bar) return;
        bars.classList.add("has-hover");
        segment.classList.add("is-hot");
        if (!tip) return;
        tip.textContent = bar.dataset.tip || "";
        tip.hidden = false;
        const box = bars.getBoundingClientRect();
        const barBox = bar.getBoundingClientRect();
        const half = tip.offsetWidth / 2;
        const center = barBox.left - box.left + barBox.width / 2;
        tip.style.left = `${Math.min(Math.max(center, half + 4), box.width - half - 4)}px`;
        tip.style.top = "50%";
      });
      segment.addEventListener("mouseleave", () => {
        bars.classList.remove("has-hover");
        segment.classList.remove("is-hot");
        if (tip) tip.hidden = true;
      });
    });
  });
}

function sparkline(series, key, color) {
  if (!series || series.length < 2) return "";
  const width = 100;
  const height = 30;
  const values = series.map((point) => Number(point[key] || 0));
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

function stackedTokens(series) {
  if (!series || series.length < 2) return '<div class="empty">Not enough token data in this range.</div>';
  const rows = series.map((point) => {
    const cacheRead = Math.max(point.cache_read || 0, 0);
    const cacheWrite = Math.max(point.cache_write || 0, 0);
    const uncached = Math.max((point.input || 0) - cacheRead - cacheWrite, 0);
    const output = Math.max(point.output || 0, 0);
    return { point, cacheRead, cacheWrite, uncached, output, total: cacheRead + cacheWrite + uncached + output };
  });
  const max = Math.max(...rows.map((row) => row.total), 1);
  const bars = rows
    .map((row) => {
      const line = (label, value) => `${label.padEnd(11)}${compact(value).padStart(6)}`;
      const tip = [
        time(row.point.start / 1e6),
        line("input", row.uncached),
        line("cache read", row.cacheRead),
        line("cache write", row.cacheWrite),
        line("output", row.output),
      ].join("\n");
      return `<div class="token-bar" data-tip="${esc(tip)}"><div class="token-stack" style="height:${(row.total / max) * 100}%">
        <span class="token-segment" data-part="input" style="flex:${row.uncached};background:${colorsForTokens.input}"></span>
        <span class="token-segment" data-part="cache-read" style="flex:${row.cacheRead};background:${colorsForTokens.cacheRead}"></span>
        <span class="token-segment" data-part="cache-write" style="flex:${row.cacheWrite};background:${colorsForTokens.cacheWrite}"></span>
        <span class="token-segment" data-part="output" style="flex:${row.output};background:${colorsForTokens.output}"></span>
      </div></div>`;
    })
    .join("");
  return `<div class="token-bars-wrap">
    <div class="token-bars" role="img" aria-label="Stacked token usage per interval">${bars}<div class="plot-tip token-tip" hidden></div></div>
    <div class="plot-xaxis" aria-hidden="true">${(rangeLabels[state.period] || rangeLabels["1h"]).map((label) => `<span>${label}</span>`).join("")}</div>
  </div>`;
}

const colorsForTokens = {
  input: "#fabd2f",
  cacheRead: "#83a598",
  cacheWrite: "#d3869b",
  output: "#fb4934",
};

async function conversations() {
  const data = await get(`/api/conversations?q=${encodeURIComponent(state.search)}`);
  const list = document.getElementById("session-list");
  const count = document.getElementById("session-count");
  if (count) count.textContent = data.sessions.length;
  const sessions = data.sessions.length
    ? data.sessions
        .map(
          (session) => `<button class="session-item" data-id="${esc(session.id)}" aria-selected="${state.session === session.id}">
            <span class="session-title"><span class="session-mark"></span><strong>${esc(session.name)}</strong>${session.live ? '<span class="live">live</span>' : ""}</span>
            <small>${esc(date(session.timestamp))} / ${num(session.turns)} turns / ${Math.round(session.duration || 0)}s / ${num(session.tokens)} tok</small>
          </button>`,
        )
        .join("")
    : `<div class="empty">No sessions found.</div>`;
  updateView(list, sessions);
  list.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      state.session = button.dataset.id;
      state.lastMessageKey = null;
      state.conversationPinned = true;
      conversations();
    });
  });
  if (!state.session && data.sessions.length) state.session = data.sessions[0].id;
  if (state.session) {
    const detail = await get(`/api/conversations/${encodeURIComponent(state.session)}`);
    const entries = detail.entries || [];
    const key = `${entries.length}:${entries[entries.length - 1]?.timestamp || ""}`;
    const changed = state.lastMessageKey !== null && state.lastMessageKey !== key;
    state.lastMessageKey = key;
    updateView(document.getElementById("session-detail"), renderSession(detail));
    bindTimeline();
    document.querySelectorAll("[data-filter]").forEach((button) => {
      button.addEventListener("click", () => {
        state[button.dataset.filter] = !state[button.dataset.filter];
        conversations();
      });
    });
    if (changed && state.conversationPinned) {
      requestAnimationFrame(() => {
        window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
      });
    }
  } else {
    document.getElementById("session-detail").innerHTML = `<div class="empty">Select a session.</div>`;
  }
}

function renderSession(session) {
  if (!session) return `<div class="empty">Session not found.</div>`;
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
  const results = new Map(
    session.entries
      .filter((entry) => entry.role === "tool" && entry.tool_call_id)
      .map((entry) => [entry.tool_call_id, entry]),
  );
  const used = new Set();
  const turns = new Map((session.turns || []).map((item) => [item.trace_id, item]));
  const measured = new Set();
  const messages = session.entries.map((entry) => {
    const turn = turns.get(entry.trace_id) || null;
    if (entry.role === "user") {
      const first = turn && !measured.has(entry.trace_id);
      if (first) measured.add(entry.trace_id);
      return renderUserMessage(entry, first ? turn : null);
    }
    if (entry.role === "assistant") {
      const calls = entry.blocks.filter((block) => block.type === "tool_call");
      const rows = state.showTools
        ? calls
            .map((block) => {
              const result = results.get(block.id);
              if (result) used.add(block.id);
              return renderToolCallMessage(entry, block, result);
            })
            .join("")
        : "";
      const answer = entry.text ? renderAssistantMessage(entry, turn) : "";
      return answer + rows;
    }
    if (entry.role === "tool") {
      if (!state.showTools || used.has(entry.tool_call_id)) return "";
      return renderToolResult(entry);
    }
    return "";
  });
  return `<div class="detail-head">
      <div class="detail-title"><h2>${esc(session.name)}</h2><span class="mono muted">${esc(session.id)}</span></div>
      <a class="action" href="/api/conversations/${encodeURIComponent(session.id)}/export">export .jsonl</a>
    </div>
    <div class="stats-grid">${stats.map(([key, value]) => `<div class="stat-cell"><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`).join("")}</div>
    <div class="filters"><span class="muted">show</span>
      <button type="button" data-filter="showTimings" aria-pressed="${state.showTimings}">timings</button>
      <button type="button" data-filter="showTools" aria-pressed="${state.showTools}">tool calls</button>
      <button type="button" data-filter="showSystem" aria-pressed="${state.showSystem}">system prompt</button>
    </div>
    <div class="transcript">
      ${state.showSystem && session.system_prompt ? `<details class="system-prompt" data-key="system-prompt"><summary>system prompt</summary><pre data-scroll="system-prompt">${esc(session.system_prompt)}</pre></details>` : ""}
      ${messages.join("")}
    </div>`;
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

function renderUserMessage(entry, turn) {
  const meta = turn ? userMeta(turn) : "";
  return messageShell(entry, `<p>${esc(entry.text)}</p>${meta}`, "user", "U", "You");
}

function userMeta(turn) {
  const stt = turn.stages.find((stage) => stage.stage === "speech_to_text");
  const parts = [
    stt ? ["stt", ms(stt.ms)] : null,
    stt && turn.speech_seconds ? ["rtf", (stt.ms / 1000 / turn.speech_seconds).toFixed(2)] : null,
    turn.response_ms !== null ? ["response", ms(turn.response_ms)] : null,
    turn.speech_seconds ? ["audio", `${turn.speech_seconds.toFixed(1)} s`] : null,
  ].filter(Boolean);
  return `<div class="chips">${parts.map(([key, value]) => `<span class="chip">${esc(key)} <b>${esc(value)}</b></span>`).join("")}</div>`;
}

function renderAssistantMessage(entry, turn) {
  const text = entry.blocks
    .filter((block) => block.type === "text")
    .map((block) => block.content)
    .join("");
  const timing = text && turn && state.showTimings ? latencyBar(turn) : "";
  const body = `${text ? `<p>${esc(text)}</p>` : ""}${timing}`;
  const model = entry.model || turn?.model;
  const meta = model ? `<span class="model">${esc(model)}</span>` : "";
  return body.trim() ? messageShell(entry, body, "assistant", "R", "Me", meta) : "";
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

function renderToolCallMessage(entry, block, result) {
  const body = `<div class="tool-card">
    <div class="tool-row"><span class="label">input</span><pre data-scroll="tool-input-${esc(block.id)}">${esc(pretty(block.arguments || "{}"))}</pre></div>
    ${result ? `<div class="tool-row"><span class="label">result</span><pre data-scroll="tool-result-${esc(block.id)}">${esc(pretty(result.text || "(empty)"))}</pre></div>` : '<div class="tool-row"><span class="label">result</span><pre>(no result)</pre></div>'}
  </div>`;
  return `<article class="message tool">
    <div class="avatar-col"><span class="role">T</span><span class="thread"></span></div>
    <div class="message-body">
      <div class="message-head"><strong>Tool call</strong><span class="tool-name">${esc(block.name)}()</span><span>${esc(time(entry.timestamp))}</span></div>
      ${body}
    </div>
  </article>`;
}

function renderToolResult(entry) {
  const body = `<div class="tool-card">
    <div class="tool-row"><span class="label">result</span><pre data-scroll="tool-result-${esc(entry.id)}">${esc(pretty(entry.text || "(empty)"))}</pre></div>
  </div>`;
  return `<article class="message tool">
    <div class="avatar-col"><span class="role">T</span><span class="thread"></span></div>
    <div class="message-body">
      <div class="message-head"><strong>Tool result</strong><span>${esc(time(entry.timestamp))}</span></div>
      ${body}
    </div>
  </article>`;
}
async function memory() {
  const data = await get("/api/memory");
  const root = document.getElementById("memory");
  updateView(root, `
    <section class="panel">
      <div class="panel-title"><h2>Pinned</h2><span>pinned.md to system prompt</span></div>
      <pre class="memory-pinned" data-scroll="pinned">${esc(data.pinned || "Pinned memory is empty.")}</pre>
      <div class="memory-foot"><span>≈${Math.ceil((data.pinned || "").length / 4)} tokens</span><span>${data.pinned_modified ? `saved ${date(data.pinned_modified * 1000)}` : "not saved"}</span></div>
    </section>
    <section class="panel">
      <div class="panel-title"><h2>Notes</h2><span>${esc(data.notes_path)} / ${data.notes.length} entries</span></div>
      <div class="memory-search"><label class="search"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg><input id="memory-search" type="search" value="${esc(state.memory)}" placeholder="Search what I remember"></label></div>
      <div class="note-list">
        ${data.notes
          .map(
            (note) => `<article class="note note-row" data-topic="${esc(note.topic)}" data-search="${esc(`${note.topic} ${note.content}`.toLowerCase())}"><div class="note-head"><span class="note-topic">${esc(note.topic)}</span><span>${note.content.trim().split(/\s+/).length} words</span></div><p>${esc(note.content)}</p><div class="note-foot"><button type="button" class="note-toggle">read all</button><span>${esc(date(note.modified * 1000))}</span></div></article>`,
          )
          .join("") || '<div class="empty">No notes yet.</div>'}
      </div>
    </section>`);
  const apply = () => {
    const needle = state.memory.toLowerCase();
    document.querySelectorAll(".note-row").forEach((note) => {
      note.classList.toggle("hidden", Boolean(needle) && !note.dataset.search.includes(needle));
    });
  };
  document.getElementById("memory-search")?.addEventListener("input", (event) => {
    state.memory = event.target.value;
    apply();
  });
  apply();
  document.querySelectorAll(".note-row").forEach((note) => {
    if (!state.expandedNotes.has(note.dataset.topic)) return;
    note.classList.add("expanded");
    note.querySelector(".note-toggle").textContent = "show less";
  });
  document.querySelectorAll(".note-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const note = button.closest(".note");
      const topic = note.dataset.topic;
      note.classList.toggle("expanded");
      const expanded = note.classList.contains("expanded");
      if (expanded) state.expandedNotes.add(topic);
      else state.expandedNotes.delete(topic);
      button.textContent = expanded ? "show less" : "read all";
    });
  });
}

async function system() {
  const data = await get("/api/system");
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
  const reachy = health.reachy;
  const previousLogs = document.getElementById("logs");
  const previousScroll = previousLogs?.scrollTop || 0;
  document.getElementById("system-service").innerHTML = `
    <div class="grid two">
      ${stat("Assistant", esc(service.assistant_service?.state || "unavailable"), service.assistant_service?.substate || "")}
      ${stat("Reachy daemon", esc(reachy?.state || "unavailable"), reachy?.substate || "")}
      ${stat("Assistant process", health.assistant_process ? `PID ${health.assistant_process.pid}` : "n/a", health.assistant_process?.rss ? `${bytes(health.assistant_process.rss)} RSS / ${percent(health.assistant_process.cpu_percent)} CPU` : "")}
      ${stat("Restart", `<button class="action danger" id="restart">restart assistant</button>`, "interrupts speech")}
    </div>
    <div class="logs" id="logs">${(data.logs.lines || [])
      .filter((line) => !state.logs || line.toLowerCase().includes(state.logs.toLowerCase()))
      .map(renderLogLine)
      .join("") || '<div class="log-line">No log lines.</div>'}</div>`;
  const logs = document.getElementById("logs");
  if (logs) {
    logs.scrollTop = state.logsPinned ? logs.scrollHeight : previousScroll;
    logs.addEventListener("scroll", () => {
      state.logsPinned = logs.scrollHeight - logs.scrollTop - logs.clientHeight < 8;
    });
  }
  document.getElementById("restart")?.addEventListener("click", async () => {
    if (!confirm("Restart ricky.service? The current session will end.")) return;
    const response = await fetch("/api/system/restart", {
      method: "POST",
      headers: { "X-Dashboard": "1" },
    });
    if (!response.ok) alert(await response.text());
    setTimeout(system, 1500);
  });
}

function parseLogLine(line) {
  const journal = line.match(/^(\S+)\s+\S+\s+([^:]+):\s?(.*)$/);
  let time = "";
  let message = line;
  if (journal) {
    time = journal[1].slice(11, 19);
    message = journal[3];
  }
  const inner = message.match(/^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})\s+\[([^\]]+)\]\s*(.*)$/);
  let level = "";
  if (inner) {
    time = inner[2];
    level = inner[3].trim().toLowerCase();
    message = inner[4];
  }
  let source = "";
  const tagged = message.match(/\s*\[([^\]]+)\]\s*$/);
  if (tagged) {
    source = tagged[1];
    message = message.slice(0, tagged.index).trim();
  }
  if (!level) level = logLevel(message);
  if (level === "warning") level = "warn";
  return { time, level, message, source };
}

function renderLogLine(line) {
  const parsed = parseLogLine(line);
  const source = parsed.source ? parsed.source.split(".").pop().replace(/^_/, "") : "";
  return `<div class="log-line ${parsed.level}">
    <span class="log-time">${esc(parsed.time)}</span>
    <span class="log-level">${esc(parsed.level || "info")}</span>
    <span class="log-message">${esc(parsed.message)}</span>
    ${source ? `<span class="log-source" title="${esc(parsed.source)}">${esc(source)}</span>` : ""}
  </div>`;
}

function logLevel(line) {
  const text = line.toLowerCase();
  if (/\b(error|fatal|critical|exception|traceback|failed|refused)\b/.test(text)) return "error";
  if (/\b(warn|warning)\b/.test(text)) return "warn";
  if (/\bdebug\b/.test(text)) return "debug";
  return "";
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
  } catch {
    /* the page already reports its own errors */
  }
}

const renderers = { vitals, conversations, memory, system, config };
const render = renderers[page];

if (render) {
  render().catch((error) => {
    const target = document.querySelector(".content");
    if (target) target.insertAdjacentHTML("beforeend", `<div class="panel"><div class="empty error">${esc(error.message)}</div></div>`);
  });
  setInterval(() => render().catch(() => {}), 10000);
  setInterval(status, 10000);
  status();
}

document.querySelectorAll(".range button[data-period]").forEach((button) => {
  button.addEventListener("click", () => {
    state.period = button.dataset.period;
    document.querySelectorAll(".range button[data-period]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    if (page === "vitals") render();
  });
});

const search = document.getElementById("session-search");
search?.addEventListener("input", (event) => {
  state.search = event.target.value;
  clearTimeout(search._timer);
  search._timer = setTimeout(conversations, 200);
});


document.getElementById("log-search")?.addEventListener("input", (event) => {
  state.logs = event.target.value;
  system();
});

document.getElementById("refresh-logs")?.addEventListener("click", system);


document.querySelectorAll(".range button[data-view]").forEach((button) => {
  button.addEventListener("click", () => {
    state.configView = button.dataset.view;
    document.querySelectorAll(".range button[data-view]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    config();
  });
});


window.addEventListener(
  "scroll",
  () => {
    if (document.body.dataset.page !== "conversations") return;
    state.conversationPinned =
      window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 120;
  },
  { passive: true },
);
