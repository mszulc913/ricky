import { chart, median, panel, scatter, sparkline, tile, tiles, timeTicks } from "./charts.js";
import { esc, getJson, on, pageRoot, startPage, updateView } from "./core.js";
import { badge, compact, cost, duration, durationTick, figure, fromNs, levelAbove, levelBelow, moment, num, percent, plural, tipMarkup } from "./format.js";
import { icon } from "./icons.js";
import { noticeParts, noticesMarkup, partsMarkup, spokenParts } from "./parts.js";
import { COLORS, STAGES, stageLabel } from "./stages.js";
import { failureReason, shortModel, timelineMarkup } from "./timeline.js";

const REFRESH_MS = 10000;
const TREND_CONVERSATIONS = 25;
const MAX_POINTS = 80;
const WAIT_LEVELS = [2000, 4000];
const FIRST_TOKEN_LEVELS = [1000, 2000];
const CACHE_LEVELS = [80, 50];
const TABLE_STAGES = ["speech_to_text", "chat", "text_to_speech", "execute_tool"];

const state = { current: null, history: null, historyFor: undefined, trendAll: false, wakesAll: false };

async function refresh() {
  const current = await getJson("/api/vitals/current");
  const startedNs = current.conversation?.started_ns ?? null;
  if (current.telemetry_available && (state.history === null || state.historyFor !== startedNs)) {
    state.history = await getJson("/api/vitals/history");
    state.historyFor = startedNs;
  }
  state.current = current;
  draw();
}

function draw() {
  const current = state.current;
  showLogCounts(current.log_counts);
  if (!current.telemetry_available) {
    updateView(pageRoot, `<div class="panel"><div class="empty">Turn on <span class="mono">telemetry.local_storage</span> to see the vitals.</div></div>`);
    return;
  }
  const conversation = current.conversation;
  const turns = conversation?.turns || [];
  const points = conversationPoints();
  const shown = state.trendAll ? points : points.slice(-TREND_CONVERSATIONS);
  updateView(
    pageRoot,
    [
      lastTurnPanel(turns[turns.length - 1] || null, current.speaker_names),
      conversationPanel(conversation),
      stagesPanel(conversation),
      trendPanel(shown),
      wakePanel(),
      failuresPanel(current.failures),
      tokensPanel(shown),
    ].join(""),
  );
}

function conversationPoints() {
  const point = state.current.conversation?.point;
  const history = (state.history?.conversations || []).filter((item) => item.started_ns !== point?.started_ns);
  return point ? [...history, point] : history;
}

function lastTurnPanel(last, speakerNames) {
  if (!last) return panel("Last turn", `<div class="empty">No turns yet.</div>`);
  const timeline = last.timeline;
  const total = timeline?.total_ms || 0;
  const segments = [
    ...(timeline?.stages || []).filter((segment) => segment.duration_ms > 0).map((segment) => ({ key: segment.stage, label: stageLabel(segment.stage), amount: segment.duration_ms, color: STAGES[segment.stage].color })),
    ...(timeline?.other_ms ? [{ key: "other", label: "Other", amount: timeline.other_ms, color: COLORS.other }] : []),
  ];
  const wait = `<div class="breakdown-total"><span class="figure ${levelBelow(last.wait_ms, ...WAIT_LEVELS)}">${figure(duration(last.wait_ms))}</span><span class="breakdown-label" title="${esc(`Wait and first sentence: ${duration(total)}`)}">to first sound</span></div>`;
  return panel(
    "Last turn",
    `<div class="said">${last.request ? noticesMarkup(noticeParts(last.request)) + partsMarkup(spokenParts(last.request), { labelFirst: true, speakerNames }) : ""}</div>
    <div class="breakdown">${wait}${timeline ? timelineMarkup(timeline) : '<div class="empty">No audio in this turn.</div>'}</div>
    ${timeline ? `<div class="breakdown-legend">${segments.map((segment) => `<div class="breakdown-item" data-part="${segment.key}"><span class="legend-label"><i style="background:${segment.color}"></i>${esc(segment.label)}</span><span>${esc(duration(segment.amount))}</span></div>`).join("")}</div>` : ""}`,
    { tools: `<span class="muted">${esc(moment(fromNs(last.started_ns)))}</span>` },
  );
}

function conversationPanel(conversation) {
  if (!conversation) return "";
  const turns = conversation.turns;
  const series = (read) => turns.map((turn) => ({ value: read(turn) }));
  return panel(
    "This conversation",
    tiles([
      tile("Wait to first sound", duration(conversation.wait_ms.p50), {
        level: levelBelow(conversation.wait_ms.p50, ...WAIT_LEVELS),
        hint: "Median from the end of speech to the first sound",
        extra: sparkline(series((turn) => turn.wait_ms), "value", COLORS.wait),
      }),
      tile("First token", duration(conversation.ttft_ms.p50), {
        level: levelBelow(conversation.ttft_ms.p50, ...FIRST_TOKEN_LEVELS),
        hint: "Median time to the first chunk of the LLM",
      }),
      tile("Tokens", compact(conversation.tokens.total), {
        extra: sparkline(series((turn) => (turn.tokens?.input || 0) + (turn.tokens?.output || 0)), "value", STAGES.chat.color),
      }),
      tile("Cache hit", percent(conversation.tokens.cache_hit_percent), { level: levelAbove(conversation.tokens.cache_hit_percent, ...CACHE_LEVELS) }),
      tile("Cost", cost(conversation.tokens.cost)),
    ]),
    { tools: `<span class="muted">${plural(turns.length, "turn", "turns")}</span>` },
  );
}

function stagesPanel(conversation) {
  if (!conversation) return "";
  const rows = TABLE_STAGES.map((stage) => {
    const summary = conversation.latency.find((row) => row.stage === stage);
    if (!summary) return "";
    const fallbacks = conversation.turns.filter((turn) => turn.failures.some((failure) => failure.stage === stage && failure.fallback_to)).length;
    const values = conversation.turns.map((turn) => ({ value: turn.stages.find((item) => item.stage === stage)?.duration_ms ?? null }));
    const slow = summary.p95_ms > 2 * summary.p50_ms ? "warn" : "";
    return `<tr>
      <td><span class="stage-name"><i style="background:${STAGES[stage].color}"></i>${esc(STAGES[stage].label)}</span> ${fallbacks ? badge(`${fallbacks} fell back`, "warn") : ""}</td>
      <td class="mono muted">${esc(summary.model || "")}</td>
      <td class="num">${esc(duration(summary.p50_ms))}</td>
      <td class="num ${slow}">${esc(duration(summary.p95_ms))}</td>
      <td class="num">${sparkline(values, "value", STAGES[stage].color)}</td>
    </tr>`;
  }).join("");
  return panel("Stages", `<table><thead><tr><th>Stage</th><th>Model</th><th class="num">p50</th><th class="num">p95</th><th class="num">Per turn</th></tr></thead><tbody>${rows}</tbody></table>`);
}

function trendPanel(shown) {
  const sampled = downsample(shown);
  const ticks = timeTicks(sampled.map((item) => fromNs(item.started_ns)));
  const card = (label, color, read) => `<article class="chart-card">
    <div class="chart-card-head"><span class="swatch" style="--swatch:${color}"></span><h3>${esc(label)}</h3></div>
    ${chart(
      sampled.map((item) => ({ at: fromNs(item.started_ns), value: read(item) })),
      "value",
      color,
      { height: 80, xLabels: ticks, empty: "No data.", tick: durationTick, tip: (point, amount) => tipMarkup(duration(amount), moment(point.at)) },
    )}
  </article>`;
  return panel(
    "Trend",
    `<div class="chart-grid">
      ${card("Wait to first sound", COLORS.wait, (item) => item.wait_ms)}
      ${TABLE_STAGES.map((stage) => card(STAGES[stage].label, STAGES[stage].color, (item) => item.stage_ms[stage] ?? null)).join("")}
    </div>`,
    { tools: rangeButtons("trend", state.trendAll, `Last ${TREND_CONVERSATIONS}`) },
  );
}

function wakePanel() {
  const wakes = state.wakesAll ? allWakes() : state.current.wakes;
  const thresholds = state.current.wake_thresholds;
  const isFalse = (wake) => wake.outcome === "false_wake";
  const successful = wakes.filter((wake) => !isFalse(wake)).map((wake) => wake.score);
  const rejected = wakes.filter(isFalse).map((wake) => wake.score);
  const plot = scatter(
    wakes.map((wake) => ({
      value: wake.score,
      color: isFalse(wake) ? COLORS.falseWake : COLORS.wake,
      tip: tipMarkup(wake.score.toFixed(2), moment(fromNs(wake.at_ns))),
    })),
    {
      height: 140,
      xLabels: timeTicks(wakes.map((wake) => fromNs(wake.at_ns))),
      empty: "No wakes yet.",
      rules: [thresholds.threshold, thresholds.trusted_threshold].map((value) => ({ value, color: COLORS.threshold })),
    },
  );
  const legend = `<div class="legend panel-body">
    <span><i style="background:${COLORS.wake}"></i>${plural(successful.length, "wake", "wakes")}, median ${successful.length ? median(successful).toFixed(2) : "n/a"}</span>
    <span><i style="background:${COLORS.falseWake}"></i>${plural(rejected.length, "false wake", "false wakes")}, median ${rejected.length ? median(rejected).toFixed(2) : "n/a"}</span>
    <span><i style="background:${COLORS.threshold}"></i>thresholds ${num(thresholds.threshold, 2)} and ${num(thresholds.trusted_threshold, 2)}</span>
  </div>`;
  return panel("Wake word", `${legend}<div class="wake-chart">${plot}</div>`, { tools: rangeButtons("wakes", state.wakesAll, `Last ${state.current.wakes.length}`) });
}

function allWakes() {
  const history = state.history?.wakes || [];
  const last = history.length ? history[history.length - 1].at_ns : -Infinity;
  return [...history, ...state.current.wakes.filter((wake) => wake.at_ns > last)];
}

function failuresPanel(failures) {
  if (!failures.length) return panel("Failed steps", `<div class="empty">No failed steps in the last 14 days.</div>`);
  const rows = groupFailures(failures).map(
    ({ failure, count }) => `<tr>
      <td class="nowrap muted">${esc(moment(fromNs(failure.at_ns)))}</td>
      <td class="nowrap"><span class="stage-name"><i style="background:${STAGES[failure.stage]?.color || COLORS.other}"></i>${esc(stageLabel(failure.stage))}</span>${count > 1 ? ` <span class="muted">×${count}</span>` : ""} ${failure.fallback_to ? badge("Fallback", "warn") : ""}</td>
      <td class="mono nowrap" title="${esc([failure.target, failure.fallback_to].filter(Boolean).join(" → "))}">${esc(shortModel(failure.target))}${failure.fallback_to ? ` <span class="muted">→ ${esc(shortModel(failure.fallback_to))}</span>` : ""}</td>
      <td class="muted truncate" title="${esc(failureReason(failure))}">${esc(failureReason(failure))}</td>
      <td class="num">${failure.conversation_id ? `<a class="icon-action" href="/conversations#${encodeURIComponent(failure.conversation_id)}" title="Open the conversation" aria-label="Open the conversation">${icon("open")}</a>` : ""}</td>
    </tr>`,
  );
  return panel(
    "Failed steps",
    `<table><thead><tr><th>When</th><th>Step</th><th>Model or tool</th><th>Reason</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table>`,
    { tools: `<span class="muted">${plural(failures.length, "step", "steps")} in 14 days</span>` },
  );
}

function groupFailures(failures) {
  const groups = [];
  for (const failure of failures) {
    const last = groups[groups.length - 1];
    const same = last && ["stage", "target", "fallback_to", "conversation_id"].every((key) => last.failure[key] === failure[key]) && failureReason(last.failure) === failureReason(failure);
    if (same) last.count += 1;
    else groups.push({ failure, count: 1 });
  }
  return groups;
}

function tokensPanel(shown) {
  const rows = [...shown].reverse().map(
    (item) => `<tr>
      <td class="truncate">${item.title && item.id ? `<a href="/conversations#${encodeURIComponent(item.id)}" title="${esc(item.title)}">${esc(item.title)}</a>` : '<span class="muted">Untitled</span>'}</td>
      <td class="muted nowrap">${esc(moment(fromNs(item.started_ns)))}</td>
      <td class="num">${num(item.turn_count)}</td>
      <td class="num">${compact(item.tokens.input)}</td>
      <td class="num">${compact(item.tokens.output)}</td>
      <td class="num ${levelAbove(item.tokens.cache_hit_percent, ...CACHE_LEVELS)}">${percent(item.tokens.cache_hit_percent)}</td>
      <td class="num">${cost(item.tokens.cost)}</td>
    </tr>`,
  );
  return panel(
    "Tokens and cost",
    `<table><thead><tr><th>Conversation</th><th>Started</th><th class="num">Turns</th><th class="num">Input</th><th class="num">Output</th><th class="num">Cache hit</th><th class="num">Cost</th></tr></thead><tbody>${rows.join("")}</tbody></table>`,
  );
}

function rangeButtons(name, all, recentLabel) {
  return `<div class="range" role="group"><button type="button" data-${name}="recent" aria-pressed="${!all}">${esc(recentLabel)}</button><button type="button" data-${name}="all" aria-pressed="${all}">14 days</button></div>`;
}

function showLogCounts(counts) {
  const chip = document.getElementById("error-chip");
  const errors = Number(counts?.errors || 0);
  const warnings = Number(counts?.warnings || 0);
  chip.hidden = errors === 0 && warnings === 0;
  chip.title = `${plural(errors, "error", "errors")} and ${plural(warnings, "warning", "warnings")} in the last 24 hours`;
  chip.innerHTML = [errors ? `<span class="bad">${num(errors)}</span>` : "", warnings ? `<span class="warn">${num(warnings)}</span>` : ""].join("");
}

function downsample(series) {
  if (series.length <= MAX_POINTS) return series;
  const step = Math.ceil(series.length / MAX_POINTS);
  return series.filter((_, index) => (series.length - 1 - index) % step === 0);
}

on(pageRoot, "click", "button[data-trend]", (_event, button) => {
  state.trendAll = button.dataset.trend === "all";
  draw();
});

on(pageRoot, "click", "button[data-wakes]", (_event, button) => {
  state.wakesAll = button.dataset.wakes === "all";
  draw();
});

startPage(refresh, { refreshMs: REFRESH_MS });
