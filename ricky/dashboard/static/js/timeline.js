import { esc } from "./core.js";
import { duration, durationTick, tipMarkup } from "./format.js";
import { STAGES, stageLabel } from "./stages.js";

const INPUT_STAGES = new Set(["speech_to_text", "speaker_embedding"]);

export function timelineMarkup(timeline) {
  const total = timeline?.total_ms || 0;
  const spans = timeline?.spans || [];
  const waits = timeline?.waits || [];
  const rows = Object.entries(STAGES)
    .map(([stage, { label, color }]) => {
      const lane = { key: stage, label, color };
      return `<div class="timeline-row">
        <span class="timeline-name">${esc(label)}</span>
        <div class="timeline-track">
          ${waits.filter((wait) => wait.stage === stage).map((wait) => timelineBar(wait, lane, total, true)).join("")}
          ${spans.filter((span) => span.stage === stage).map((span) => timelineBar(span, lane, total)).join("")}
          ${stage === "chat" ? timelineDividers(spans.filter((span) => span.stage === stage), total) : ""}
        </div>
      </div>`;
    })
    .join("");
  return `<div class="timeline">
    ${rows}
    <div class="timeline-axis">
      <span class="timeline-name"></span>
      <span class="timeline-ticks"><span>0</span><span>${durationTick(total / 2)}</span><span>${durationTick(total)}</span></span>
    </div>
    <div class="plot-tip" hidden></div>
  </div>`;
}

export function failureMarks(failures) {
  return failures
    .map((failure) => {
      const stage = stageLabel(failure.stage);
      const title = [`${stage}: ${failureTarget(failure)}`, failureReason(failure)].filter(Boolean).join("\n");
      return failure.fallback_to
        ? `<span class="status" title="${esc(title)}"><i class="warn"></i>${esc(stage)} fallback</span>`
        : `<span class="status" title="${esc(title)}"><i class="bad"></i>${esc(stage)} failed</span>`;
    })
    .join("");
}

export function stackBar(timeline) {
  const total = timeline?.total_ms || 0;
  if (!total) return "";
  const segments = [...(timeline.stages || []), { stage: "other", duration_ms: timeline.other_ms || 0 }]
    .filter((segment) => segment.duration_ms > 0)
    .map((segment) => `<i style="width:${((segment.duration_ms / total) * 100).toFixed(2)}%;background:${STAGES[segment.stage]?.color || "transparent"}"></i>`)
    .join("");
  return `<span class="stack-bar">${segments}</span>`;
}

export function failureTarget(failure) {
  return failure.fallback_to ? `${shortModel(failure.target)} → ${shortModel(failure.fallback_to)}` : shortModel(failure.target);
}

export function shortModel(name) {
  return (name || "").split("/").pop();
}

export function failureReason(failure) {
  return failure.message || failure.error_type || "";
}

export function placedFailures(turn, onInput) {
  return (turn?.failures || []).filter((failure) => INPUT_STAGES.has(failure.stage) === onInput);
}

function timelineBar(span, lane, total, wait = false) {
  const width = (span.duration_ms / (total || 1)) * 100;
  const left = (span.start_ms / (total || 1)) * 100;
  const label = wait ? `${lane.label} wait` : lane.label;
  const common = `data-stage="${lane.key}" data-tip="${esc(tipMarkup(duration(span.duration_ms), label))}"`;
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
  const ordered = [...spans].sort((left, right) => left.start_ms - right.start_ms);
  return ordered
    .slice(1)
    .map((span, index) => {
      const previous = ordered[index];
      if (span.start_ms <= previous.start_ms + previous.duration_ms) return "";
      return `<span class="timeline-divider" style="left:${((span.start_ms / (total || 1)) * 100).toFixed(2)}%"></span>`;
    })
    .join("");
}

function highlight(timeline, stage, anchor) {
  const bars = [...timeline.querySelectorAll(".timeline-bar, .timeline-mark")];
  const legend = timeline.closest(".panel")?.querySelector(".breakdown-legend");
  const items = legend ? [...legend.querySelectorAll(".breakdown-item[data-part]")] : [];
  const tip = timeline.querySelector(".plot-tip");
  timeline.classList.toggle("has-hover", stage !== null);
  bars.forEach((bar) => bar.classList.toggle("is-hot", stage !== null && (anchor ? bar === anchor : bar.dataset.stage === stage)));
  items.forEach((item) => item.classList.toggle("is-hot", item.dataset.part === stage));
  const bar = stage === null ? null : anchor || bars.find((candidate) => candidate.dataset.stage === stage);
  tip.hidden = !bar;
  if (!bar) return;
  tip.innerHTML = bar.dataset.tip;
  const timelineBox = timeline.getBoundingClientRect();
  const barBox = bar.getBoundingClientRect();
  tip.style.left = `${barBox.left - timelineBox.left + barBox.width / 2}px`;
  tip.style.top = `${barBox.top - timelineBox.top}px`;
}

function legendTimeline(item) {
  return item.closest(".panel")?.querySelector(".timeline");
}

document.addEventListener("mouseover", (event) => {
  if (!(event.target instanceof Element)) return;
  const bar = event.target.closest(".timeline-bar, .timeline-mark");
  if (bar) {
    highlight(bar.closest(".timeline"), bar.dataset.stage, bar);
    return;
  }
  const item = event.target.closest(".breakdown-item[data-part]");
  const timeline = item ? legendTimeline(item) : null;
  if (timeline) highlight(timeline, item.dataset.part, null);
});

document.addEventListener("mouseout", (event) => {
  if (!(event.target instanceof Element)) return;
  const source = event.target.closest(".timeline-bar, .timeline-mark, .breakdown-item[data-part]");
  if (!source || source.contains(event.relatedTarget)) return;
  const timeline = source.closest(".timeline") || legendTimeline(source);
  if (timeline) highlight(timeline, null, null);
});
