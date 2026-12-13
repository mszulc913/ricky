import { plotFrame } from "./charts.js";
import { esc, pageRoot, startPage, updateView } from "./core.js";

const WINDOW_MS = 30000;
const BUCKET_MS = 100;
const STALE_MS = 2000;
const METER_MS = 300;
const DELAY_MS = 150;
const MAX_GAP_MS = 500;
const SILENT_DBFS = -80;
const RECONNECT_MS = 2000;
const feed = { since: 0, samples: [], threshold: null, releaseThreshold: null, clockOffset: null, stream: null, drawing: false };
const CHARTS = [
  {
    key: "probability",
    title: "Voice probability",
    note: `peak per ${BUCKET_MS} ms / shaded is speech`,
    color: "#fabd2f",
    min: 0,
    max: 1,
    yLabels: ["1", "0.5", "0"],
    area: true,
    guides: () => [[feed.threshold, "4 3"], [feed.releaseThreshold, "1 3"]],
    value: (bucket) => bucket.probability,
  },
  {
    key: "level",
    title: "Level",
    note: `peak rms per ${BUCKET_MS} ms`,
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
    title: "Speaker direction",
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

function openStream() {
  if (feed.stream) return;
  const stream = new EventSource("/api/listening/stream");
  feed.stream = stream;
  stream.addEventListener("clock", (event) => {
    const offset = JSON.parse(event.data).now_ns / 1e6 - Date.now();
    feed.clockOffset = feed.clockOffset === null ? offset : feed.clockOffset * 0.9 + offset * 0.1;
    if (!feed.drawing) {
      feed.drawing = true;
      requestAnimationFrame(draw);
    }
  });
  stream.addEventListener("samples", (event) => {
    const fresh = JSON.parse(event.data)
      .filter((sample) => sample.at_ns > feed.since)
      .map((sample) => ({ ...sample, at: sample.at_ns / 1e6 }));
    if (!fresh.length) return;
    const latest = fresh[fresh.length - 1];
    feed.threshold = latest.threshold;
    feed.releaseThreshold = latest.release_threshold;
    const keep = WINDOW_MS + DELAY_MS + BUCKET_MS;
    feed.samples = [...feed.samples, ...fresh].filter((sample) => latest.at - sample.at <= keep);
    feed.since = latest.at_ns;
  });
  stream.addEventListener("error", () => {
    if (stream.readyState !== EventSource.CLOSED) return;
    feed.stream = null;
    setTimeout(() => {
      if (!document.hidden) openStream();
    }, RECONNECT_MS);
  });
}

function closeStream() {
  feed.stream?.close();
  feed.stream = null;
}

function draw() {
  requestAnimationFrame(draw);
  const root = pageRoot;
  const now = Date.now() + feed.clockOffset - DELAY_MS;
  const shown = feed.samples.filter((sample) => sample.at <= now && now - sample.at <= WINDOW_MS);
  const last = shown[shown.length - 1];
  if (!last || now - last.at > STALE_MS) {
    updateView(root, `<div class="panel"><div class="empty">No sound. Ricky is not running, or it has no microphone.</div></div>`);
    return;
  }
  updateView(root, layout());
  drawNow(root, shown, last, now);
  const axis = { start: now - WINDOW_MS, end: now };
  const buckets = bucketsOf(shown);
  const x = (at) => ((at - axis.start) / (axis.end - axis.start)) * 300;
  const bands = speechRuns(buckets)
    .map(([start, end]) => `M${x(start).toFixed(1)},0H${x(end + BUCKET_MS).toFixed(1)}V100H${x(start).toFixed(1)}Z`)
    .join("");
  CHARTS.forEach((chart) => drawLiveChart(root.querySelector(`[data-live="${chart.key}"]`), chart, buckets, x, bands));
}

function layout() {
  return `
    <section class="panel">
      <div class="panel-head"><h2>Now</h2><span class="badge speech-chip" data-live="speech"></span></div>
      <div class="listening-now">
        <figure class="doa" data-live="doa"></figure>
        <div class="listening-meters">
          ${meter("probability", "Voice probability", [
            { at: feed.releaseThreshold * 100, label: `release ${feed.releaseThreshold}` },
            { at: feed.threshold * 100, label: `start ${feed.threshold}` },
          ])}
          ${meter("level", "Level", [])}
        </div>
      </div>
    </section>
    <section class="panel">
      <div class="panel-head"><h2>Last ${WINDOW_MS / 1000} seconds</h2></div>
      ${CHARTS.map((chart, index) => `<div class="listening-chart" data-live="${chart.key}">
        <div class="chart-card-head" title="${esc(chart.note)}"><span class="swatch" style="--swatch:${chart.color}"></span><h3>${esc(chart.title)}</h3></div>
        ${plotFrame(liveChartContent(chart), [], {
          yLabels: chart.yLabels,
          xLabels: index === CHARTS.length - 1 ? ["-30 s", "-15 s", "now"] : [],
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
    if (previous !== null && bucket.at - previous <= MAX_GAP_MS) runs[runs.length - 1].push(point);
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

function drawNow(root, shown, last, now) {
  const withinMeter = shown.filter((sample) => now - sample.at <= METER_MS);
  const recent = withinMeter.length ? withinMeter : [last];
  const probability = Math.max(...recent.map((sample) => sample.probability));
  const level = dbfs(Math.max(...recent.map((sample) => sample.rms)));
  const direction = [...shown].reverse().find((sample) => sample.speaker_yaw_from_head !== null);
  const directionAge = direction ? now - direction.at : null;
  setMeter(root, "probability", probability.toFixed(2), probability * 100, last.is_speech);
  setMeter(root, "level", `${level.toFixed(0)} dBFS`, ((level - SILENT_DBFS) / -SILENT_DBFS) * 100, last.is_speech);
  updateView(
    root.querySelector('[data-live="doa"]'),
    `${doaDial(direction, directionAge <= STALE_MS)}<figcaption>${doaCaption(direction, directionAge)}</figcaption>`,
  );
  const speech = root.querySelector('[data-live="speech"]');
  speech.classList.toggle("on", last.is_speech);
  updateView(speech, last.is_speech ? "Speech" : "Silence");
}

function bucketsOf(samples) {
  const buckets = new Map();
  samples.forEach((sample) => {
    const at = Math.floor(sample.at / BUCKET_MS) * BUCKET_MS;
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
    if (run && bucket.at - run[1] <= BUCKET_MS) run[1] = bucket.at;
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
  if (age <= STALE_MS) return `Voice from ${where}.`;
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

document.addEventListener("visibilitychange", () => {
  if (document.hidden) closeStream();
  else openStream();
});

startPage(async () => openStream());
