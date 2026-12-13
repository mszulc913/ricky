import { esc } from "./core.js";
import { day, duration, figure, moment, num, tipMarkup } from "./format.js";

let gradientId = 0;

export function tiles(items) {
  return `<div class="tiles">${items.join("")}</div>`;
}

export function tile(label, value, { level = "", hint = "", extra = "" } = {}) {
  return `<div class="tile ${level}"${hint ? ` title="${esc(hint)}"` : ""}>
    <span class="tile-label">${esc(label)}</span>
    ${figure(value)}
    ${extra}
  </div>`;
}

export function panel(title, body, { tools = "", id = "" } = {}) {
  return `<section class="panel"${id ? ` id="${id}"` : ""}><div class="panel-head"><h2>${esc(title)}</h2>${tools}</div>${body}</section>`;
}

export function facts(pairs) {
  return `<div class="facts">${pairs.map(([key, value]) => `<div class="fact"><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`).join("")}</div>`;
}

export function niceMax(values) {
  const max = Math.max(...values, 1);
  const power = 10 ** Math.floor(Math.log10(max));
  const scaled = max / power;
  const step = scaled <= 1 ? 1 : scaled <= 2 ? 2 : scaled <= 5 ? 5 : 10;
  return step * power;
}

export function median(values) {
  if (!values.length) return null;
  const ordered = [...values].sort((a, b) => a - b);
  const middle = (ordered.length - 1) / 2;
  return (ordered[Math.floor(middle)] + ordered[Math.ceil(middle)]) / 2;
}

export function plotFrame(content, points, options = {}) {
  const low = options.min ?? 0;
  const tick = options.tick || num;
  const labels = options.yLabels || [tick(options.max), tick((options.max + low) / 2), tick(low)];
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

export function chart(series, valueKey, color, options = {}) {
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
  const format = options.format || duration;
  const timeAxis = options.time;
  const position = (point, index) =>
    timeAxis
      ? ((Number(point.at) - timeAxis.start) / (timeAxis.end - timeAxis.start)) * 300
      : count === 1
        ? 150
        : (index / (count - 1)) * 300;
  const height = (value) => 100 - ((Math.min(Math.max(value, min), max) - min) / span) * 100;
  const gapWidth = timeAxis && options.maxGap ? (options.maxGap / (timeAxis.end - timeAxis.start)) * 300 : Infinity;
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
  const dots =
    values.length <= 60
      ? runs
          .flat()
          .map(([x, y]) => `<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`)
          .join("")
      : "";
  const points = values.map((value, index) => ({
    x: Number(position(series[index], index).toFixed(1)),
    y: value === null ? null : Number(height(value).toFixed(1)),
    tip: options.tip ? options.tip(series[index], value, index) : tipMarkup(format(value)),
  }));
  const content = `<defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity="0.3"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>
    ${areas.join("")}
    ${lines.join("")}
    ${dots}`;
  return plotFrame(content, points, { ...options, max });
}

export function scatter(series, options = {}) {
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

export function sparkline(series, key, color) {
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

export function timeTicks(times) {
  if (!times.length) return [];
  const picked = [0, Math.floor((times.length - 1) / 2), times.length - 1].map((index) => times[index]);
  const sameDay = day(picked[0]) === day(picked[picked.length - 1]);
  return [...new Set(picked.map((at) => (sameDay ? moment(at).replace("today ", "") : day(at))))];
}

function plotPoints(plot) {
  if (!plot._points) {
    plot._points = JSON.parse(decodeURIComponent(plot.dataset.points || "%5B%5D")).filter((point) => point.y !== null);
  }
  return plot._points;
}

function showPlotTip(event, svg) {
  const plot = svg.closest(".plot");
  const points = plotPoints(plot);
  if (!points.length) return;
  const tip = plot.querySelector(".plot-tip");
  const cross = plot.querySelector(".plot-cross");
  const dot = plot.querySelector(".plot-cross-dot");
  const box = svg.getBoundingClientRect();
  const cursor = Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1) * 300;
  const nearest = points.reduce((best, point) => (Math.abs(point.x - cursor) < Math.abs(best.x - cursor) ? point : best));
  cross.setAttribute("x1", nearest.x);
  cross.setAttribute("x2", nearest.x);
  cross.style.display = "";
  dot.setAttribute("cx", nearest.x);
  dot.setAttribute("cy", nearest.y);
  dot.style.display = "";
  tip.innerHTML = nearest.tip;
  tip.hidden = false;
  tip.style.left = `${nearest.x * (box.width / 300)}px`;
  tip.style.top = `${(nearest.y / 100) * box.height}px`;
}

function hidePlotTip(svg) {
  const plot = svg.closest(".plot");
  plot.querySelector(".plot-tip").hidden = true;
  plot.querySelector(".plot-cross").style.display = "none";
  plot.querySelector(".plot-cross-dot").style.display = "none";
}

document.addEventListener("mousemove", (event) => {
  const svg = event.target instanceof Element ? event.target.closest(".plot-svg") : null;
  if (svg) showPlotTip(event, svg);
});

document.addEventListener("mouseout", (event) => {
  const svg = event.target instanceof Element ? event.target.closest(".plot-svg") : null;
  if (svg && !svg.contains(event.relatedTarget)) hidePlotTip(svg);
});
