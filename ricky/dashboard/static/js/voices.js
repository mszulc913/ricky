import { playButton, togglePlayback } from "./audio.js";
import { niceMax, tile, tiles } from "./charts.js";
import { esc, getJson, markBusy, on, pageRoot, postJson, startPage, updateView } from "./core.js";
import { badge, compact, fromNs, levelAbove, levelBelow, moment, num, percent, plural, tipMarkup } from "./format.js";

const REFRESH_MS = 30000;
const PERSON_COLORS = ["#3987e5", "#d95926", "#199e70"];
const OTHER_PERSON_COLOR = "#d5c4a1";
const UNKNOWN_COLOR = "#7c6f64";
const SAMPLE_SIZE = 10;
const SCORE_BIN = 0.05;
const PROFILE_LIMIT = 50;
const MAP_WIDTH = 900;
const MAP_HEIGHT = 360;
const MAP_MIN_ZOOM = 0.25;
const MAP_FIT_ZOOM = 0.8;
const MAP_MAX_ZOOM = 40;
const MAP_WHEEL_SPEED = 0.002;
const MAP_DRAG_PX = 3;
const DOT_RADIUS = 3.5;
const KIND_LAYERS = { message: 0, unknown_voice: 1, voiceprint: 2 };
const NAMED_LEVELS = [80, 60];
const WRONG_LEVELS = [5, 15];
const FIT_LEVELS = [0.6, 0.45];

const state = { data: null, open: null, filter: "all", sample: null };
const map = { started: false, worker: null, points: [], names: {}, positions: null, known: new Map(), anchors: [], step: 0, done: false, view: fitView(), drag: null, dragged: false, hovered: null };

async function refresh() {
  if (!document.getElementById("voice-summary")) {
    updateView(
      pageRoot,
      `<div id="voice-summary" class="content-stack"></div>
      <section class="panel"><div class="panel-head"><h2 title="t-SNE of the newest voiceprints and messages">Map</h2></div><div id="voice-map"><div class="loading"><span class="spinner"></span>loading</div></div></section>
      <div id="voice-details" class="content-stack"></div>
      <section class="panel"><div class="panel-head"><h2>Messages</h2><span class="muted" id="voice-message-note"></span></div><div id="voice-messages"></div></section>`,
    );
  }
  const data = await getJson("/api/voices");
  state.data = data;
  state.sample ??= sampleToCheck(data.messages);
  updateView(document.getElementById("voice-summary"), summaryMarkup(data));
  updateView(document.getElementById("voice-messages"), messagesMarkup(data));
  document.getElementById("voice-message-note").textContent = String(data.messages.length);
  drawDetails();
  if (map.started) return;
  map.started = true;
  drawMap().catch((error) => showError(error.message));
}

function drawDetails() {
  const data = state.data;
  const html = data.error || (!data.enabled && !data.people.length) ? "" : `${peopleMarkup(data.people)}${unknownVoicesMarkup(data.unknown_voices, data.people)}${scoresMarkup(data.messages, data.thresholds)}`;
  updateView(document.getElementById("voice-details"), html);
  applyFocus();
}

function personColors(ids) {
  return new Map([...ids].sort().map((id, index) => [id, PERSON_COLORS[index] || OTHER_PERSON_COLOR]));
}

function swatch(color, hollow = false) {
  return `<span class="voice-swatch${hollow ? " hollow" : ""}" style="--swatch:${color}"></span>`;
}

function isUnknown(speaker) {
  return !speaker || speaker.startsWith("unknown-");
}

function rate(part, whole) {
  return whole ? percent((100 * part) / whole) : "n/a";
}

function sampleToCheck(messages) {
  const unchecked = messages.filter((message) => !isUnknown(message.heard_as) && !message.checked);
  const shuffled = [...unchecked].sort(() => Math.random() - 0.5);
  return new Set(shuffled.slice(0, SAMPLE_SIZE).map((message) => message.key));
}

function summaryMarkup(data) {
  if (data.error) return `<section class="panel"><div class="empty error">I cannot read the voices yet: ${esc(data.error)}.</div></section>`;
  if (!data.enabled && !data.people.length) return '<section class="panel"><div class="empty">Speaker recognition is off. Set speakers.enabled to true.</div></section>';
  const accuracy = data.accuracy;
  const checked = accuracy.checked_right + accuracy.checked_wrong;
  const interval = accuracy.wrong_interval;
  const wrongNote = checked
    ? `${accuracy.checked_wrong} of ${checked} you checked${interval ? `, 95% between ${percent(100 * interval[0])} and ${percent(100 * interval[1])}` : ""}`
    : "Check messages in the list below";
  const namedPercent = accuracy.message_count ? (100 * accuracy.named_count) / accuracy.message_count : null;
  return `<div class="voice-error" id="voice-error" role="alert"></div>
    <section class="panel">
      <div class="panel-head"><h2>Accuracy</h2><span class="muted">last ${accuracy.message_count} messages</span></div>
      ${tiles([
        tile("Named", rate(accuracy.named_count, accuracy.message_count), { level: levelAbove(namedPercent, ...NAMED_LEVELS), hint: `${accuracy.named_count} named, ${accuracy.unknown_count} unknown` }),
        tile("Wrong names", accuracy.wrong_rate === null ? "n/a" : percent(100 * accuracy.wrong_rate), { level: levelBelow(accuracy.wrong_rate === null ? null : 100 * accuracy.wrong_rate, ...WRONG_LEVELS), hint: wrongNote }),
        tile("Corrected by people", String(accuracy.answered_corrected), { level: accuracy.answered_corrected ? "warn" : "", hint: `${accuracy.answered_confirmed} names confirmed by people` }),
      ])}
    </section>`;
}

function peopleMarkup(people) {
  const colors = personColors(people.map((person) => person.id));
  const rows = people.map((person) => {
    const checked = person.checked_right + person.checked_wrong;
    const row = `<tr ${opener("person", person.id)}>
      <td class="nowrap">${swatch(colors.get(person.id))}<b>${esc(person.name)}</b></td>
      <td>${fill(person.voiceprint_count, PROFILE_LIMIT, `${person.voiceprint_count} / ${PROFILE_LIMIT}`)}</td>
      <td class="nowrap muted">${esc(moment(fromNs(person.learned_at_ns)))}</td>
      <td class="nowrap">${checked ? badge(`${person.checked_wrong} of ${checked} wrong`, person.checked_wrong ? "bad" : "good") : ""}</td>
      <td><div class="actions nowrap row-actions">
        <button type="button" class="action small" data-voice-action="rename" data-person-id="${esc(person.id)}" data-name="${esc(person.name)}">Rename</button>
        <button type="button" class="action small danger" data-voice-action="forget" data-person-id="${esc(person.id)}" data-name="${esc(person.name)}">Forget</button>
      </div></td>
    </tr>`;
    return isOpen("person", person.id) ? row + personVoiceprints(person, people) : row;
  });
  return `<section class="panel">
    <div class="panel-head"><h2>People</h2></div>
    ${people.length
      ? `<table class="voice-list"><thead><tr><th>Person</th><th>Voiceprints</th><th>Last learned</th><th>Your checks</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table>`
      : '<div class="empty">I know no voices yet. Tell me who speaks, or name an unknown voice below.</div>'}
  </section>`;
}

function personVoiceprints(person, people) {
  const others = people.filter((other) => other.id !== person.id);
  const rows = person.voiceprints.map((voiceprint) => `<tr data-key="${esc(voiceprint.key)}">
      <td class="nowrap muted">${esc(moment(fromNs(voiceprint.at_ns)))}</td>
      <td>${voiceprint.transcript === null ? '<span class="muted">Not kept</span>' : said(voiceprint.transcript, voiceprint.recording_id)}</td>
      <td class="num ${levelAbove(voiceprint.fit, ...FIT_LEVELS)}">${num(voiceprint.fit, 2)}</td>
      <td><div class="chips">${others.map((other) => assignChip("assign", voiceprint.key, other.id, other.name)).join("")}${assignChip("unassign", voiceprint.key, "", "Nobody")}${assignChip("name", voiceprint.key, "", "New…")}</div></td>
    </tr>`);
  return expansion(5, `<table><thead><tr><th>Heard</th><th>Message</th><th class="num" title="Similarity to the rest of the profile. A low fit is probably someone else">Fit</th><th>Move to</th></tr></thead><tbody>${rows.join("")}</tbody></table>`);
}

function unknownVoicesMarkup(unknownVoices, people) {
  const row = (voice) => {
    const closest = voice.similarities[0];
    const newest = voice.messages[0];
    const line = `<tr ${opener("unknown", voice.key)}>
      <td class="nowrap">${swatch(UNKNOWN_COLOR)}${esc(voice.tag)}</td>
      <td class="num">${voice.message_count}</td>
      <td class="nowrap muted">${esc(moment(fromNs(voice.last_at_ns)))}</td>
      <td class="nowrap">${closest ? `${esc(closest.name)} <span class="muted">${num(closest.similarity, 2)}</span>` : ""}</td>
      <td class="nowrap">${voice.answers.map((answer) => `${esc(answer.name)} <span class="muted">×${answer.count}</span>`).join(", ")}</td>
      <td class="voice-newest">${newest?.transcript ? said(newest.transcript, newest.recording_id) : ""}</td>
    </tr>`;
    return isOpen("unknown", voice.key) ? line + unknownVoiceMessages(voice, people) : line;
  };
  const head = '<thead><tr><th>Voice</th><th class="num">Messages</th><th>Last heard</th><th title="The person whose voiceprints are most similar to this voice">Closest</th><th title="An unknown voice gets a name at 3 messages and 2 answers with that name">Answers</th><th>Newest</th></tr></thead>';
  return `<section class="panel">
    <div class="panel-head"><h2>Unknown voices</h2><span class="muted">${unknownVoices.length}</span></div>
    ${unknownVoices.length ? `<table class="voice-list">${head}<tbody>${unknownVoices.map(row).join("")}</tbody></table>` : '<div class="empty">No unknown voices.</div>'}
  </section>`;
}

function unknownVoiceMessages(voice, people) {
  const everyone = voice.similarities
    .map((item) => `<button type="button" class="chip" data-voice-action="assign-group" data-key="${esc(voice.key)}" data-person-id="${esc(item.id)}" data-name="${esc(item.name)}" data-count="${voice.message_count}"><b>${esc(item.name)}</b> ${num(item.similarity, 2)}</button>`)
    .join("");
  const rows = voice.messages.map((message) => `<tr data-key="${esc(message.key)}">
      <td class="nowrap muted">${esc(moment(fromNs(message.at_ns)))}</td>
      <td>${said(message.transcript || "", message.recording_id)}</td>
      <td class="num">${num(message.score, 2)}</td>
      <td><div class="chips">${people.map((person) => assignChip("assign", message.key, person.id, person.name)).join("")}${assignChip("name", message.key, "", "New…")}</div></td>
    </tr>`);
  const all = voice.messages.length < 2 ? "" : `<tr class="voice-all">
      <td></td>
      <td>All ${voice.message_count} messages</td>
      <td></td>
      <td><div class="chips">${everyone}<button type="button" class="chip" data-voice-action="name-group" data-key="${esc(voice.key)}">New…</button></div></td>
    </tr>`;
  return expansion(6, `<table><thead><tr><th>Heard</th><th>Message</th><th class="num" title="Best score against the profiles when Ricky heard it">Score</th><th>Move to</th></tr></thead><tbody>${all}${rows.join("")}</tbody></table>`);
}

function expansion(columns, content) {
  return `<tr class="voice-expand"><td colspan="${columns}">${content}</td></tr>`;
}

function assignChip(action, key, personId, label) {
  return `<button type="button" class="chip" data-voice-action="${action}" data-key="${esc(key)}" data-person-id="${esc(personId)}" data-name="${esc(label)}">${esc(label)}</button>`;
}

function isOpen(kind, id) {
  return state.open?.kind === kind && state.open.id === id;
}

function opener(kind, id) {
  const open = isOpen(kind, id);
  return `class="voice-row${open ? " selected" : ""}" tabindex="0" aria-expanded="${open}" data-voice-open="${kind}" data-id="${esc(id)}"`;
}

function fill(value, whole, label) {
  const share = Math.max(0, Math.min(1, value / whole));
  return `<span class="voice-fill"><span class="voice-fill-track"><span style="width:${(100 * share).toFixed(1)}%"></span></span><span>${esc(label)}</span></span>`;
}

function said(text, recordingId) {
  return `<div class="voice-said">${recordingId ? playButton(recordingId) : '<i class="icon-slot"></i>'}<span>${esc(text)}</span></div>`;
}

function scoresMarkup(messages, thresholds) {
  const scores = messages.map((message) => message.score).filter((score) => score !== null);
  const named = scores.filter((score) => score >= thresholds.match).length;
  const share = (part) => (scores.length ? percent((100 * part) / scores.length) : "n/a");
  return `<section class="panel">
    <div class="panel-head"><h2 title="Best score of each message against the nearest profile">Match scores</h2><span class="legend"><span><i style="background:var(--blue)"></i>named ${share(named)}</span><span><i style="background:rgba(235,219,178,0.3)"></i>unknown ${share(scores.length - named)}</span></span></div>
    ${scoreHistogram(scores, thresholds)}
  </section>`;
}

function scoreHistogram(scores, thresholds) {
  if (!scores.length) return '<div class="empty">No scores yet.</div>';
  const low = Math.min(0, Math.floor(Math.min(...scores) / SCORE_BIN) * SCORE_BIN);
  const bins = Array.from({ length: Math.round((1 - low) / SCORE_BIN) }, (_, index) => ({ from: low + index * SCORE_BIN, count: 0 }));
  scores.forEach((score) => {
    bins[Math.min(bins.length - 1, Math.max(0, Math.floor((score - low) / SCORE_BIN)))].count += 1;
  });
  const top = niceMax(bins.map((bin) => bin.count));
  const at = (value) => `${(((value - low) / (1 - low)) * 100).toFixed(2)}%`;
  const bars = bins
    .map((bin) => {
      const kind = bin.from + SCORE_BIN / 2 >= thresholds.match ? "named" : "unknown";
      return `<div class="score-bar ${kind}" style="left:calc(${at(bin.from)} + 1px);width:calc(${at(low + SCORE_BIN)} - 2px);height:${((100 * bin.count) / top).toFixed(1)}%" title="${bin.from.toFixed(2)} to ${(bin.from + SCORE_BIN).toFixed(2)}: ${bin.count} messages"></div>`;
    })
    .join("");
  const grid = [top, top / 2].map((value) => `<div class="score-grid" style="bottom:${((100 * value) / top).toFixed(1)}%"><span>${compact(value)}</span></div>`).join("");
  const rules = [["match", thresholds.match], ["learn", thresholds.learn]]
    .map(([label, value]) => `<div class="score-rule ${label}" style="left:${at(value)}"><span>${label} ${value.toFixed(2)}</span></div>`)
    .join("");
  const ticks = Array.from({ length: Math.round((1 - low) / 0.2) + 1 }, (_, index) => low + index * 0.2)
    .map((value) => `<span style="left:${at(value)}">${value.toFixed(1)}</span>`)
    .join("");
  return `<div class="score-chart">
      <div class="score-plot">${grid}${bars}${rules}</div>
      <div class="score-ticks">${ticks}</div>
    </div>`;
}

function messagesMarkup(data) {
  const colors = personColors(data.people.map((person) => person.id));
  const names = new Map([...data.people.map((person) => [person.id, person.name]), ...data.unknown_voices.map((voice) => [voice.key, voice.tag])]);
  const shown = data.messages.filter((message) => {
    if (state.filter === "named") return !isUnknown(message.heard_as);
    if (state.filter === "unknown") return isUnknown(message.heard_as);
    if (state.filter === "check") return state.sample.has(message.key);
    return true;
  });
  const buttons = [["all", "All"], ["named", "Named"], ["unknown", "Unknown"], ["check", "To check"]]
    .map(([value, label]) => `<button type="button" data-voice-filter="${value}" aria-pressed="${state.filter === value}">${label}</button>`)
    .join("");
  const rows = shown.map((message) => {
    const named = !isUnknown(message.heard_as);
    return `<tr class="voice-message">
      <td class="nowrap muted">${esc(moment(fromNs(message.at_ns)))}</td>
      <td>${said(message.transcript, message.recording_id)}</td>
      <td class="nowrap">${heardAs(message, names, colors)}</td>
      <td class="num">${num(message.score, 2)}</td>
      <td class="nowrap">${correction(message, names)}</td>
      <td><div class="actions nowrap row-actions">
        ${named ? `<button type="button" class="icon-button good" title="Right" aria-label="Right" data-voice-action="right" data-key="${esc(message.key)}" data-name="${esc(message.heard_as)}">✓</button>` : ""}
        <button type="button" class="icon-button ${named ? "bad" : ""}" title="${named ? "Wrong: give the name" : "Give the name"}" aria-label="${named ? "Wrong" : "Who"}" data-voice-action="name" data-key="${esc(message.key)}">${named ? "✗" : "?"}</button>
      </div></td>
    </tr>`;
  });
  return `<div class="voice-filters"><div class="range compact" role="group" aria-label="Messages">${buttons}</div>${state.filter === "check" ? '<button type="button" class="action small" data-voice-action="new-sample">New sample</button>' : ""}</div>
    ${rows.length
      ? `<table class="voice-table"><thead><tr><th>Heard</th><th>Message</th><th title="The name Ricky gave, and where the voiceprint is now when that changed">Named as</th><th class="num">Score</th><th title="The name that people or you gave later">Correction</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table>`
      : '<div class="empty">No messages here.</div>'}`;
}

function heardAs(message, names, colors) {
  const color = isUnknown(message.heard_as) ? UNKNOWN_COLOR : colors.get(message.heard_as) || OTHER_PERSON_COLOR;
  const heard = names.get(message.heard_as) || message.heard_as;
  const now = message.person_id || message.unknown_voice;
  const moved = now ? names.get(now) || now : heard;
  const text = `${swatch(color)}${esc(heard)}`;
  return moved === heard ? text : `${text} <span class="muted">→ ${esc(moved)}</span>`;
}

function correction(message, names) {
  if (message.checked) {
    return message.checked === message.heard_as ? badge("Right", "good") : badge(names.get(message.checked) || message.checked, "bad");
  }
  if (message.answered_name) return `<span class="muted">said</span> ${esc(message.answered_name)}`;
  return "";
}

function focusOf() {
  if (map.hovered !== null) return (point) => point.key === map.hovered;
  if (state.open?.kind === "person") return (point) => point.kind === "voiceprint" && point.label === state.open.id;
  if (state.open?.kind === "unknown") return (point) => point.unknown_voice === state.open.id;
  return null;
}

function applyFocus() {
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!svg) return;
  const focus = focusOf();
  svg.classList.toggle("focus", Boolean(focus));
  svg.querySelectorAll(".voice-dot").forEach((dot) => dot.classList.toggle("focused", Boolean(focus?.(map.points[Number(dot.dataset.index)]))));
}

async function drawMap() {
  startMap(await getJson("/api/voices/map"), false);
}

async function refreshMap() {
  const data = await getJson("/api/voices/map");
  const sameNames = JSON.stringify(data.names) === JSON.stringify(map.names);
  const samePoints = data.points.length === map.points.length && data.points.every((point, index) => point.key === map.points[index].key);
  if (!map.positions || !sameNames || !samePoints) return startMap(data, true);
  map.points = data.points;
  renderMap();
}

function startMap(data, warm) {
  const root = document.getElementById("voice-map");
  map.worker?.terminate();
  Object.assign(map, { worker: null, points: data.points, names: data.names, positions: null, anchors: [], step: 0, done: false });
  if (!warm) map.view = fitView();
  if (data.error || data.points.length < 3) {
    updateView(root, `<div class="empty">${data.error ? "No map until I can read the voices." : "The map needs at least 3 voiceprints."}</div>`);
    return;
  }
  const dimensions = vectorOf(data.points[0].vector).length;
  const vectors = new Float32Array(data.points.length * dimensions);
  data.points.forEach((point, index) => vectors.set(vectorOf(point.vector), index * dimensions));
  const initial = warm ? new Float64Array(data.points.flatMap((point) => map.known.get(point.key) ?? [Number.NaN, Number.NaN])) : null;
  updateView(root, mapShell());
  const worker = new Worker("/static/tsne.js");
  map.worker = worker;
  worker.onmessage = (event) => {
    map.positions = event.data.positions;
    map.step = event.data.step;
    map.done = event.data.done;
    if (map.done) map.known = new Map(map.points.map((point, index) => [point.key, [map.positions[index * 2], map.positions[index * 2 + 1]]]));
    renderMap();
  };
  worker.postMessage({ vectors, dimensions, initial });
}

function vectorOf(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let index = 0; index < raw.length; index += 1) bytes[index] = raw.charCodeAt(index);
  return new Float32Array(bytes.buffer);
}

function mapShell() {
  const colors = personColors(Object.keys(map.names));
  const legend = [
    ...[...colors].map(([id, color]) => `<span>${swatch(color)}${esc(map.names[id])}</span>`),
    `<span>${swatch(UNKNOWN_COLOR)}Unknown</span>`,
    `<span title="Named by score, not in the profile">${swatch(OTHER_PERSON_COLOR, true)}By score</span>`,
  ].join("");
  return `<div class="voice-map-head">
      <div class="legend">${legend}</div>
      <div class="voice-map-tools">
        <span class="voice-map-status">Drawing…</span>
        <div class="range" role="group" aria-label="Zoom">
          <button type="button" data-voice-action="zoom-out" aria-label="Zoom out">−</button>
          <button type="button" data-voice-action="zoom-fit">Fit</button>
          <button type="button" data-voice-action="zoom-in" aria-label="Zoom in">+</button>
        </div>
        <button type="button" class="action small" data-voice-action="redraw-map">Redraw</button>
      </div>
    </div>
    <div class="voice-map-body">
      <svg class="voice-map" viewBox="0 0 ${MAP_WIDTH} ${MAP_HEIGHT}" role="img" aria-label="Map of voiceprints. Drag to move, scroll to zoom.">
        <g class="voice-map-view"></g>
        <g class="voice-map-labels"></g>
      </svg>
      <div class="plot-tip voice-tip" hidden></div>
    </div>`;
}

function renderMap() {
  const { points, positions, names } = map;
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!positions || !svg) return;
  const colors = personColors(Object.keys(names));
  const xs = points.map((_, index) => positions[index * 2]);
  const ys = points.map((_, index) => positions[index * 2 + 1]);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const margin = 16;
  const scaleX = (value) => margin + ((value - minX) / (maxX - minX || 1)) * (MAP_WIDTH - 2 * margin);
  const scaleY = (value) => margin + ((value - minY) / (maxY - minY || 1)) * (MAP_HEIGHT - 2 * margin);
  const order = points.map((_, index) => index).sort((a, b) => KIND_LAYERS[points[a].kind] - KIND_LAYERS[points[b].kind]);
  const radius = (DOT_RADIUS / map.view.k).toFixed(3);
  const marks = order.map((index) => {
    const point = points[index];
    const color = point.kind === "unknown_voice" ? UNKNOWN_COLOR : colors.get(point.label) || OTHER_PERSON_COLOR;
    return `<circle cx="${scaleX(xs[index]).toFixed(1)}" cy="${scaleY(ys[index]).toFixed(1)}" r="${radius}" class="voice-dot${point.kind === "message" ? " hollow" : ""}" style="--dot:${color}" data-index="${index}"/>`;
  });
  map.anchors = [...colors.keys()].flatMap((id) => {
    const own = points.flatMap((point, index) => (point.kind === "voiceprint" && point.label === id ? [index] : []));
    if (!own.length) return [];
    const x = own.reduce((total, index) => total + scaleX(xs[index]), 0) / own.length;
    const y = own.reduce((total, index) => total + scaleY(ys[index]), 0) / own.length;
    return [{ name: names[id], x, y }];
  });
  svg.querySelector(".voice-map-view").innerHTML = marks.join("");
  document.querySelector("#voice-map .voice-map-status").textContent = map.done ? "" : "Drawing…";
  placeMap();
  applyFocus();
}

function placeMap() {
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!svg) return;
  const { x, y, k } = map.view;
  svg.querySelector(".voice-map-view").setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${k.toFixed(4)})`);
  svg.querySelector(".voice-map-labels").innerHTML = map.anchors
    .map((anchor) => `<text x="${(anchor.x * k + x).toFixed(1)}" y="${(anchor.y * k + y - 12).toFixed(1)}" class="voice-label" text-anchor="middle">${esc(anchor.name)}</text>`)
    .join("");
}

function zoom(factor, center = { x: MAP_WIDTH / 2, y: MAP_HEIGHT / 2 }) {
  const { view } = map;
  const k = Math.min(Math.max(view.k * factor, MAP_MIN_ZOOM), MAP_MAX_ZOOM);
  setView({ x: center.x - ((center.x - view.x) * k) / view.k, y: center.y - ((center.y - view.y) * k) / view.k, k });
}

function setView(view) {
  map.view = view;
  const radius = (DOT_RADIUS / view.k).toFixed(3);
  document.querySelectorAll("#voice-map .voice-dot").forEach((dot) => dot.setAttribute("r", radius));
  placeMap();
}

function fitView() {
  return { x: (MAP_WIDTH * (1 - MAP_FIT_ZOOM)) / 2, y: (MAP_HEIGHT * (1 - MAP_FIT_ZOOM)) / 2, k: MAP_FIT_ZOOM };
}

function mapCoordinates(svg, event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function pointAt(event) {
  const dot = event.target instanceof Element ? event.target.closest(".voice-dot") : null;
  return dot ? map.points[Number(dot.dataset.index)] : null;
}

function showMapTip(event) {
  const tip = document.querySelector(".voice-tip");
  if (!tip) return;
  const point = map.drag ? null : pointAt(event);
  if (!point) {
    tip.hidden = true;
    return;
  }
  tip.innerHTML = tipMarkup(map.names[point.label] || point.label, point.transcript || "No words");
  const box = document.querySelector("#voice-map .voice-map-body").getBoundingClientRect();
  tip.style.left = `${event.clientX - box.left}px`;
  tip.style.top = `${event.clientY - box.top}px`;
  tip.hidden = false;
}

function dragMap(event) {
  const { drag } = map;
  const svg = document.querySelector("#voice-map svg.voice-map");
  if (!drag || !svg) return;
  if (!event.buttons) {
    endDrag();
    return;
  }
  if (!drag.moved && Math.hypot(event.clientX - drag.clientX, event.clientY - drag.clientY) < MAP_DRAG_PX) return;
  if (!drag.moved) {
    drag.moved = true;
    svg.setPointerCapture(event.pointerId);
    svg.classList.add("dragging");
  }
  const point = mapCoordinates(svg, event);
  map.view = { ...map.view, x: map.view.x + point.x - drag.x, y: map.view.y + point.y - drag.y };
  drag.x = point.x;
  drag.y = point.y;
  placeMap();
}

function endDrag() {
  map.dragged = Boolean(map.drag?.moved);
  map.drag = null;
  document.querySelector("#voice-map svg.voice-map")?.classList.remove("dragging");
}

function showError(message) {
  const node = document.getElementById("voice-error");
  if (node) node.textContent = message;
}

async function runAction(button) {
  const { voiceAction: action, key, personId, name } = button.dataset;
  switch (action) {
    case "redraw-map":
      return drawMap();
    case "zoom-in":
      return zoom(2);
    case "zoom-out":
      return zoom(0.5);
    case "zoom-fit":
      return setView(fitView());
    case "new-sample":
      state.sample = sampleToCheck(state.data.messages);
      return updateView(document.getElementById("voice-messages"), messagesMarkup(state.data));
    case "right":
      await postJson("/api/voices/name", { key, name });
      break;
    case "name": {
      const answer = window.prompt("Who spoke this message? Give a name or an id.");
      if (!answer) return;
      await postJson("/api/voices/name", { key, name: answer });
      break;
    }
    case "assign":
      await postJson("/api/voices/assign", { key, person_id: personId });
      break;
    case "unassign":
      await postJson("/api/voices/unassign", { key });
      break;
    case "name-group": {
      const answer = window.prompt("Who is this voice? All its messages go into that person's profile.");
      if (!answer) return;
      await postJson("/api/voices/name-group", { key, name: answer });
      break;
    }
    case "assign-group": {
      const count = Number(button.dataset.count);
      if (!window.confirm(`Put ${plural(count, "message", "messages")} of this voice into the profile of ${name}?`)) return;
      await postJson("/api/voices/assign-group", { key, person_id: personId });
      break;
    }
    case "rename": {
      const answer = window.prompt(`New name for ${name}:`, name);
      if (!answer || answer === name) return;
      await postJson("/api/voices/rename", { person_id: personId, name: answer });
      break;
    }
    case "forget":
      if (!window.confirm(`Forget the voice of ${name}? Ricky deletes the profile. The messages stay.`)) return;
      await postJson("/api/voices/forget", { person_id: personId });
      break;
    default:
      return;
  }
  showError("");
  map.hovered = null;
  await refresh();
  await refreshMap();
}

function toggleOpen(kind, id) {
  state.open = isOpen(kind, id) ? null : { kind, id };
  drawDetails();
}

function hover(key) {
  if (map.hovered === key) return;
  map.hovered = key;
  applyFocus();
}

on(pageRoot, "click", "button[data-voice-action]", (_event, button) => {
  markBusy(button, () => runAction(button)).catch((error) => showError(error.message));
});

on(pageRoot, "click", "[data-voice-open]", (event, row) => {
  if (!event.target.closest("button")) toggleOpen(row.dataset.voiceOpen, row.dataset.id);
});

on(pageRoot, "keydown", "[data-voice-open]", (event, row) => {
  if (event.key === "Enter") toggleOpen(row.dataset.voiceOpen, row.dataset.id);
});

on(pageRoot, "click", "button[data-voice-filter]", (_event, button) => {
  state.filter = button.dataset.voiceFilter;
  updateView(document.getElementById("voice-messages"), messagesMarkup(state.data));
});

on(pageRoot, "mouseover", "#voice-details", (event) => {
  const row = event.target.closest(".voice-expand tr[data-key]");
  hover(row ? row.dataset.key : null);
});

pageRoot.addEventListener(
  "mouseleave",
  (event) => {
    if (event.target.id === "voice-details") hover(null);
  },
  true,
);

on(pageRoot, "pointerdown", "svg.voice-map", (event, svg) => {
  if (event.button !== 0) return;
  const point = mapCoordinates(svg, event);
  map.drag = { clientX: event.clientX, clientY: event.clientY, x: point.x, y: point.y, moved: false };
});

on(pageRoot, "pointermove", "#voice-map", (event) => {
  dragMap(event);
  showMapTip(event);
});

on(pageRoot, "pointerup", "#voice-map", endDrag);
on(pageRoot, "pointercancel", "#voice-map", endDrag);

on(
  pageRoot,
  "wheel",
  "svg.voice-map",
  (event, svg) => {
    event.preventDefault();
    zoom(Math.exp(-event.deltaY * MAP_WHEEL_SPEED), mapCoordinates(svg, event));
  },
  { passive: false },
);

on(pageRoot, "click", "#voice-map", (event) => {
  if (map.dragged) {
    map.dragged = false;
    return;
  }
  const point = pointAt(event);
  if (point?.recording_id) togglePlayback(point.recording_id);
});

startPage(refresh, { refreshMs: REFRESH_MS });
