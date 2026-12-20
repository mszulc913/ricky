import { recordingLinks } from "./audio.js";
import { facts } from "./charts.js";
import { esc, getJson, latestOnly, markBusy, on, pageRoot, sendJson, startPage, updateView } from "./core.js";
import { badge, compact, cost, duration, fromSeconds, levelAbove, levelBelow, moment, num, percent, shorten, timeOfDay } from "./format.js";
import { icon } from "./icons.js";
import { firstSpeaker, noticeParts, noticesMarkup, partsMarkup, speakerName, speechMarkup, spokenParts, utteranceDetails } from "./parts.js";
import { step } from "./steps.js";
import { failureMarks, placedFailures, stackBar, timelineMarkup } from "./timeline.js";

const LIVE_MS = 120000;
const CACHE_PARTIAL_RATIO = 0.9;
const WAIT_LEVELS = [2000, 4000];
const CACHE_LEVELS = [80, 50];
const SEARCH_DELAY_MS = 200;
const RECONNECT_MS = 2000;
const DRAFT_PREFIX = "draft:";
const REASONING_PREVIEW_CHARS = 160;
const MISSING_PHOTO = '<span class="photo-missing">Photo no longer kept</span>';
const FILTERS = [
  ["showTools", "Tool calls", "tool"],
  ["showThinking", "Reasoning", "reasoning"],
];

const state = {
  rows: new Map(),
  drafts: new Map(),
  selected: null,
  detail: null,
  entryIds: new Set(),
  search: "",
  serverOffsetMs: 0,
  live: new Set(),
  pinned: true,
  stream: null,
  filters: { showTools: true, showThinking: true },
  contextPanel: null,
  speakerNames: {},
  missingPhotos: new Set(),
};

const loadRows = latestOnly((search) => getJson(`/api/conversations?q=${encodeURIComponent(search)}`));
const loadDetail = latestOnly((id) => getJson(`/api/conversations/${encodeURIComponent(id)}`));

async function start() {
  updateView(
    pageRoot,
    `<div class="two-col">
      <div class="list-pane">
        <div class="list-head">
          <label class="search">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg>
            <input id="conversation-search" type="search" placeholder="Search titles and messages">
          </label>
        </div>
        <div class="item-list" id="conversation-list"><div class="loading"><span class="spinner"></span>loading</div></div>
      </div>
      <div class="detail" id="conversation-detail"><div class="loading"><span class="spinner"></span>loading</div></div>
    </div>
    <button type="button" class="action new-messages" id="new-messages" hidden>new messages</button>`,
  );
  openStream();
  await reload();
}

async function reload() {
  state.missingPhotos.clear();
  await refreshRows();
  const linked = idFromHash();
  if (!state.selected) state.selected = state.rows.has(linked) ? linked : [...sortedRows()][0]?.id ?? null;
  renderList();
  if (state.selected) await showDetail(state.selected);
  else updateView(detailRoot(), `<div class="empty">Select a conversation.</div>`);
}

async function refreshRows() {
  const data = await loadRows(state.search);
  if (!data) return;
  state.rows = new Map(data.conversations.map((row) => [row.id, row]));
  renderList();
}

function sortedRows() {
  return [...state.rows.values()].sort((left, right) => new Date(right.started_at) - new Date(left.started_at));
}

function renderList() {
  const drafts = [...state.drafts.values()].filter((draft) => !draft.conversation_id);
  const items = [...drafts.map(draftItem), ...sortedRows().map(rowItem)];
  updateView(listRoot(), items.join("") || `<div class="empty">No conversations found.</div>`);
}

function rowItem(row) {
  const flags = [row.fallback_count ? badge(`${row.fallback_count} fallback`, "warn") : "", isLive(row) ? badge("Live", "live") : ""].join("");
  return `<button class="list-item" data-id="${esc(row.id)}" aria-selected="${state.selected === row.id}">
    <span class="item-title"><strong>${esc(row.summary?.title || row.name)}</strong>${flags}</span>
    <small class="item-meta"><span>${esc(moment(row.started_at))}${originMarkup(row)}</span><span>${esc(duration(fromSeconds(row.duration_seconds)))}</span></small>
  </button>`;
}

function draftItem(draft) {
  const id = `${DRAFT_PREFIX}${draft.draft_id}`;
  return `<button class="list-item" data-id="${esc(id)}" aria-selected="${state.selected === id}">
    <span class="item-title"><strong>${esc(draft.name)}</strong>${badge("Live", "live")}</span>
    <small class="item-meta"><span>${esc(moment(draft.started_at))}${originMarkup(draft)}</span></small>
  </button>`;
}

function originMarkup(conversation) {
  if (conversation.background) return `<span class="item-origin">${icon("schedule")}Background job</span>`;
  if (Number.isInteger(conversation.reminder_job_id)) return `<span class="item-origin" title="Reminder job ${conversation.reminder_job_id}">${icon("notice")}Reminder</span>`;
  return "";
}

function isLive(row) {
  const serverNow = Date.now() + state.serverOffsetMs;
  const drafting = [...state.drafts.values()].some((draft) => draft.conversation_id === row.id);
  return drafting || serverNow - new Date(row.last_at).getTime() < LIVE_MS;
}

function select(id) {
  if (state.selected === id) return;
  state.selected = id;
  state.detail = null;
  state.entryIds = new Set();
  history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  listRoot().querySelectorAll("button[data-id]").forEach((button) => button.setAttribute("aria-selected", String(button.dataset.id === id)));
  hideNewMessages();
  if (id.startsWith(DRAFT_PREFIX)) {
    renderDraftOnly();
    return;
  }
  markBusy(detailRoot(), () => showDetail(id)).catch(() => {});
}

async function showDetail(id) {
  const detail = await loadDetail(id).catch(() => null);
  if (detail === undefined || state.selected !== id) return;
  state.detail = detail;
  state.entryIds = new Set((detail?.entries || []).map((entry) => entry.id));
  state.speakerNames = detail?.speaker_names || state.speakerNames;
  updateView(detailRoot(), detail ? conversationMarkup(detail) : `<div class="empty">Conversation not found.</div>`);
  renderDraftInDetail();
  state.pinned = pinnedToBottom();
}

function renderDraftOnly() {
  const draft = state.drafts.get(state.selected.slice(DRAFT_PREFIX.length));
  if (!draft) {
    updateView(detailRoot(), `<div class="empty">This turn ended.</div>`);
    return;
  }
  const changed = updateView(
    detailRoot(),
    `<div class="detail-head"><div class="detail-title"><h2>${esc(draft.name)}</h2></div>${badge("Live", "live")}</div>
    <div class="transcript">${draftMarkup(draft)}</div>`,
  );
  followAdded(changed);
}

function renderDraftInDetail() {
  const slot = detailRoot().querySelector("#draft-slot");
  if (!slot || !state.detail) return;
  const draft = [...state.drafts.values()].find((item) => item.conversation_id === state.detail.id);
  followAdded(updateView(slot, draft ? draftMarkup(draft) : "") && Boolean(draft));
}

function draftMarkup(draft) {
  const fresh = draft.entries.filter((entry) => !state.entryIds.has(entry.id));
  const session = { entries: fresh, turns: state.detail?.turns || [], recording_ids: {} };
  const context = transcriptContext(session);
  const body = entriesMarkup(fresh, context);
  return body ? `<div class="draft"><div class="draft-label">${badge("Live", "live")}Ricky is answering</div>${body}</div>` : "";
}

function conversationMarkup(detail) {
  const toggles = FILTERS.map(([key, label, kind]) => `<button type="button" data-filter="${key}" data-kind="${kind}" aria-pressed="${state.filters[key]}">${icon(kind)}${label}</button>`).join("");
  return `<div id="conversation-head">${headMarkup(detail)}</div>
    <div class="filters">${toggles}<span class="context-links">${contextPanelLinks(detail)}</span></div>
    <div class="context-panel" id="context-panel">${contextPanelMarkup(detail)}</div>
    <div class="transcript" id="transcript">${transcriptMarkup(detail)}</div>
    <div class="transcript" id="draft-slot"></div>`;
}

function contextPanelLinks(detail) {
  return [detail.system_prompt ? ["prompt", "System prompt"] : null, detail.tools.length ? ["specs", "Tool specs"] : null]
    .filter(Boolean)
    .map(([kind, label]) => `<button type="button" class="context-link" data-context="${kind}" aria-expanded="${state.contextPanel === kind}">${icon(kind)}${label}</button>`)
    .join("");
}

function contextPanelMarkup(detail) {
  switch (state.contextPanel) {
    case "prompt":
      return detail.system_prompt ? systemPromptMarkup(detail.system_prompt) : "";
    case "specs":
      return toolSpecsMarkup(detail.tools);
    default:
      return "";
  }
}

function headMarkup(row) {
  return `<div class="detail-head">
      <div class="detail-title"><h2>${esc(row.summary?.title || row.name)}</h2></div>
      <span class="actions">
        <a class="action" href="/api/conversations/${encodeURIComponent(row.id)}/export" title="${esc(row.id)}">Export</a>
        <button type="button" class="action danger" data-delete-conversation="${esc(row.id)}">Delete</button>
      </span>
    </div>
    ${facts([
      ["Started", moment(row.started_at)],
      ["Duration", duration(fromSeconds(row.duration_seconds))],
      ["Turns", num(row.turn_count)],
      ["Tokens", compact(row.usage.total)],
      ["Cost", cost(row.usage.cost)],
    ])}
    ${row.summary ? `<p class="summary">${esc(row.summary.points.join(" "))}</p>` : ""}`;
}

function transcriptMarkup(detail) {
  return entriesMarkup(detail.entries, transcriptContext(detail));
}

function transcriptContext(session) {
  return {
    results: new Map(session.entries.filter((entry) => entry.role === "tool" && entry.tool_call_id).map((entry) => [entry.tool_call_id, entry])),
    used: new Set(),
    measured: new Set(),
    turns: new Map((session.turns || []).map((item) => [item.trace_id, item])),
    lastAnswers: lastAnswers(session.entries),
    recordingIds: session.recording_ids || {},
    cacheStatuses: cacheStatuses(session.entries),
    speakerNames: state.speakerNames,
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
  const label = status === "miss" ? "Cache miss" : "Partial cache";
  return `<span class="badge" title="${esc(`${num(read)} of ${num(prompt)} prompt tokens read from cache`)}">${label}</span>`;
}

function entriesMarkup(entries, context) {
  const groups = [];
  for (const entry of entries) {
    const previous = groups.at(-1);
    if (entry.role !== "user" && Array.isArray(previous)) previous.push(entry);
    else if (entry.role === "assistant") groups.push([entry]);
    else groups.push(entry);
  }
  return groups.map((group) => (Array.isArray(group) ? rickyTurn(group, context) : transcriptEntry(group, context))).join("");
}

function transcriptEntry(entry, context) {
  if (entry.role === "user") {
    const first = !context.measured.has(entry.trace_id);
    if (first) context.measured.add(entry.trace_id);
    const turn = context.turns.get(entry.trace_id) || null;
    return userMessage(entry, first ? turn : null, first ? context.recordingIds[entry.trace_id] || [] : [], context.lastAnswers.has(entry.trace_id), context.speakerNames);
  }
  if (entry.role === "tool") {
    if (!state.filters.showTools || context.used.has(entry.tool_call_id)) return "";
    return toolResultMessage(entry);
  }
  return "";
}

function rickyTurn(entries, context) {
  const body = entries.map((entry) => (entry.role === "assistant" ? assistantPart(entry, context) : transcriptEntry(entry, context))).join("");
  if (!body) return "";
  const answers = entries.filter((entry) => entry.role === "assistant" && entry.text);
  const model = entries.findLast((entry) => entry.role === "assistant").model || context.turns.get(entries[0].trace_id)?.model;
  const lastAnswer = answers.find((entry) => context.lastAnswers.get(entry.trace_id) === entry.id);
  const turn = lastAnswer ? context.turns.get(lastAnswer.trace_id) : null;
  const failures = turn ? failureMarks(placedFailures(turn, false)) : "";
  const foot = `${answers.map((entry) => cacheBadge(entry, context.cacheStatuses.get(entry.id))).join("")}${failures}${model ? `<span class="model">${esc(model)}</span>` : ""}`;
  return messageShell(entries[0], body, "ricky", foot);
}

function assistantPart(entry, context) {
  const turn = context.turns.get(entry.trace_id) || null;
  const cache = cacheBadge(entry, context.cacheStatuses.get(entry.id));
  const calls = state.filters.showTools
    ? entry.blocks
        .filter((block) => block.type === "tool_call")
        .map((block, index) => {
          const result = context.results.get(block.id);
          if (result) context.used.add(block.id);
          return toolCallMessage(entry, block, result, !entry.text && index === 0 ? cache : "");
        })
        .join("")
    : "";
  const thinking = state.filters.showThinking
    ? entry.blocks
        .filter((block) => block.type === "thinking" && block.content)
        .map((block, index) => reasoningStep(`thinking-${entry.id}-${index}`, block.content))
        .join("")
    : "";
  const answer = entry.text ? `<p>${speechMarkup(entry.text)}</p>${turn ? timingDetails(entry, turn) : ""}` : "";
  return thinking + answer + calls;
}

function systemPromptMarkup(text) {
  const markup = esc(text).replace(/&lt;\/?[a-z_]+(?:(?!&gt;).)*&gt;/g, (tag) => `<span class="markup">${tag}</span>`);
  return `<pre class="system-prompt">${markup}</pre>`;
}

function toolSpecsMarkup(tools) {
  return tools.map((tool) => step("specs", `tool-spec-${tool.name}`, tool.name, esc(tool.description), `<p>${esc(tool.description)}</p><pre>${esc(JSON.stringify(tool.parameters, null, 2))}</pre>`)).join("");
}

function reasoningStep(key, text) {
  return step("reasoning", key, "Reasoning", esc(shorten(text.replace(/\s+/g, " ").trim(), REASONING_PREVIEW_CHARS)), `<p class="reasoning-text">${esc(text)}</p>`);
}

function messageShell(entry, body, kind, foot, label = "") {
  return `<article class="message" data-kind="${kind}" data-entry="${esc(entry.id)}">
    ${label ? `<div class="message-head"><span class="speaker">${esc(label)}</span></div>` : ""}
    <div class="message-body">${body}</div>
    <div class="message-foot"><time>${esc(timeOfDay(entry.at))}</time>${foot}</div>
  </article>`;
}

function userMessage(entry, turn, recordingIds, answered, speakerNames) {
  const parts = entry.parts?.length ? entry.parts : [{ kind: "text", text: entry.text, attributes: {} }];
  const notices = noticesMarkup(noticeParts(parts));
  const spoken = spokenParts(parts);
  const failures = turn ? failureMarks(answered ? placedFailures(turn, true) : turn.failures || []) : "";
  if (!spoken.length) return `<div class="events" data-entry="${esc(entry.id)}">${notices}${failures ? `<div class="message-foot">${failures}</div>` : ""}</div>`;
  const single = spoken.length === 1;
  const footMeta = single && spoken[0].kind === "utterance" ? utteranceDetails(spoken[0], speakerNames).map((detail) => `<span class="foot-meta">${esc(detail)}</span>`).join("") : "";
  const actions = recordingIds.length ? `<span class="foot-actions">${recordingIds.map(recordingLinks).join("")}</span>` : "";
  const speaker = firstSpeaker(spoken);
  return notices + messageShell(entry, partsMarkup(spoken, { showDetails: !single, speakerNames }), "person", actions + footMeta + failures, speaker ? speakerName(speaker, speakerNames) : "You");
}

function timingDetails(entry, turn) {
  const timeline = turn.timeline;
  if (!timeline?.total_ms) return "";
  const tokens = turn.tokens;
  const tokenLine = tokens
    ? `<div class="tokens-line">
        <span>${num(tokens.input)} in</span>
        <span>${num(tokens.cache_read)} cached <b class="${levelAbove(tokens.cache_hit_percent, ...CACHE_LEVELS)}">${percent(tokens.cache_hit_percent)}</b></span>
        <span>${num(tokens.output)} out</span>
        ${turn.tokens_per_second ? `<span>${turn.tokens_per_second} tok/s</span>` : ""}
      </div>`
    : "";
  return `<details class="timing" data-key="timing-${esc(entry.id)}">
    <summary>${stackBar(timeline)}<span class="timing-wait"><b class="${levelBelow(turn.wait_ms, ...WAIT_LEVELS)}">${esc(duration(turn.wait_ms))}</b> to first sound</span></summary>
    <div class="timing-body">${timelineMarkup(timeline)}${tokenLine}</div>
  </details>`;
}

function pretty(value) {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function toolCallMessage(entry, block, result, cache) {
  const status = result ? "" : badge("Running", "info");
  const input = pretty(block.arguments || "{}");
  const noArguments = input === "{}" || input === "[]";
  const output = result ? toolResultMarkup(block.id, result) : '<span class="muted">Waiting for the result</span>';
  const rows = `${noArguments ? "" : `<span class="io-label">In</span><pre data-scroll="tool-input-${esc(block.id)}">${esc(input)}</pre>`}<span class="io-label">Out</span><div>${output}</div>`;
  return step("tool", `tool-${block.id}`, block.name, noArguments ? "" : esc(block.arguments), `<div class="tool-io">${rows}</div>`, { entryId: entry.id, extra: status + cache });
}

function toolResultMessage(entry) {
  const output = toolResultMarkup(entry.tool_call_id || entry.id, entry);
  return step("tool", `tool-result-${entry.id}`, "Result", esc(entry.text), `<div class="tool-io"><span class="io-label">Out</span><div>${output}</div></div>`, { entryId: entry.id });
}

function toolResultMarkup(toolCallId, result) {
  const photos = result.blocks
    .filter((block) => block.type === "image")
    .map((block) => (state.missingPhotos.has(block.id) ? MISSING_PHOTO : `<button type="button" class="photo" data-photo="${esc(block.id)}" title="Show larger"><img src="/api/photos/${encodeURIComponent(block.id)}" alt="Photo" loading="lazy"></button>`))
    .join("");
  return `<pre data-scroll="tool-result-${esc(toolCallId)}">${esc(pretty(result.text || "(empty)"))}</pre>${photos}`;
}

function applyRow(row) {
  const known = state.rows.has(row.id);
  if (state.search.trim() && !known) {
    refreshRows().catch(() => {});
    return;
  }
  state.rows.set(row.id, row);
  renderList();
  if (state.detail?.id === row.id) {
    state.detail = { ...state.detail, ...row };
    updateView(document.getElementById("conversation-head"), headMarkup(state.detail));
  }
  if (!state.selected) select(row.id);
}

function applyEntries(conversationId, entries) {
  if (state.detail?.id !== conversationId) return;
  const fresh = entries.filter((entry) => !state.entryIds.has(entry.id));
  if (!fresh.length) return;
  state.detail.entries.push(...fresh);
  fresh.forEach((entry) => state.entryIds.add(entry.id));
  rerenderTranscript();
  followAdded(true);
}

function applyTurns(conversationId, turns, recordingIds) {
  if (state.detail?.id !== conversationId) return;
  state.detail.turns = turns;
  state.detail.recording_ids = recordingIds;
  rerenderTranscript();
}

function applyDraft(draft) {
  if (draft.ended) {
    state.drafts.delete(draft.draft_id);
    const wasSelected = state.selected === `${DRAFT_PREFIX}${draft.draft_id}`;
    renderList();
    if (wasSelected && draft.conversation_id) {
      state.selected = null;
      select(draft.conversation_id);
    } else if (wasSelected) {
      renderDraftOnly();
    } else {
      renderDraftInDetail();
    }
    return;
  }
  const isNew = !state.drafts.has(draft.draft_id);
  state.drafts.set(draft.draft_id, draft);
  if (isNew) renderList();
  if (state.selected === `${DRAFT_PREFIX}${draft.draft_id}`) renderDraftOnly();
  else renderDraftInDetail();
  if (!state.selected && !draft.conversation_id) select(`${DRAFT_PREFIX}${draft.draft_id}`);
}

function removeConversation(id) {
  if (!state.rows.delete(id)) return;
  if (state.selected === id) {
    state.selected = null;
    state.detail = null;
    history.replaceState(null, "", location.pathname);
    const next = sortedRows()[0]?.id;
    if (next) select(next);
    else updateView(detailRoot(), `<div class="empty">Select a conversation.</div>`);
  }
  renderList();
}

function applyClock(nowNs) {
  state.serverOffsetMs = nowNs / 1e6 - Date.now();
  const live = new Set([...state.rows.values()].filter(isLive).map((row) => row.id));
  if (live.size === state.live.size && [...live].every((id) => state.live.has(id))) return;
  state.live = live;
  renderList();
}

function rerenderTranscript() {
  const transcript = document.getElementById("transcript");
  if (!state.detail || !transcript) return;
  updateView(transcript, transcriptMarkup(state.detail));
  renderDraftInDetail();
}

function openStream() {
  if (state.stream || !("EventSource" in window)) return;
  const stream = new EventSource("/api/conversations/stream");
  state.stream = stream;
  const handle = (name, apply) =>
    stream.addEventListener(name, (event) => {
      const payload = JSON.parse(event.data);
      apply(payload);
    });
  handle("clock", (payload) => applyClock(payload.now_ns));
  handle("conversation", applyRow);
  handle("entries", (payload) => applyEntries(payload.conversation_id, payload.entries));
  handle("turns", (payload) => applyTurns(payload.conversation_id, payload.turns, payload.recording_ids));
  handle("draft", applyDraft);
  handle("deleted", (payload) => removeConversation(payload.conversation_id));
  stream.addEventListener("error", () => {
    if (stream.readyState !== EventSource.CLOSED) return;
    state.stream = null;
    setTimeout(() => {
      if (!document.hidden) resume();
    }, RECONNECT_MS);
  });
}

function closeStream() {
  state.stream?.close();
  state.stream = null;
  state.drafts.clear();
}

function resume() {
  openStream();
  reload().catch(() => {});
}

function idFromHash() {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch {
    return "";
  }
}

function pinnedToBottom() {
  return window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 120;
}

function followAdded(added) {
  if (!added) return;
  if (state.pinned) {
    requestAnimationFrame(() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" }));
  } else {
    document.getElementById("new-messages")?.removeAttribute("hidden");
  }
}

function hideNewMessages() {
  document.getElementById("new-messages")?.setAttribute("hidden", "");
}

function listRoot() {
  return document.getElementById("conversation-list");
}

function detailRoot() {
  return document.getElementById("conversation-detail");
}

on(pageRoot, "click", "#conversation-list button[data-id]", (_event, button) => select(button.dataset.id));

on(pageRoot, "click", "button[data-filter]", (_event, button) => {
  const key = button.dataset.filter;
  state.filters[key] = !state.filters[key];
  button.setAttribute("aria-pressed", String(state.filters[key]));
  rerenderTranscript();
});

on(pageRoot, "click", "button[data-context]", (_event, button) => {
  state.contextPanel = state.contextPanel === button.dataset.context ? null : button.dataset.context;
  pageRoot.querySelectorAll("button[data-context]").forEach((link) => link.setAttribute("aria-expanded", String(link.dataset.context === state.contextPanel)));
  updateView(document.getElementById("context-panel"), contextPanelMarkup(state.detail));
});

on(
  pageRoot,
  "error",
  ".photo img",
  (_event, image) => {
    state.missingPhotos.add(image.closest(".photo").dataset.photo);
    rerenderTranscript();
  },
  true,
);

on(pageRoot, "click", "[data-delete-conversation]", (_event, button) => {
  const id = button.dataset.deleteConversation;
  if (!window.confirm("Delete this conversation? Its photos and recordings go too.")) return;
  markBusy(detailRoot(), async () => {
    await sendJson("DELETE", `/api/conversations/${encodeURIComponent(id)}`);
    removeConversation(id);
  }).catch((error) => window.alert(error.message));
});

on(pageRoot, "click", "#new-messages", () => {
  window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
  hideNewMessages();
});

let searchTimer;
on(pageRoot, "input", "#conversation-search", (event) => {
  state.search = event.target.value;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => markBusy(listRoot(), refreshRows).catch(() => {}), SEARCH_DELAY_MS);
});

window.addEventListener(
  "scroll",
  () => {
    state.pinned = pinnedToBottom();
    if (state.pinned) hideNewMessages();
  },
  { passive: true },
);

document.addEventListener("visibilitychange", () => {
  if (document.hidden) closeStream();
  else resume();
});

startPage(start);
