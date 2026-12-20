import { esc, getJson, markBusy, on, pageRoot, sendJson, showPageError, startPage, updateView } from "./core.js";
import { badge, moment } from "./format.js";

const REFRESH_MS = 10000;

const state = { query: "", expanded: new Set(), data: null, editing: null };

async function refresh() {
  if (state.editing) return;
  state.data = await getJson("/api/memory");
  draw();
}

function draw() {
  updateView(pageRoot, pinnedPanel(state.data) + notesPanel(state.data) + topicsPanel(state.data));
  filterTopics();
}

function pinnedPanel(data) {
  const editing = state.editing?.kind === "pinned";
  const tokens = `<span class="muted"${data.pinned_modified_at ? ` title="Saved ${esc(moment(data.pinned_modified_at))}"` : ""}>${Math.ceil((data.pinned || "").length / 4)} tokens</span>`;
  const tools = state.editing ? "" : '<button type="button" class="action small" data-edit="pinned">Edit</button>';
  const body = editing
    ? editForm(`<textarea id="edit-text" data-field="text" rows="12">${esc(state.editing.values.text)}</textarea>`)
    : data.pinned
      ? `<pre class="memory-pinned" data-scroll="pinned">${esc(data.pinned)}</pre>`
      : '<div class="empty">Nothing pinned yet.</div>';
  return `<section class="panel"><div class="panel-head"><h2>Pinned</h2>${tokens}${tools}</div>${body}</section>`;
}

function notesPanel(data) {
  const adding = state.editing?.kind === "note" && state.editing.id === null;
  const rows = data.error
    ? `<div class="empty">Notes could not be read: ${esc(data.error)}</div>`
    : data.notes.map(noteRow).join("") || (adding ? "" : '<div class="empty">No notes yet.</div>');
  return `<section class="panel">
    <div class="panel-head"><h2 title="${esc(data.notes_path)}">Notes</h2><span class="muted">${data.notes.length}</span>${state.editing ? "" : '<button type="button" class="action small" data-edit="new-note">New note</button>'}</div>
    <div class="entry-list">${adding ? `<article class="entry">${noteForm()}</article>` : ""}${rows}</div>
  </section>`;
}

function noteRow(note) {
  if (state.editing?.kind === "note" && state.editing.id === note.id) return `<article class="entry">${noteForm()}</article>`;
  return `<article class="entry entry-row expanded" title="Note ${esc(note.id)}">
    <div class="entry-head"><span class="entry-topic plain">${esc(note.text)}</span><span class="entry-meta nowrap">${note.due ? badge(`Due ${note.due}`, "warn") : ""}${note.expires ? ` <span class="muted">until ${esc(note.expires)}</span>` : ""}</span></div>
    ${state.editing ? "" : `<div class="entry-foot"><span></span><span class="actions"><button type="button" class="action small" data-edit-note="${note.id}">Edit</button><button type="button" class="action small" data-complete-note="${note.id}">Done</button></span></div>`}
  </article>`;
}

function noteForm() {
  const { text, due, expires } = state.editing.values;
  return editForm(`<input id="edit-text" data-field="text" type="text" value="${esc(text)}" placeholder="One line" required>
    <div class="form-row">
      <label>Due <input id="edit-due" data-field="due" type="date" value="${esc(due)}"></label>
      <label>Until <input id="edit-expires" data-field="expires" type="date" value="${esc(expires)}"></label>
    </div>`);
}

function topicsPanel(data) {
  const adding = state.editing?.kind === "topic" && state.editing.topic === null;
  const form = adding
    ? `<article class="entry">${editForm(`<input id="edit-topic" data-field="topic" type="text" value="${esc(state.editing.values.topic)}" placeholder="name, such as shopping-list" required>
        <textarea id="edit-text" data-field="text" rows="8" placeholder="The first line sums up the topic.">${esc(state.editing.values.text)}</textarea>`)}</article>`
    : "";
  return `<section class="panel">
    <div class="panel-head"><h2 title="${esc(data.topics_path)}">Topics</h2><span class="muted">${data.topics.length}</span>${state.editing ? "" : '<button type="button" class="action small" data-edit="new-topic">New topic</button>'}</div>
    <div class="memory-search"><label class="search"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg><input id="memory-search" type="search" value="${esc(state.query)}" placeholder="Search topics"></label></div>
    <div class="entry-list">${form}${data.topics.map(topicRow).join("") || (adding ? "" : '<div class="empty">No topics yet.</div>')}</div>
  </section>`;
}

function topicRow(topic) {
  const search = `data-topic="${esc(topic.topic)}" data-search="${esc(`${topic.topic} ${topic.content}`.toLowerCase())}"`;
  if (state.editing?.kind === "topic" && state.editing.topic === topic.topic) {
    return `<article class="entry topic-row expanded" ${search}><div class="entry-head"><span class="entry-topic">${esc(topic.topic)}</span></div>${editForm(`<textarea id="edit-text" data-field="text" rows="12">${esc(state.editing.values.text)}</textarea>`)}</article>`;
  }
  const open = state.expanded.has(topic.topic);
  return `<article class="entry entry-row topic-row${open ? " expanded" : ""}" ${search}>
    <div class="entry-head"><span class="entry-topic">${esc(topic.topic)}</span><span class="entry-meta">${esc(moment(topic.modified_at))}</span></div>
    <p>${esc(topic.content)}</p>
    <div class="entry-foot"><button type="button" class="entry-toggle">${open ? "Show less" : "Show all"}</button>${state.editing ? "" : `<span class="actions"><button type="button" class="action small" data-edit-topic="${esc(topic.topic)}">Edit</button><button type="button" class="action small danger" data-delete-topic="${esc(topic.topic)}">Delete</button></span>`}</div>
  </article>`;
}

function editForm(fields) {
  const error = state.editing.error ? `<div class="bad">${esc(state.editing.error)}</div>` : "";
  return `<form class="edit-form" id="edit-form">${fields}${error}<div class="actions"><button type="submit" class="action small">Save</button><button type="button" class="action small" data-cancel>Cancel</button></div></form>`;
}

function startEditing(editing) {
  state.editing = { error: "", ...editing };
  draw();
  document.getElementById(editing.kind === "topic" && editing.topic === null ? "edit-topic" : "edit-text")?.focus();
}

function formValues() {
  return Object.fromEntries([...pageRoot.querySelectorAll("#edit-form [data-field]")].map((field) => [field.dataset.field, field.value]));
}

function saveRequest(editing, values) {
  switch (editing.kind) {
    case "pinned":
      return ["PUT", "/api/memory/pinned", { previous: editing.previous, text: values.text }];
    case "note": {
      const fields = { text: values.text, due: values.due || null, expires: values.expires || null };
      return editing.id === null ? ["POST", "/api/memory/notes", fields] : ["PUT", `/api/memory/notes/${editing.id}`, fields];
    }
    case "topic":
      return editing.topic === null
        ? ["POST", "/api/memory/topics", { topic: values.topic, text: values.text }]
        : ["PUT", `/api/memory/topics/${encodeURIComponent(editing.topic)}`, { previous: editing.previous, text: values.text }];
  }
}

async function change(method, path, body = null) {
  await markBusy(pageRoot, () => sendJson(method, path, body));
  state.editing = null;
  refresh().catch(showPageError);
}

function filterTopics() {
  const needle = state.query.toLowerCase();
  pageRoot.querySelectorAll(".topic-row").forEach((topic) => {
    topic.classList.toggle("hidden", Boolean(needle) && !topic.dataset.search.includes(needle));
  });
}

on(pageRoot, "click", "[data-edit]", (_event, button) => {
  switch (button.dataset.edit) {
    case "pinned":
      startEditing({ kind: "pinned", previous: state.data.pinned, values: { text: state.data.pinned } });
      break;
    case "new-note":
      startEditing({ kind: "note", id: null, values: { text: "", due: "", expires: "" } });
      break;
    case "new-topic":
      startEditing({ kind: "topic", topic: null, values: { topic: "", text: "" } });
      break;
  }
});

on(pageRoot, "click", "[data-edit-note]", (_event, button) => {
  const note = state.data.notes.find((item) => String(item.id) === button.dataset.editNote);
  startEditing({ kind: "note", id: note.id, values: { text: note.text, due: note.due || "", expires: note.expires || "" } });
});

on(pageRoot, "click", "[data-edit-topic]", (_event, button) => {
  const topic = state.data.topics.find((item) => item.topic === button.dataset.editTopic);
  startEditing({ kind: "topic", topic: topic.topic, previous: topic.content, values: { text: topic.content } });
});

on(pageRoot, "click", "[data-cancel]", () => {
  state.editing = null;
  draw();
});

on(pageRoot, "submit", "#edit-form", (event) => {
  event.preventDefault();
  const editing = state.editing;
  editing.values = formValues();
  const [method, path, body] = saveRequest(editing, editing.values);
  change(method, path, body).catch((error) => {
    state.editing = { ...editing, error: error.message };
    draw();
  });
});

on(pageRoot, "click", "[data-complete-note]", (_event, button) => {
  const note = state.data.notes.find((item) => String(item.id) === button.dataset.completeNote);
  if (!window.confirm(`Mark this note done? Ricky forgets it.\n\n${note.text}`)) return;
  change("DELETE", `/api/memory/notes/${note.id}`).catch((error) => window.alert(error.message));
});

on(pageRoot, "click", "[data-delete-topic]", (_event, button) => {
  const topic = button.dataset.deleteTopic;
  if (!window.confirm(`Delete the topic ${topic}? Ricky forgets what it holds.`)) return;
  change("DELETE", `/api/memory/topics/${encodeURIComponent(topic)}`).catch((error) => window.alert(error.message));
});

on(pageRoot, "input", "#memory-search", (event) => {
  state.query = event.target.value;
  filterTopics();
});

on(pageRoot, "click", ".entry-toggle", (_event, button) => {
  const row = button.closest(".topic-row");
  const expanded = row.classList.toggle("expanded");
  if (expanded) state.expanded.add(row.dataset.topic);
  else state.expanded.delete(row.dataset.topic);
  button.textContent = expanded ? "Show less" : "Show all";
});

startPage(refresh, { refreshMs: REFRESH_MS });
