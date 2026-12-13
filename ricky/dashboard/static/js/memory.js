import { esc, getJson, on, pageRoot, startPage, updateView } from "./core.js";
import { badge, moment } from "./format.js";

const REFRESH_MS = 10000;

const state = { query: "", expanded: new Set() };

async function refresh() {
  const data = await getJson("/api/memory");
  updateView(
    pageRoot,
    `<section class="panel">
      <div class="panel-head"><h2>Pinned</h2><span class="muted"${data.pinned_modified_at ? ` title="Saved ${esc(moment(data.pinned_modified_at))}"` : ""}>${Math.ceil((data.pinned || "").length / 4)} tokens</span></div>
      ${data.pinned ? `<pre class="memory-pinned" data-scroll="pinned">${esc(data.pinned)}</pre>` : '<div class="empty">Nothing pinned yet.</div>'}
    </section>
    <section class="panel">
      <div class="panel-head"><h2 title="${esc(data.notes_path)}">Notes</h2><span class="muted">${data.notes.length}</span></div>
      <div class="entry-list">
        ${data.error
          ? `<div class="empty">Notes could not be read: ${esc(data.error)}</div>`
          : data.notes
              .map(
                (note) => `<article class="entry entry-row expanded" title="Note ${esc(note.id)}"><div class="entry-head"><span class="entry-topic plain">${esc(note.text)}</span><span class="entry-meta nowrap">${note.due ? badge(`Due ${note.due}`, "warn") : ""}${note.expires ? ` <span class="muted">until ${esc(note.expires)}</span>` : ""}</span></div></article>`,
              )
              .join("") || '<div class="empty">No notes yet.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-head"><h2 title="${esc(data.topics_path)}">Topics</h2><span class="muted">${data.topics.length}</span></div>
      <div class="memory-search"><label class="search"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg><input id="memory-search" type="search" value="${esc(state.query)}" placeholder="Search topics"></label></div>
      <div class="entry-list">
        ${data.topics
          .map((topic) => {
            const open = state.expanded.has(topic.topic);
            return `<article class="entry entry-row topic-row${open ? " expanded" : ""}" data-topic="${esc(topic.topic)}" data-search="${esc(`${topic.topic} ${topic.content}`.toLowerCase())}"><div class="entry-head"><span class="entry-topic">${esc(topic.topic)}</span><span class="entry-meta">${esc(moment(topic.modified_at))}</span></div><p>${esc(topic.content)}</p><div class="entry-foot"><button type="button" class="entry-toggle">${open ? "Show less" : "Show all"}</button></div></article>`;
          })
          .join("") || '<div class="empty">No topics yet.</div>'}
      </div>
    </section>`,
  );
  filterTopics();
}

function filterTopics() {
  const needle = state.query.toLowerCase();
  pageRoot.querySelectorAll(".topic-row").forEach((topic) => {
    topic.classList.toggle("hidden", Boolean(needle) && !topic.dataset.search.includes(needle));
  });
}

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
