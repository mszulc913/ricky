import { esc, getJson, latestOnly, markBusy, on, pageRoot, showPageError, startPage, updateView } from "./core.js";
import { moment, plural } from "./format.js";

const state = { path: pathFromHash(), listing: null, search: null };
const loadListing = latestOnly((path) => getJson(`/api/files?path=${encodeURIComponent(path)}`));
const loadSearch = latestOnly((pattern, path) => getJson(`/api/files/search?pattern=${encodeURIComponent(pattern)}&path=${encodeURIComponent(path)}`));

async function refresh() {
  if (!document.getElementById("file-view")) {
    updateView(
      pageRoot,
      `<section class="panel">
        <div class="panel-head file-head">
          <h2 class="breadcrumb" id="file-path"></h2>
          <form id="file-search"><label class="search"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg><input id="file-pattern" type="search" title="A regular expression; case does not matter"></label></form>
        </div>
        <div id="file-view"><div class="loading"><span class="spinner"></span>loading</div></div>
      </section>`,
    );
  }
  const listing = await loadListing(state.path);
  if (!listing) return;
  state.listing = listing;
  updateView(document.getElementById("file-path"), breadcrumb(listing.path));
  document.getElementById("file-pattern").placeholder = listing.path === "/" ? "Search all files" : `Search in ${listing.path.split("/").at(-1)}`;
  if (state.search) await showSearch();
  else updateView(document.getElementById("file-view"), listingMarkup(listing));
}

function breadcrumb(path) {
  const parts = path.split("/").filter(Boolean);
  const links = parts.map((part, index) => `<a href="#/${esc(parts.slice(0, index + 1).join("/"))}">${esc(part)}</a>`);
  return `<a href="#/">/</a>${links.join('<span class="separator">/</span>')}`;
}

function listingMarkup(listing) {
  const note = listing.description ? `<p class="mount-note">${esc(listing.description)}</p>` : "";
  const up = listing.path === "/" ? "" : `<a class="file-row" href="#${esc(parentOf(listing.path))}"><span class="file-name mono">..</span></a>`;
  const rows = listing.entries.map((entry) => entryMarkup(entry, listing.opened)).join("");
  return `${note}<div class="file-list">${up}${rows || '<div class="empty">This directory is empty.</div>'}</div>`;
}

function entryMarkup(entry, opened) {
  const open = opened?.path === entry.path;
  const size = entry.is_dir ? plural(entry.file_count, "file", "files") : entry.lines === null ? "" : plural(entry.lines, "line", "lines");
  const target = open ? parentOf(entry.path) : entry.path;
  const row = `<a class="file-row${open ? " open" : ""}" href="#${esc(target)}" title="${esc(entry.description || "")}">
    <span class="file-name mono">${esc(entry.name)}${entry.is_dir ? "/" : ""}</span>
    <span class="file-size">${esc(size)}</span>
    <span class="file-time">${entry.modified ? esc(moment(entry.modified)) : ""}</span>
    <span class="file-summary">${esc(entry.summary || "")}</span>
  </a>`;
  if (!open) return row;
  const note = entry.description ? `<p class="mount-note">${esc(entry.description)}</p>` : "";
  return `${row}<div class="file-open">${note}<pre data-scroll="file-text">${esc(opened.text) || '<span class="muted">(empty)</span>'}</pre></div>`;
}

async function showSearch() {
  const view = document.getElementById("file-view");
  const found = await markBusy(view, () => loadSearch(state.search, state.listing.path)).catch((error) => ({ error: error.message }));
  if (!found) return;
  if (found.error) {
    updateView(view, `<div class="empty error">${esc(found.error)}</div>`);
    return;
  }
  const hits = found.files.reduce((total, file) => total + file.hit_count, 0);
  const stopped = found.stopped_at ? `<p class="mount-note">The search ran out of time at ${esc(found.stopped_at)}.</p>` : "";
  const files = found.files
    .map(
      (file) => `<div class="search-file">
        <a class="mono" href="#${esc(file.path)}">${esc(file.path)}</a>
        ${file.hits.map((hit) => `<div class="search-hit"><span class="muted">${hit.line}</span><span>${highlighted(hit)}</span></div>`).join("")}
        ${file.hit_count > file.hits.length ? `<div class="search-hit muted">${esc(plural(file.hit_count, "line", "lines"))} match; the first ${file.hits.length} are shown.</div>` : ""}
      </div>`,
    )
    .join("");
  updateView(view, `<p class="mount-note">${esc(plural(hits, "line", "lines"))} in ${esc(plural(found.files.length, "file", "files"))} match <span class="mono">${esc(state.search)}</span>.</p>${stopped}${files}`);
}

function highlighted(hit) {
  const characters = Array.from(hit.text);
  const part = (start, end) => esc(characters.slice(start, end).join(""));
  return `${part(0, hit.start)}<mark>${part(hit.start, hit.end)}</mark>${part(hit.end)}`;
}

function parentOf(path) {
  const parent = path.slice(0, path.lastIndexOf("/"));
  return parent || "/";
}

function pathFromHash() {
  try {
    return decodeURIComponent(location.hash.slice(1)) || "/";
  } catch {
    return "/";
  }
}

on(pageRoot, "submit", "#file-search", (event) => {
  event.preventDefault();
  state.search = document.getElementById("file-pattern").value.trim() || null;
  markBusy(pageRoot, refresh).catch(showPageError);
});

on(pageRoot, "input", "#file-pattern", (event) => {
  if (event.target.value || !state.search) return;
  state.search = null;
  updateView(document.getElementById("file-view"), listingMarkup(state.listing));
});

window.addEventListener("hashchange", () => {
  state.path = pathFromHash();
  state.search = null;
  const pattern = document.getElementById("file-pattern");
  if (pattern) pattern.value = "";
  markBusy(pageRoot, refresh).catch(showPageError);
});

startPage(refresh);
