import { esc, getJson, on, pageRoot, pageTools, startPage, updateView } from "./core.js";

const REFRESH_MS = 10000;
const VIEWS = [
  ["table", "Table"],
  ["json", "JSON"],
  ["yaml", "YAML"],
];

const state = { sections: new Map(), section: "general", query: "", view: "table" };

async function refresh() {
  const data = await getJson("/api/config");
  const sections = new Map();
  data.options.forEach((option) => {
    const name = option.section || "general";
    if (!sections.has(name)) sections.set(name, []);
    sections.get(name).push(option);
  });
  state.sections = sections;
  if (!sections.has(state.section)) state.section = sections.keys().next().value || "general";
  draw();
}

function draw() {
  updateView(
    pageTools,
    `<div class="range" role="group" aria-label="View">${VIEWS.map(([view, label]) => `<button type="button" data-view="${view}" aria-pressed="${view === state.view}">${label}</button>`).join("")}</div>`,
  );
  updateView(pageRoot, state.view === "table" ? tableView() : rawView());
  filterKeys();
}

function tableView() {
  const options = state.sections.get(state.section) || [];
  return `<div class="two-col config-layout">
    <div class="list-pane">
      <div class="item-list" id="config-sections" data-scroll="config-sections">
        ${[...state.sections]
          .map(([name, items]) => `<button class="list-item" data-section="${esc(name)}" aria-selected="${name === state.section}"><strong>${esc(name)}</strong><small>${items.length}</small></button>`)
          .join("")}
      </div>
    </div>
    <div class="detail">
      <div class="config-head">
        <h2>${esc(state.section)}</h2>
        <label class="search"><input id="config-search" type="search" value="${esc(state.query)}" placeholder="Filter keys"></label>
      </div>
      <div class="config-table">
        <table><thead><tr><th>Setting</th><th>Value</th><th>Type</th></tr></thead><tbody>
          ${options
            .map((option) => `<tr data-key="${esc(option.name.toLowerCase())}"><td class="mono" title="${esc(option.description)}">${esc(option.name)}</td><td class="mono config-value ${esc(option.type)}">${esc(typeof option.value === "string" ? option.value : JSON.stringify(option.value))}</td><td class="muted">${esc(option.type)}</td></tr>`)
            .join("")}
        </tbody></table>
      </div>
    </div>
  </div>`;
}

function rawView() {
  const tree = Object.fromEntries([...state.sections].map(([name, options]) => [name, Object.fromEntries(options.map((option) => [option.name, option.value]))]));
  const text =
    state.view === "json"
      ? JSON.stringify(tree, null, 2)
      : Object.entries(tree)
          .map(([name, options]) => [`${name}:`, ...Object.entries(options).map(([key, value]) => `  ${key}: ${yamlScalar(value)}`)].join("\n"))
          .join("\n");
  return `<section class="panel">
    <div class="panel-head"><h2>Settings</h2><span class="muted">Secrets are hidden</span></div>
    <div class="panel-body"><pre>${esc(text)}</pre></div>
  </section>`;
}

function yamlScalar(value) {
  if (value === null) return "null";
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

function filterKeys() {
  const needle = state.query.toLowerCase();
  pageRoot.querySelectorAll(".config-table tbody tr").forEach((row) => {
    row.classList.toggle("hidden", Boolean(needle) && !row.dataset.key.includes(needle));
  });
}

on(pageTools, "click", "button[data-view]", (_event, button) => {
  state.view = button.dataset.view;
  draw();
});

on(pageRoot, "click", "button[data-section]", (_event, button) => {
  state.section = button.dataset.section;
  state.query = "";
  draw();
});

on(pageRoot, "input", "#config-search", (event) => {
  state.query = event.target.value;
  filterKeys();
});

startPage(refresh, { refreshMs: REFRESH_MS });
