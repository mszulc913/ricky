import { esc, getJson, markBusy, on, pageRoot, pageTools, postJson, sendJson, showPageError, startPage, updateView } from "./core.js";

const REFRESH_MS = 10000;
const VIEWS = [
  ["table", "Table"],
  ["json", "JSON"],
  ["yaml", "YAML"],
];

const SAVED = "Saved. Restart Ricky to apply the change.";

const state = { sections: new Map(), section: "general", query: "", view: "table", editing: null, notice: "" };

async function refresh() {
  if (state.editing) return;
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
      ${noticeMarkup()}
      <div class="config-table">
        <table><thead><tr><th>Setting</th><th>Value</th><th>Type</th><th></th></tr></thead><tbody>
          ${options.map(optionRows).join("")}
        </tbody></table>
      </div>
    </div>
  </div>`;
}

function optionRows(option) {
  const key = `data-key="${esc(option.name.toLowerCase())}"`;
  const action = option.read_only_reason
    ? `<span class="muted" title="${esc(option.read_only_reason)}">Read-only</span>`
    : `<button type="button" class="action small" data-edit-option="${esc(option.path)}">Edit</button>`;
  const row = `<tr ${key}><td class="mono" title="${esc(option.description)}">${esc(option.name)}</td><td class="mono config-value ${esc(option.type)}">${esc(valueText(option.value))}</td><td class="muted">${esc(option.type)}</td><td class="num">${state.editing?.path === option.path ? "" : action}</td></tr>`;
  if (state.editing?.path !== option.path) return row;
  const error = state.editing.error ? `<div class="bad">${esc(state.editing.error)}</div>` : "";
  return `${row}<tr ${key} class="config-edit"><td colspan="4">
    <form class="edit-form" id="option-form">
      <p class="muted">${esc(option.description)}</p>
      ${valueField(option, state.editing.raw)}
      ${error}
      <div class="actions"><button type="submit" class="action small">Save</button><button type="button" class="action small" data-cancel>Cancel</button></div>
    </form>
  </td></tr>`;
}

function valueField(option, raw) {
  switch (option.input) {
    case "choice": {
      const empty = option.optional ? `<option value=""${raw === "" ? " selected" : ""}>(none)</option>` : "";
      const choices = option.choices.map((choice) => `<option value="${esc(JSON.stringify(choice))}"${raw === JSON.stringify(choice) ? " selected" : ""}>${esc(valueText(choice))}</option>`);
      return `<select id="option-value">${empty}${choices.join("")}</select>`;
    }
    case "number":
      return `<input id="option-value" type="number" step="any" value="${esc(raw)}">`;
    case "text":
      return `<input id="option-value" type="text" value="${esc(raw)}">`;
    default:
      return `<textarea id="option-value" rows="6" spellcheck="false">${esc(raw)}</textarea>`;
  }
}

function rawValue(option) {
  if (option.value === null) return "";
  switch (option.input) {
    case "choice":
      return JSON.stringify(option.value);
    case "number":
    case "text":
      return String(option.value);
    default:
      return JSON.stringify(option.value, null, 2);
  }
}

function parsedValue(option, raw) {
  if (option.optional && raw.trim() === "") return null;
  switch (option.input) {
    case "choice":
      return JSON.parse(raw);
    case "number": {
      const value = Number(raw);
      if (raw.trim() === "" || !Number.isFinite(value)) throw new Error("Give a number.");
      return value;
    }
    case "text":
      return raw;
    default:
      try {
        return JSON.parse(raw);
      } catch {
        throw new Error("The value is not valid JSON.");
      }
  }
}

function noticeMarkup() {
  if (!state.notice) return "";
  const restart = state.notice === SAVED ? '<button type="button" class="action small" id="restart-ricky">Restart Ricky</button>' : "";
  return `<div class="config-saved"><span>${esc(state.notice)}</span>${restart}</div>`;
}

function valueText(value) {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function findOption(path) {
  return [...state.sections.values()].flat().find((option) => option.path === path);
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
  state.editing = null;
  draw();
});

on(pageRoot, "click", "button[data-section]", (_event, button) => {
  state.section = button.dataset.section;
  state.query = "";
  state.editing = null;
  draw();
});

on(pageRoot, "click", "[data-edit-option]", (_event, button) => {
  const option = findOption(button.dataset.editOption);
  state.editing = { path: option.path, raw: rawValue(option), error: "" };
  draw();
  document.getElementById("option-value")?.focus();
});

on(pageRoot, "click", "[data-cancel]", () => {
  state.editing = null;
  draw();
});

on(pageRoot, "submit", "#option-form", (event) => {
  event.preventDefault();
  const editing = state.editing;
  const option = findOption(editing.path);
  editing.raw = document.getElementById("option-value").value;
  let value;
  try {
    value = parsedValue(option, editing.raw);
  } catch (error) {
    state.editing = { ...editing, error: error.message };
    draw();
    return;
  }
  markBusy(pageRoot, () => sendJson("PUT", `/api/config/${encodeURIComponent(option.path)}`, { value })).then(
    () => {
      state.editing = null;
      state.notice = SAVED;
      return refresh().catch(showPageError);
    },
    (error) => {
      state.editing = { ...editing, error: error.message };
      draw();
    },
  );
});

on(pageRoot, "click", "#restart-ricky", () => {
  markBusy(pageRoot, async () => {
    await postJson("/api/system/restart");
    state.notice = "Ricky is restarting.";
    draw();
  }).catch((error) => {
    state.notice = `Restart failed: ${error.message}`;
    draw();
  });
});

on(pageRoot, "input", "#config-search", (event) => {
  state.query = event.target.value;
  filterKeys();
});

startPage(refresh, { refreshMs: REFRESH_MS });
