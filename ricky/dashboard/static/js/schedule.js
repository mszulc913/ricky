import { esc, getJson, latestOnly, markBusy, on, pageRoot, sendJson, startPage, updateView } from "./core.js";
import { badge, duration, moment, shorten } from "./format.js";
import { icon } from "./icons.js";

const REFRESH_MS = 10000;
const RUN_STATES = {
  ok: { label: "OK", level: "good" },
  delivered: { label: "Delivered", level: "good" },
  failed: { label: "Failed", level: "bad" },
  interrupted: { label: "Interrupted", level: "warn" },
  running: { label: "Running", level: "info" },
};

const state = { job: "" };
const load = latestOnly((job) => Promise.all([getJson("/api/jobs"), getJson(`/api/jobs/history?job=${encodeURIComponent(job)}`)]));

async function refresh() {
  const loaded = await load(state.job);
  if (!loaded) return;
  const [data, history] = loaded;
  const options = history.filters
    .map((job) => `<option value="${esc(job.job)}"${job.job === state.job ? " selected" : ""}>${esc(jobLabel(job))}${job.kind === "system" ? "" : `: ${esc(shorten(job.text, 40))}`}</option>`)
    .join("");
  updateView(
    pageRoot,
    `<section class="panel">
      <div class="panel-head"><h2>System jobs</h2></div>
      <div class="entry-list">
        ${history.error ? `<div class="empty">Last runs could not be read: ${esc(history.error)}</div>` : ""}
        ${history.system_jobs
          .map(
            (job) => `<article class="entry"><div class="entry-head"><span class="entry-topic">${esc(job.name)}</span><span class="entry-meta">${job.last_run ? runStatus(job.last_run) : ""}</span></div><p>${esc(job.description)}</p><div class="entry-foot"><span title="${esc(`cron ${job.schedule}`)}">Next ${esc(job.next_run_at ? moment(job.next_run_at) : "now")}</span><span>${job.last_run ? `Last ${esc(moment(job.last_run.started))}` : "Never ran"}</span></div></article>`,
          )
          .join("") || '<div class="empty">No system jobs.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-head"><h2 title="${esc(data.path)}">Jobs</h2><span class="muted">${data.jobs.length}</span></div>
      <div class="entry-list">
        ${data.error
          ? `<div class="empty">Jobs could not be read: ${esc(data.error)}</div>`
          : data.jobs
              .map(
                (job) => `<article class="entry"><div class="entry-head"><span class="entry-topic plain">${esc(job.text)}</span><span class="actions">${job.kind === "reminder" ? "" : badge(job.kind, "info")}<button type="button" class="action small danger" data-delete-job="${job.id}">Delete</button></span></div><div class="entry-foot"><span title="${esc(job.cron ? `cron ${job.cron}` : `at ${moment(job.at)}`)}">Next ${esc(job.next_run_at ? moment(job.next_run_at) : "never")}</span><span>${job.last_fired ? `Last ${esc(moment(job.last_fired))}` : "Never ran"}</span></div></article>`,
              )
              .join("") || '<div class="empty">No scheduled jobs.</div>'}
      </div>
    </section>
    <section class="panel">
      <div class="panel-head"><h2 title="${esc(history.path)}">Run history</h2><select id="job-filter" aria-label="Job"><option value="">All jobs</option>${options}</select></div>
      ${history.error
        ? `<div class="empty">Run history could not be read: ${esc(history.error)}</div>`
        : `<table><thead><tr><th>Started</th><th>Job</th><th>Status</th><th class="num">Took</th><th></th></tr></thead>
            <tbody>${history.runs.map(runRow).join("") || '<tr><td colspan="5" class="empty">No runs yet.</td></tr>'}</tbody>
          </table>`}
    </section>`,
  );
}

function jobLabel(entry) {
  return entry.kind === "system" ? entry.job : `#${entry.job} ${entry.kind}`;
}

function runStatus(run) {
  const state = RUN_STATES[run.status] || { label: run.status, level: "" };
  return `<span class="status"><i class="${state.level}"></i>${esc(state.label)}</span>`;
}

function runRow(run) {
  const took = run.finished ? new Date(run.finished) - new Date(run.started) : null;
  const conversation = run.session_id
    ? `<a class="icon-action" href="/conversations#${encodeURIComponent(run.session_id)}" title="Open the conversation" aria-label="Open the conversation">${icon("open")}</a>`
    : "";
  return `<tr>
    <td class="nowrap muted">${esc(moment(run.started))}</td>
    <td>${esc(shorten(run.text, 80))}${run.error ? `<div class="bad">${esc(run.error)}</div>` : ""}</td>
    <td>${runStatus(run)}</td>
    <td class="num nowrap">${took ? esc(duration(took)) : ""}</td>
    <td class="num">${conversation}</td>
  </tr>`;
}

on(pageRoot, "click", "[data-delete-job]", (_event, button) => {
  if (!window.confirm("Delete this job? Ricky will not run it.")) return;
  markBusy(pageRoot, async () => {
    await sendJson("DELETE", `/api/jobs/${button.dataset.deleteJob}`);
    await refresh();
  }).catch((error) => window.alert(error.message));
});

on(pageRoot, "change", "#job-filter", (event) => {
  state.job = event.target.value;
  markBusy(pageRoot, refresh).catch(() => {});
});

startPage(refresh, { refreshMs: REFRESH_MS });
