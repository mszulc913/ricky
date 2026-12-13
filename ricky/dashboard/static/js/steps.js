import { esc } from "./core.js";
import { icon } from "./icons.js";

export function step(kind, key, label, detail, body, { entryId = "", extra = "" } = {}) {
  return `<div class="step" data-kind="${kind}"${entryId ? ` data-entry="${esc(entryId)}"` : ""}>
    <details data-key="${esc(key)}">
      <summary class="step-line">${icon(kind)}<span class="step-label">${esc(label)}</span><span class="step-detail">${esc(detail)}</span>${extra}</summary>
      ${body ? `<div class="step-body">${body}</div>` : ""}
    </details>
  </div>`;
}
