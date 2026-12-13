import { esc } from "./core.js";
import { direction } from "./format.js";
import { step } from "./steps.js";

export function firstSpeaker(parts) {
  return parts.find((part) => part.kind === "utterance")?.attributes.speaker || null;
}

export function speakerName(id, speakerNames) {
  if (Object.hasOwn(speakerNames, id)) return speakerNames[id];
  const unknown = id.match(/^unknown-(\d+)$/);
  if (unknown) return `Unknown voice ${unknown[1]}`;
  return id.startsWith("unknown-") ? "New voice" : id;
}

export function spokenParts(parts) {
  return parts.filter((part) => part.kind === "utterance" || part.kind === "text");
}

export function noticeParts(parts) {
  return parts.filter((part) => part.kind === "system-notice" || part.kind === "system");
}

export function speechMarkup(text) {
  return esc(text).replace(/\[(?:[a-z]+=)?([a-z][a-z _-]*)\]\s*/gi, '<span class="emotion">$1</span>');
}

export function noticesMarkup(notices) {
  if (!notices.length) return "";
  const steps = notices.map((part) => {
    const text = part.text.trim();
    const at = part.attributes.at || "";
    const time = at.split(" ").pop();
    return step("notice", `notice-${at}-${text.slice(0, 40)}`, "System", speechMarkup(text), "", { extra: time ? `<time>${esc(time)}</time>` : "" });
  });
  return `<div class="notices">${steps.join("")}</div>`;
}

export function utteranceDetails(part, speakerNames) {
  const attributes = part.attributes;
  const [closest, score] = (attributes.closest || "").split(" ");
  return [
    closest ? `closest ${speakerName(closest, speakerNames)} ${score}` : null,
    attributes.from !== undefined ? `voice from ${direction(attributes.from)}` : null,
    attributes.you_face !== undefined && attributes.from !== undefined && attributes.you_face !== attributes.from ? `facing ${direction(attributes.you_face)}` : null,
  ].filter(Boolean);
}

export function partsMarkup(parts, { labelFirst = false, showDetails = true, speakerNames = {} } = {}) {
  const first = parts.find((part) => part.kind === "utterance");
  return parts.map((part) => messagePart(part, { labelled: part.kind === "utterance" && (labelFirst || part !== first), showDetails, speakerNames })).join("");
}

function messagePart(part, { labelled, showDetails, speakerNames }) {
  switch (part.kind) {
    case "utterance": {
      const speaker = part.attributes.speaker;
      const label = labelled && speaker ? `<div class="utterance-speaker">${esc(speakerName(speaker, speakerNames))}</div>` : "";
      const meta = showDetails ? utteranceDetails(part, speakerNames) : [];
      return `${label}<p>${esc(part.text)}</p>${meta.length ? `<div class="meta-line">${meta.map((detail) => `<span>${esc(detail)}</span>`).join("")}</div>` : ""}`;
    }
    default:
      return `<p>${esc(part.text)}</p>`;
  }
}
