import { esc, on } from "./core.js";
import { icon } from "./icons.js";

const player = new Audio();
let playing = null;

export function playButton(recordingId) {
  const active = playing === recordingId;
  const label = active ? "Stop" : "Play";
  return `<button type="button" class="icon-action" data-recording-id="${esc(recordingId)}" aria-pressed="${active}" title="${label}" aria-label="${label}">${icon(active ? "stop" : "play")}</button>`;
}

export function recordingLinks(recordingId) {
  return `${playButton(recordingId)}<a class="icon-action" href="/recordings#${encodeURIComponent(recordingId)}" title="Open the recording" aria-label="Open the recording">${icon("open")}</a>`;
}

export function togglePlayback(recordingId) {
  if (playing === recordingId && !player.paused) {
    player.pause();
    playing = null;
  } else {
    player.src = `/api/heard/${encodeURIComponent(recordingId)}/audio`;
    player.play().catch(() => {
      if (playing !== recordingId) return;
      playing = null;
      markPlaying();
    });
    playing = recordingId;
  }
  markPlaying();
}

function markPlaying() {
  document.querySelectorAll("[data-recording-id]").forEach((button) => {
    button.outerHTML = playButton(button.dataset.recordingId);
  });
}

player.addEventListener("ended", () => {
  playing = null;
  markPlaying();
});

on(document, "click", "[data-recording-id]", (_event, button) => togglePlayback(button.dataset.recordingId));
on(document, "click", "[data-photo]", (_event, photo) => photo.classList.toggle("open"));
