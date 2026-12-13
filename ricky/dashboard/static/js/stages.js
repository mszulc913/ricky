const css = getComputedStyle(document.documentElement);
const color = (name) => css.getPropertyValue(name).trim();

export const STAGES = {
  speech_to_text: { label: "Speech-to-text", color: color("--blue") },
  speaker_embedding: { label: "Voiceprint", color: color("--orange") },
  chat: { label: "LLM", color: color("--yellow") },
  execute_tool: { label: "Tools", color: color("--muted") },
  text_to_speech: { label: "Text-to-speech", color: color("--purple") },
};

export const COLORS = {
  wait: color("--aqua"),
  wake: color("--green"),
  falseWake: color("--red"),
  threshold: "rgba(235,219,178,0.35)",
  other: "rgba(235,219,178,0.12)",
};

export function stageLabel(stage) {
  return STAGES[stage]?.label || stage;
}
