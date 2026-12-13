import { esc } from "./core.js";

export function num(value, digits = 0) {
  if (value === null || value === undefined) return "n/a";
  const number = Number(value);
  return digits ? number.toFixed(digits) : String(Math.round(number));
}

export function compact(value) {
  const number = Number(value || 0);
  if (number < 1000) return String(Math.round(number));
  if (number < 10000) return `${(number / 1000).toFixed(1)}k`;
  return `${Math.round(number / 1000)}k`;
}

export function bytes(value) {
  if (!value) return "n/a";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

export function percent(value) {
  return value === null || value === undefined ? "n/a" : `${Number(value).toFixed(1)}%`;
}

export function cost(value) {
  return `$${Number(value || 0).toFixed(4)}`;
}

export function duration(milliseconds) {
  if (milliseconds === null || milliseconds === undefined) return "n/a";
  const value = Number(milliseconds);
  if (value < 1000) return `${Math.round(value)} ms`;
  if (value < 60_000) return `${(value / 1000).toFixed(value < 10_000 ? 2 : 1)} s`;
  if (value < 3_600_000) return `${Math.round(value / 60_000)} min`;
  if (value < 172_800_000) return `${(value / 3_600_000).toFixed(1)} h`;
  return `${(value / 86_400_000).toFixed(1)} d`;
}

export function durationTick(milliseconds) {
  if (!milliseconds) return "0";
  return milliseconds < 1000 ? `${Math.round(milliseconds)} ms` : `${Number((milliseconds / 1000).toFixed(1))} s`;
}

export function plural(count, one, many) {
  return `${num(count)} ${Number(count) === 1 ? one : many}`;
}

export function direction(degrees) {
  const angle = Number(degrees);
  if (angle === 0) return "front";
  if (Math.abs(angle) === 180) return "behind";
  return `${Math.abs(angle)}° ${angle > 0 ? "left" : "right"}`;
}

export function fromNs(value) {
  return value === null || value === undefined ? null : value / 1e6;
}

export function fromSeconds(value) {
  return value === null || value === undefined ? null : value * 1000;
}

export function clock(value) {
  if (value === null || value === undefined || value === "") return "n/a";
  return new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });
}

export function timeOfDay(value) {
  if (value === null || value === undefined || value === "") return "";
  return new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
}

export function moment(value) {
  if (value === null || value === undefined || value === "") return "n/a";
  const when = new Date(value);
  const time = timeOfDay(when);
  if (when.toDateString() === new Date().toDateString()) return `today ${time}`;
  return `${when.toLocaleDateString([], { month: "short", day: "numeric" })} ${time}`;
}

export function day(value) {
  if (value === null || value === undefined || value === "") return "n/a";
  const when = new Date(value);
  if (when.toDateString() === new Date().toDateString()) return "today";
  return when.toLocaleDateString([], { month: "short", day: "numeric" });
}

export function figure(text) {
  const parts = String(text).split(" ");
  if (parts.length < 2) return `<strong>${esc(text)}</strong>`;
  const unit = parts.pop();
  return `<strong>${esc(parts.join(" "))}<span class="unit">${esc(unit)}</span></strong>`;
}

export function shorten(text, max) {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function levelBelow(value, good, warn) {
  if (value === null || value === undefined) return "";
  return value <= good ? "good" : value <= warn ? "warn" : "bad";
}

export function levelAbove(value, good, warn) {
  if (value === null || value === undefined) return "";
  return value >= good ? "good" : value >= warn ? "warn" : "bad";
}

export function badge(text, level = "") {
  return `<span class="badge ${level}">${esc(text)}</span>`;
}

export function tipMarkup(value, label = "") {
  return `<strong>${esc(value)}</strong>${label ? `<span>${esc(label)}</span>` : ""}`;
}
