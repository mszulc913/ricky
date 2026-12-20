const STATUS_MS = 10000;
const REFRESH_HIDE_DELAY_MS = 350;

export const pageRoot = document.getElementById("page");
export const pageTools = document.getElementById("page-tools");
const privacyToggle = document.getElementById("privacy-toggle");
const privacyError = document.getElementById("privacy-error");

let pendingRequests = 0;
let refreshTimer;
let renderPage = async () => {};

export function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export async function getJson(path) {
  showRefreshing(true);
  try {
    const response = await fetch(path, { headers: { Accept: "application/json" } });
    if (response.status === 401) {
      window.location.href = "/login";
      throw new Error("login required");
    }
    if (!response.ok) throw new Error(errorText(await response.text()));
    return await response.json();
  } finally {
    showRefreshing(false);
  }
}

export async function postJson(path, body = null) {
  await sendJson("POST", path, body);
}

export async function sendJson(method, path, body = null) {
  const response = await fetch(path, {
    method,
    headers: { "X-Dashboard": "1", ...(body === null ? {} : { "Content-Type": "application/json" }) },
    body: body === null ? null : JSON.stringify(body),
  });
  if (response.status === 401) {
    window.location.href = "/login";
    throw new Error("login required");
  }
  if (!response.ok) throw new Error(errorText(await response.text()));
}

export function latestOnly(load) {
  let sequence = 0;
  return async (...args) => {
    sequence += 1;
    const mine = sequence;
    const result = await load(...args);
    return mine === sequence ? result : undefined;
  };
}

export function updateView(root, html) {
  if (root._html === html) return false;
  root._html = html;
  const active = document.activeElement;
  const focused = active instanceof HTMLElement && active.id && root.contains(active) ? active : null;
  const details = new Map([...root.querySelectorAll("details[data-key]")].map((node) => [node.dataset.key, node.open]));
  const scrolls = new Map([...root.querySelectorAll("[data-scroll]")].map((node) => [node.dataset.scroll, node.scrollTop]));
  const rootScroll = root.scrollTop;
  root.innerHTML = html;
  root.scrollTop = rootScroll;
  root.querySelectorAll("[data-scroll]").forEach((node) => {
    if (scrolls.has(node.dataset.scroll)) node.scrollTop = scrolls.get(node.dataset.scroll);
  });
  root.querySelectorAll("details[data-key]").forEach((node) => {
    if (details.has(node.dataset.key)) node.toggleAttribute("open", details.get(node.dataset.key));
  });
  const node = focused ? document.getElementById(focused.id) : null;
  if (node && root.contains(node)) {
    node.focus({ preventScroll: true });
    if (typeof node.setSelectionRange === "function" && typeof focused.selectionStart === "number") {
      node.setSelectionRange(focused.selectionStart, focused.selectionEnd);
    }
  }
  return true;
}

export function on(root, type, selector, handler, options) {
  root.addEventListener(
    type,
    (event) => {
      const target = event.target instanceof Element ? event.target.closest(selector) : null;
      if (target && root.contains(target)) handler(event, target);
    },
    options,
  );
}

export async function markBusy(node, task) {
  const focused = node.contains(document.activeElement) ? document.activeElement : null;
  node._busyCount = (node._busyCount || 0) + 1;
  node.setAttribute("aria-busy", "true");
  node.inert = true;
  try {
    return await task();
  } finally {
    node._busyCount -= 1;
    if (node._busyCount === 0) {
      node.removeAttribute("aria-busy");
      node.inert = false;
      if (focused?.isConnected) focused.focus({ preventScroll: true });
    }
  }
}

export function poller(task, intervalMs) {
  let timer = null;
  let running = null;
  const run = async () => {
    clearTimeout(timer);
    timer = null;
    if (running) return running;
    running = task().catch(() => {});
    try {
      await running;
    } finally {
      running = null;
      if (!document.hidden) timer = setTimeout(run, intervalMs);
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(timer);
      timer = null;
    } else if (!timer && !running) {
      run();
    }
  });
  return { run };
}

export function startPage(render, { refreshMs = null } = {}) {
  renderPage = render;
  poller(checkStatus, STATUS_MS).run();
  render().catch(showPageError);
  if (refreshMs) setTimeout(() => poller(render, refreshMs).run(), refreshMs);
}

export function showPageError(error) {
  updateView(pageRoot, `<div class="panel"><div class="empty error">${esc(error.message)}</div></div>`);
}

export function setOnline(online) {
  document.querySelector(".status-card .dot")?.classList.toggle("off", !online);
  const text = document.querySelector(".status-card .status-text");
  if (text) text.textContent = online ? "Online" : "Offline";
}

function errorText(body) {
  try {
    return JSON.parse(body).error || body;
  } catch {
    return body;
  }
}

function showRefreshing(active) {
  const indicator = document.getElementById("refresh-state");
  if (!indicator) return;
  if (active) {
    pendingRequests += 1;
    clearTimeout(refreshTimer);
    indicator.hidden = false;
    return;
  }
  pendingRequests = Math.max(0, pendingRequests - 1);
  if (pendingRequests === 0) {
    refreshTimer = setTimeout(() => {
      if (pendingRequests === 0) indicator.hidden = true;
    }, REFRESH_HIDE_DELAY_MS);
  }
}

async function checkStatus() {
  try {
    const status = await getJson("/api/status");
    setOnline(status.online);
    showPrivacy(status.privacy);
  } catch {
    setOnline(false);
  }
}

function showPrivacy(privacy) {
  const on = privacy === "on";
  privacyToggle.hidden = false;
  privacyToggle.setAttribute("aria-pressed", String(on));
  privacyToggle.title = on ? "Ricky does not listen, see or speak. Click to turn privacy mode off." : "Turn privacy mode on";
}

privacyToggle.addEventListener("click", () => {
  const mode = privacyToggle.getAttribute("aria-pressed") === "true" ? "off" : "on";
  markBusy(privacyToggle, async () => {
    await postJson(`/api/privacy/${mode}`);
    privacyError.hidden = true;
    await checkStatus();
    await renderPage();
  }).catch((error) => {
    privacyError.textContent = error.message;
    privacyError.hidden = false;
  });
});
