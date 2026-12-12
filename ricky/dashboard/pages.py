from dataclasses import dataclass
from html import escape

from ricky.config.root import Config

LEVEL_FILTERS = (("all", "all"), ("warn", "warn+"), ("error", "errors"))
_LEVEL_BUTTONS = "".join(
    f'<button type="button" data-levels="{value}" '
    f'aria-pressed="{str(value == "all").lower()}">{label}</button>'
    for value, label in LEVEL_FILTERS
)
_LOADING = '<div class="loading"><span class="spinner"></span>loading</div>'


@dataclass(frozen=True)
class Page:
    name: str
    title: str
    subtitle: str
    icon: str
    body: str
    refresh_ms: int | None = 10_000


PAGES = (
    Page(
        name="vitals",
        title="Vitals",
        subtitle="How fast I hear you, think, and answer.",
        icon='<path d="M3 12h4l3-7 4 14 3-7h4"/>',
        body=f'<div id="vitals" class="content-stack">{_LOADING}</div>',
    ),
    Page(
        name="conversations",
        title="Conversations",
        subtitle="Everything I heard and said, straight from my disk.",
        icon='<path d="M4 5h16v11H9l-5 4z"/>',
        body=(
            '<div class="two-col">'
            '<div class="list-pane">'
            '<div class="list-head">'
            '<label class="search">'
            '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" '
            'stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="6"/>'
            '<path d="M20 20l-4.5-4.5"/></svg>'
            '<input id="session-search" type="search" '
            'placeholder="Search text, tools or ids"></label></div>'
            f'<div class="session-list" id="session-list">{_LOADING}</div>'
            "</div>"
            f'<div class="detail" id="session-detail">{_LOADING}</div>'
            "</div>"
            '<button type="button" class="action new-messages" id="new-messages" hidden>'
            "new messages</button>"
        ),
        refresh_ms=None,
    ),
    Page(
        name="recordings",
        title="Recordings",
        subtitle="What I heard, and what I made of it.",
        icon=(
            '<rect x="9" y="3" width="6" height="11" rx="3"/>'
            '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>'
        ),
        body=(
            '<div class="two-col">'
            '<div class="list-pane">'
            '<div class="list-head">'
            '<div class="range compact" id="recording-kinds" role="group" '
            'aria-label="Recordings">'
            '<button type="button" data-kind="recordings" aria-pressed="true">heard</button>'
            '<button type="button" data-kind="false-wakes" aria-pressed="false">'
            'false wakes <span id="false-wake-count"></span></button>'
            "</div></div>"
            f'<div class="session-list" id="recording-list">{_LOADING}</div>'
            "</div>"
            f'<div class="detail" id="recording-detail">{_LOADING}</div>'
            "</div>"
        ),
    ),
    Page(
        name="listening",
        title="Listening",
        subtitle="What my ears pick up right now, and from where.",
        icon=(
            '<path d="M6 9a6 6 0 0 1 12 0c0 4-4 5-4 9a3 3 0 0 1-6 0"/>'
            '<path d="M10 9a2 2 0 0 1 4 0"/>'
        ),
        body=f'<div id="listening" class="content-stack">{_LOADING}</div>',
        refresh_ms=None,
    ),
    Page(
        name="voices",
        title="Voices",
        subtitle="Who I think is speaking, how often I am wrong, and what I learned.",
        icon=(
            '<circle cx="9" cy="8" r="3"/>'
            '<path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M18 7v7M21 5v11"/>'
        ),
        body=(
            f'<div id="voices" class="content-stack">{_LOADING}</div>'
            '<section class="panel"><div class="panel-title"><h2>map</h2>'
            "<span>t-SNE of the newest voiceprints</span></div>"
            f'<div id="voice-map">{_LOADING}</div></section>'
            '<div id="voice-details" class="content-stack"></div>'
            '<section class="panel"><div class="panel-title"><h2>recent messages</h2>'
            '<span id="voice-message-note"></span></div>'
            f'<div id="voice-messages">{_LOADING}</div></section>'
        ),
        refresh_ms=30_000,
    ),
    Page(
        name="memory",
        title="Memory",
        subtitle=(
            "Pinned lines and notes are in my head from the next conversation on. "
            "Topics I look up when they matter."
        ),
        icon='<path d="M12 3v6M8 9h8l-1 6H9zM12 15v6"/>',
        body=f'<div id="memory" class="content-stack">{_LOADING}</div>',
    ),
    Page(
        name="schedule",
        title="Schedule",
        subtitle="Jobs that run on their own, jobs I set for my future self, and how each one ran.",
        icon='<circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/>',
        body=f'<div id="schedule" class="content-stack">{_LOADING}</div>',
    ),
    Page(
        name="system",
        title="System",
        subtitle="The machine under the robot, and the service that runs me.",
        icon='<path d="M4 7h16v10H4z"/><path d="M8 11h.01M12 11h.01M16 11h.01"/>',
        body=(
            '<section class="panel"><div class="panel-title"><h2>robot health</h2>'
            f'<span>live / /proc and /sys</span></div><div id="system-health">{_LOADING}</div>'
            "</section>"
            '<section class="panel"><div class="panel-title"><h2>last 24 hours</h2>'
            f'<span>sampled every 30 s</span></div><div id="system-history">{_LOADING}</div>'
            "</section>"
            '<section class="panel"><div class="panel-title"><h2>service</h2>'
            f'<span>ricky.service</span></div><div id="system-service">{_LOADING}</div>'
            "</section>"
            '<div class="panel-tools">'
            '<label class="search"><input id="log-search" type="search" '
            'placeholder="Filter log lines"></label>'
            '<div class="range" id="log-levels" role="group" aria-label="Log severity">'
            f"{_LEVEL_BUTTONS}"
            "</div>"
            '<button class="action" id="refresh-logs" type="button">refresh logs</button>'
            "</div>"
        ),
    ),
    Page(
        name="config",
        title="Config",
        subtitle="How I am wired right now.",
        icon=(
            '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/>'
            '<circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>'
        ),
        body=(
            '<div class="config-tools"><span class="updated">view</span>'
            '<div class="range" role="group" aria-label="View">'
            '<button type="button" data-view="table" aria-pressed="true">table</button>'
            '<button type="button" data-view="json" aria-pressed="false">json</button>'
            '<button type="button" data-view="yaml" aria-pressed="false">yaml</button>'
            "</div></div>"
            f'<div id="config-body">{_LOADING}</div>'
        ),
    ),
)


def login(*, error: str | None = None) -> str:
    message = f'<div class="error">{escape(error)}</div>' if error else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ricky dashboard</title>
<link rel="stylesheet" href="/static/style.css">
<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">
</head>
<body class="login-body">
<main class="login">
  <div class="brand"><span class="logo">{_robot()}</span><span>Ricky</span></div>
  <h1>Sign in</h1>
  <p class="muted">Enter the dashboard token from the robot.</p>
  {message}
  <form method="post" action="/login">
    <input name="token" type="password" autocomplete="current-password" autofocus required>
    <button type="submit">Open dashboard</button>
  </form>
</main>
</body>
</html>"""


def page(config: Config, current: Page, *, host: str) -> str:
    navigation = "".join(
        f'<a href="/{link.name}" {'aria-current="page"' if link is current else ""}>'
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linejoin="round">{link.icon}</svg>{link.title}</a>'
        for link in PAGES
    )
    name_value = escape(config.dashboard.robot_name)
    error_chip = (
        '<a class="error-chip" id="error-chip" href="/system?levels=warn#logs" hidden></a>'
        if current.name == "vitals"
        else ""
    )
    refreshed = (
        "live" if current.refresh_ms is None else f"updated every {current.refresh_ms // 1000} s"
    )
    refresh = "" if current.refresh_ms is None else f' data-refresh-ms="{current.refresh_ms}"'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ricky - {escape(current.title)}</title>
<link rel="stylesheet" href="/static/style.css">
<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">
</head>
<body data-page="{current.name}"{refresh}>
<div class="shell">
  <nav aria-label="Primary">
    <div class="brand"><span class="logo">{_robot()}</span><span>{name_value}</span></div>
    <div class="nav-links">{navigation}</div>
    <div class="status-card"><div class="row"><span class="dot"></span>
      <span>Online</span><span class="host">{escape(host)}</span></div>
      <form method="post" action="/logout"><button type="submit">sign out</button></form></div>
  </nav>
  <main>
    <header class="topbar">
      <div class="crumbs"><span>{name_value}</span><span>/</span>
        <strong>{escape(current.title)}</strong></div>
      <div class="toolbar">
        <span class="privacy-chip" id="privacy-chip" hidden></span>
        <button type="button" class="action small privacy-toggle" id="privacy-toggle"
          hidden></button>
        {error_chip}
        <span class="refresh-state" id="refresh-state" hidden>
          <span class="spinner"></span>refreshing</span>
        <span class="updated">{refreshed}</span>
      </div>
    </header>
    <section class="content">
      <header class="page-title"><h1>{escape(current.title)}</h1>
        <p class="subtitle">{escape(current.subtitle)}</p></header>
      {current.body}
    </section>
  </main>
</div>
<script src="/static/app.js"></script>
</body>
</html>"""


def _robot() -> str:
    return (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.2" stroke-linecap="square"><rect x="4" y="7" width="16" height="12"/>'
        '<path d="M9.5 13h.01M14.5 13h.01M12 7V4"/></svg>'
    )
