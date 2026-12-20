from dataclasses import dataclass
from html import escape

from ricky.config.root import Config

_LOADING = '<div class="loading"><span class="spinner"></span>loading</div>'


@dataclass(frozen=True)
class Page:
    name: str
    title: str
    icon: str


PAGES = (
    Page(
        name="vitals",
        title="Vitals",
        icon='<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    ),
    Page(
        name="conversations",
        title="Conversations",
        icon='<path d="M4 5h16v11H9l-5 4z"/>',
    ),
    Page(
        name="recordings",
        title="Recordings",
        icon=(
            '<rect x="9" y="3" width="6" height="11" rx="3"/>'
            '<path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>'
        ),
    ),
    Page(
        name="listening",
        title="Listening",
        icon=(
            '<path d="M6 9a6 6 0 0 1 12 0c0 4-4 5-4 9a3 3 0 0 1-6 0"/>'
            '<path d="M10 9a2 2 0 0 1 4 0"/>'
        ),
    ),
    Page(
        name="voices",
        title="Voices",
        icon=(
            '<circle cx="9" cy="8" r="3"/>'
            '<path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M18 7v7M21 5v11"/>'
        ),
    ),
    Page(
        name="memory",
        title="Memory",
        icon='<path d="M12 3v6M8 9h8l-1 6H9zM12 15v6"/>',
    ),
    Page(
        name="schedule",
        title="Schedule",
        icon='<circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/>',
    ),
    Page(
        name="files",
        title="Files",
        icon='<path d="M3 6h6l2 2h10v11H3z"/>',
    ),
    Page(
        name="backups",
        title="Backups",
        icon='<path d="M3 4h18v4H3zM5 8v12h14V8M10 12h4"/>',
    ),
    Page(
        name="system",
        title="System",
        icon='<path d="M4 7h16v10H4z"/><path d="M8 11h.01M12 11h.01M16 11h.01"/>',
    ),
    Page(
        name="config",
        title="Config",
        icon=(
            '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/>'
            '<circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>'
        ),
    ),
)


def login_html(*, error: str | None = None) -> str:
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


def page_html(config: Config, current: Page) -> str:
    navigation = "".join(
        f'<a href="/{link.name}" {'aria-current="page"' if link is current else ""}>'
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linejoin="round">{link.icon}</svg>{link.title}</a>'
        for link in PAGES
    )
    name_value = escape(config.dashboard.robot_name)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ricky - {escape(current.title)}</title>
<link rel="stylesheet" href="/static/style.css">
<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">
</head>
<body data-page="{current.name}">
<div class="shell">
  <nav aria-label="Primary">
    <div class="brand"><span class="logo">{_robot()}</span><span>{name_value}</span></div>
    <div class="nav-links">{navigation}</div>
    <div class="status-card">
      <span class="dot"></span><span class="status-text">Online</span>
      <form method="post" action="/logout"><button type="submit">Sign out</button></form>
    </div>
  </nav>
  <main>
    <header class="page-head">
      <h1>{escape(current.title)}</h1>
      <div class="toolbar">
        <span class="refresh-state" id="refresh-state" hidden><span class="spinner"></span></span>
        <div id="page-tools"></div>
        <a class="error-chip" id="error-chip" href="/system?level=warn#logs" hidden></a>
        <span class="bad" id="privacy-error" hidden></span>
        <button type="button" class="action small privacy-toggle" id="privacy-toggle"
          aria-pressed="false" hidden>Privacy mode</button>
      </div>
    </header>
    <div id="page" class="content-stack">{_LOADING}</div>
  </main>
</div>
<script type="module" src="/static/js/{current.name}.js"></script>
</body>
</html>"""


def _robot() -> str:
    return (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.2" stroke-linecap="square"><rect x="4" y="7" width="16" height="12"/>'
        '<path d="M9.5 13h.01M14.5 13h.01M12 7V4"/></svg>'
    )
