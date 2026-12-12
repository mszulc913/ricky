import asyncio
import json
import time
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from http.cookies import SimpleCookie
from pathlib import Path

from aiohttp import hdrs, web
from aiohttp.typedefs import Handler

from ricky.config.errors import ConfigError
from ricky.config.root import Config
from ricky.config.sections import DashboardConfig
from ricky.config.store import ConfigStore
from ricky.dashboard import data, logs, pages, queries, system, voices
from ricky.dashboard.auth import (
    SESSION_MAX_AGE,
    LoginLimiter,
    ensure_token,
    session_cookie,
    token_matches,
    valid_session,
)
from ricky.dashboard.errors import DashboardError
from ricky.dashboard.listening import ListeningFeed
from ricky.dashboard.network import dashboard_urls, local_addresses
from ricky.dashboard.sessions import EntriesEvent, SessionEvent, SessionFeed
from ricky.dashboard.tls import ensure_certificate, server_context
from ricky.llm.storage import CONVERSATIONS
from ricky.logging import get_logger
from ricky.paths import dashboard_dir, listening_socket_path, telemetry_path
from ricky.privacy_state import PrivacyMode
from ricky.storage import Storage

logger = get_logger()

_COOKIE = "ricky_session"
_STATIC = Path(__file__).parent / "static"
_CONFIG_STORE = web.AppKey("config_store", ConfigStore)
_MACHINE = web.AppKey("machine", system.Machine)
_METRICS = web.AppKey("metrics", system.MetricsHistory)
_LISTENING = web.AppKey("listening", ListeningFeed)
_SESSIONS = web.AppKey("sessions", SessionFeed)
_REDIRECT = web.AppKey("redirect", web.AppRunner)
_SESSION_TOKEN = web.RequestKey("session_token", str)
_LISTENING_CLOCK_EVERY = 1.0


def run_dashboard(config_store: ConfigStore) -> None:
    config = config_store.current.dashboard
    if not config.enabled:
        logger.info("the dashboard is disabled in settings")
        return
    first_start = not config.token
    ensure_token(config_store)
    addresses = local_addresses()
    cert, key = ensure_certificate(config.cert, config.key, dashboard_dir(), addresses)
    logger.info("dashboard ready", urls=dashboard_urls(config, addresses))
    if first_start:
        logger.info("run `ricky dashboard --show-token` to print the login token")
    app = create_app(config_store, system.Machine())
    _serve_redirects(app, config)
    web.run_app(
        app,
        host=config.host,
        port=config.port,
        ssl_context=server_context(cert, key),
        print=None,
    )


def create_app(config_store: ConfigStore, machine: system.Machine) -> web.Application:
    app = web.Application(middlewares=[_errors, _auth])
    app[_CONFIG_STORE] = config_store
    app[_MACHINE] = machine
    app[_METRICS] = system.MetricsHistory(machine)
    app[_LISTENING] = ListeningFeed(listening_socket_path())
    app[_SESSIONS] = SessionFeed(
        lambda: Storage(config_store.current.storage.root).directory(CONVERSATIONS)
    )
    app.on_startup.append(_start_metrics)
    app.on_startup.append(_start_listening)
    app.on_startup.append(_start_sessions)
    app.on_shutdown.append(_stop_sessions)
    app.on_shutdown.append(_stop_listening)
    app.on_cleanup.append(_stop_metrics)
    app.on_response_prepare.append(_add_security_headers)
    app.on_response_prepare.append(_refresh_session)
    app.router.add_static("/static", _STATIC)
    app.router.add_get("/", _root)
    for page in pages.PAGES:
        app.router.add_get(f"/{page.name}", _page(page))
    app.router.add_get("/login", _login_page)
    app.router.add_post("/login", _login(LoginLimiter()))
    app.router.add_post("/logout", _logout)
    app.router.add_get("/api/status", _status)
    app.router.add_get("/api/vitals", _vitals)
    app.router.add_get("/api/listening/stream", _listening_stream)
    app.router.add_get("/api/conversations", _sessions)
    app.router.add_get("/api/conversations/stream", _sessions_stream)
    app.router.add_get("/api/conversations/{session_id}", _session)
    app.router.add_get("/api/conversations/{session_id}/export", _export_session)
    for kind in data.RECORDING_KINDS:
        app.router.add_get(f"/api/{kind}", _recordings(kind))
        app.router.add_get(f"/api/{kind}/{{recording_id}}", _recording(kind))
        app.router.add_get(f"/api/{kind}/{{recording_id}}/audio", _recording_audio(kind))
    app.router.add_get("/api/photos/{photo_id}", _photo)
    app.router.add_get("/api/voices", _voices)
    app.router.add_get("/api/voices/map", _voice_map)
    app.router.add_post("/api/voices/check", _voice_action(_check_voice))
    app.router.add_post("/api/voices/name-group", _voice_action(_name_voice_group))
    app.router.add_post("/api/voices/promote-group", _voice_action(_promote_voice_group))
    app.router.add_post("/api/voices/rename", _voice_action(_rename_speaker))
    app.router.add_post("/api/voices/forget", _voice_action(_forget_speaker))
    app.router.add_post("/api/voices/assign", _voice_action(_assign_voice))
    app.router.add_post("/api/voices/unassign", _voice_action(_unassign_voice))
    app.router.add_get("/api/memory", _memory)
    app.router.add_get("/api/jobs", _jobs)
    app.router.add_get("/api/jobs/history", _job_history)
    app.router.add_get("/api/config", _config)
    app.router.add_get("/api/system", _system)
    app.router.add_post("/api/system/restart", _action(machine.restart_assistant))
    app.router.add_post("/api/system/sleep", _action(machine.sleep_assistant))
    app.router.add_post("/api/system/wake", _action(machine.wake_assistant))
    for mode in PrivacyMode:
        app.router.add_post(
            f"/api/privacy/{mode}", _action(partial(machine.set_assistant_privacy, mode))
        )
    return app


@web.middleware
async def _errors(request: web.Request, handler: Handler) -> web.StreamResponse:
    try:
        return await handler(request)
    except DashboardError as error:
        if request.path.startswith("/api/"):
            return web.json_response({"error": str(error)}, status=400)
        return web.Response(text=str(error), status=400)


@web.middleware
async def _auth(request: web.Request, handler: Handler) -> web.StreamResponse:
    if request.path == "/login" or request.path.startswith("/static/"):
        return await handler(request)
    token = _reload_token(request)
    if not valid_session(token, request.cookies.get(_COOKIE, "")):
        if request.path.startswith("/api/"):
            return web.json_response({"error": "login required"}, status=401)
        raise web.HTTPFound("/login")
    request[_SESSION_TOKEN] = token
    return await handler(request)


async def _add_security_headers(_request: web.Request, response: web.StreamResponse) -> None:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
    )


async def _refresh_session(request: web.Request, response: web.StreamResponse) -> None:
    token = request.get(_SESSION_TOKEN)
    if token is None or _COOKIE in response.cookies:
        return
    _set_session_cookie(response, token)


async def _root(_request: web.Request) -> web.StreamResponse:
    raise web.HTTPFound("/vitals")


def _page(page: pages.Page) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        return web.Response(
            text=pages.page(config, page, host=request.host),
            content_type="text/html",
        )

    return handler


async def _login_page(_request: web.Request) -> web.StreamResponse:
    return web.Response(text=pages.login(), content_type="text/html")


def _login(limiter: LoginLimiter) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        token = _reload_token(request)
        client = request.remote or "unknown"
        if not limiter.allowed(client):
            return web.Response(
                text=pages.login(error="Too many attempts. Wait one minute."),
                content_type="text/html",
                status=429,
            )
        form = await request.post()
        candidate = str(form.get("token", ""))
        if not token_matches(token, candidate):
            limiter.record_failure(client)
            return web.Response(
                text=pages.login(error="The token is not correct."),
                content_type="text/html",
                status=401,
            )
        limiter.reset(client)
        response = web.HTTPFound("/vitals")
        _set_session_cookie(response, token)
        raise response

    return handler


async def _logout(_request: web.Request) -> web.StreamResponse:
    response = web.HTTPFound("/login")
    response.del_cookie(_COOKIE, path="/")
    raise response


async def _status(request: web.Request) -> web.Response:
    state, counts = await asyncio.gather(
        asyncio.to_thread(request.app[_MACHINE].state),
        asyncio.to_thread(logs.counts),
    )
    service = state.get("assistant_service")
    online = isinstance(service, dict) and service.get("state") == "active"
    return web.json_response(
        {
            "online": online,
            "assistant_service": service,
            "privacy": state["privacy"],
            "telemetry_available": telemetry_path().is_file(),
            "logs": counts,
        }
    )


async def _vitals(request: web.Request) -> web.Response:
    result = await asyncio.to_thread(queries.overview, time.time_ns())
    wake_config = request.app[_CONFIG_STORE].current.wake
    thresholds = {
        "threshold": wake_config.threshold,
        "trusted_threshold": wake_config.trusted_threshold,
    }
    return web.json_response({**result, "wake_thresholds": thresholds})


async def _listening_stream(request: web.Request) -> web.StreamResponse:
    feed = request.app[_LISTENING]
    response = web.StreamResponse(
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store"}
    )
    await response.prepare(request)
    with feed.subscribe() as subscription, suppress(ConnectionResetError):
        await _send_event(response, "samples", [sample.model_dump() for sample in feed.recent()])
        clock_due = 0.0
        while True:
            if time.monotonic() >= clock_due:
                if not valid_session(_reload_token(request), request.cookies.get(_COOKIE, "")):
                    break
                await _send_event(response, "clock", {"now_ns": time.time_ns()})
                clock_due = time.monotonic() + _LISTENING_CLOCK_EVERY
            try:
                async with asyncio.timeout(clock_due - time.monotonic()):
                    batch = await subscription.next_batch()
            except TimeoutError:
                continue
            if batch is None:
                break
            await _send_event(response, "samples", [sample.model_dump() for sample in batch])
    return response


async def _sessions(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    rows = await data.sessions(config, request.query.get("q", ""))
    return web.json_response({"sessions": rows})


async def _sessions_stream(request: web.Request) -> web.StreamResponse:
    feed = request.app[_SESSIONS]
    response = web.StreamResponse(
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store"}
    )
    await response.prepare(request)
    with feed.subscribe() as subscription, suppress(ConnectionResetError):
        check_due = 0.0
        while True:
            if time.monotonic() >= check_due:
                if not valid_session(_reload_token(request), request.cookies.get(_COOKIE, "")):
                    break
                check_due = time.monotonic() + 1.0
            try:
                async with asyncio.timeout(max(0.01, check_due - time.monotonic())):
                    event = await subscription.next()
            except TimeoutError:
                continue
            match event:
                case None:
                    break
                case SessionEvent(session=session):
                    await _send_event(response, "session", {"session": session})
                case EntriesEvent(session_id=session_id, entries=entries):
                    await _send_event(
                        response, "entries", {"session_id": session_id, "entries": entries}
                    )
    return response


async def _session(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    detail = await data.session_detail(config, request.match_info["session_id"])
    if detail is None:
        return web.json_response({"error": "session not found"}, status=404)
    return web.json_response(detail)


async def _export_session(request: web.Request) -> web.StreamResponse:
    config = request.app[_CONFIG_STORE].current
    path = data.session_file(config, request.match_info["session_id"])
    if path is None:
        return web.json_response({"error": "session not found"}, status=404)
    return web.FileResponse(
        path,
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


def _recordings(kind: data.RecordingKind) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        return web.json_response(await asyncio.to_thread(data.recordings, config, kind))

    return handler


def _recording(kind: data.RecordingKind) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        recording_id = request.match_info["recording_id"]
        found = await asyncio.to_thread(data.recording, config, kind, recording_id)
        if found is None:
            return web.json_response({"error": "recording not found"}, status=404)
        return web.json_response(found)

    return handler


def _recording_audio(kind: data.RecordingKind) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        path = data.recording_file(config, kind, request.match_info["recording_id"])
        if path is None:
            return web.json_response({"error": "recording not found"}, status=404)
        return web.FileResponse(path, headers={"Content-Type": "audio/wav"})

    return handler


async def _photo(request: web.Request) -> web.StreamResponse:
    config = request.app[_CONFIG_STORE].current
    path = data.photo_file(config, request.match_info["photo_id"])
    if path is None:
        return web.json_response({"error": "photo not found"}, status=404)
    return web.FileResponse(path, headers={"Content-Type": "image/jpeg"})


async def _voices(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(voices.voices, config))


async def _voice_map(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(voices.voice_map, config))


def _voice_action(action: Callable[[Config, dict[str, object]], None]) -> Handler:
    async def handler(request: web.Request) -> web.Response:
        if request.headers.get("X-Dashboard") != "1":
            return web.Response(text="missing request header", status=403)
        try:
            body = await request.json()
        except json.JSONDecodeError as error:
            raise DashboardError("the request body is not JSON") from error
        if not isinstance(body, dict):
            raise DashboardError("the request body is not a JSON object")
        await asyncio.to_thread(action, request.app[_CONFIG_STORE].current, body)
        return web.Response(status=204)

    return handler


def _check_voice(config: Config, body: dict[str, object]) -> None:
    voices.check(config, _text(body, "key"), _text(body, "name"))


def _name_voice_group(config: Config, body: dict[str, object]) -> None:
    voices.name_group(config, _text(body, "key"), _text(body, "name"))


def _promote_voice_group(config: Config, body: dict[str, object]) -> None:
    voices.promote_group(config, _text(body, "key"), _text(body, "speaker_id"))


def _rename_speaker(config: Config, body: dict[str, object]) -> None:
    voices.rename(config, _text(body, "speaker_id"), _text(body, "name"))


def _forget_speaker(config: Config, body: dict[str, object]) -> None:
    voices.forget(config, _text(body, "speaker_id"))


def _assign_voice(config: Config, body: dict[str, object]) -> None:
    voices.assign(config, _text(body, "key"), _text(body, "speaker_id"))


def _unassign_voice(config: Config, body: dict[str, object]) -> None:
    voices.unassign(config, _text(body, "key"))


def _text(body: dict[str, object], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str):
        raise DashboardError(f"{field} must be a string")
    return value


async def _memory(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(data.memory, config))


async def _jobs(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(data.jobs, config))


async def _job_history(request: web.Request) -> web.Response:
    job = request.query.get("job") or None
    history = await asyncio.to_thread(data.job_history, request.app[_CONFIG_STORE], job)
    return web.json_response(history)


async def _config(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response({"options": data.settings(config)})


async def _system(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    machine = request.app[_MACHINE]
    metrics = request.app[_METRICS]
    levels = request.query.get("levels")
    levels = levels if levels in logs.PROBLEM_LEVELS else None
    health, state, log_entries = await asyncio.gather(
        asyncio.to_thread(machine.health, config, metrics.latest()),
        asyncio.to_thread(machine.state),
        asyncio.to_thread(logs.log_entries, levels),
    )
    return web.json_response(
        {"health": health, "history": metrics.report(), "system": state, "logs": log_entries}
    )


def _action(action: Callable[[], None]) -> Handler:
    async def handler(request: web.Request) -> web.Response:
        if request.headers.get("X-Dashboard") != "1":
            return web.Response(text="missing request header", status=403)
        await asyncio.to_thread(action)
        return web.Response(status=204)

    return handler


def _reload_token(request: web.Request) -> str:
    config_store = request.app[_CONFIG_STORE]
    try:
        config_store.reload()
    except ConfigError as error:
        logger.warning("could not reload the settings", error=str(error))
    return config_store.current.dashboard.token


async def _send_event(response: web.StreamResponse, event: str, data: object) -> None:
    await response.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())


def _set_session_cookie(response: web.StreamResponse, token: str) -> None:
    cookie = SimpleCookie()
    cookie[_COOKIE] = session_cookie(token)
    morsel = cookie[_COOKIE]
    morsel["max-age"] = str(SESSION_MAX_AGE)
    morsel["httponly"] = True
    morsel["secure"] = True
    morsel["samesite"] = "Strict"
    morsel["path"] = "/"
    response.headers.add(hdrs.SET_COOKIE, morsel.OutputString())


async def _start_metrics(app: web.Application) -> None:
    app[_METRICS].start()


async def _stop_metrics(app: web.Application) -> None:
    await app[_METRICS].stop()


async def _start_listening(app: web.Application) -> None:
    await app[_LISTENING].start()


async def _stop_listening(app: web.Application) -> None:
    app[_LISTENING].stop()


async def _start_sessions(app: web.Application) -> None:
    await app[_SESSIONS].start()


async def _stop_sessions(app: web.Application) -> None:
    await app[_SESSIONS].stop()


def _serve_redirects(app: web.Application, config: DashboardConfig) -> None:
    if config.http_port == config.port:
        return

    async def start(app: web.Application) -> None:
        runner = web.AppRunner(_redirect_app(config))
        await runner.setup()
        try:
            await web.TCPSite(runner, config.host, config.http_port).start()
        except OSError as error:
            await runner.cleanup()
            logger.warning("http redirect is unavailable", port=config.http_port, error=str(error))
            return
        app[_REDIRECT] = runner

    async def stop(app: web.Application) -> None:
        if (runner := app.get(_REDIRECT)) is not None:
            await runner.cleanup()

    app.on_startup.append(start)
    app.on_cleanup.append(stop)


def _redirect_app(config: DashboardConfig) -> web.Application:
    async def redirect(request: web.Request) -> web.StreamResponse:
        raise web.HTTPPermanentRedirect(request.url.with_scheme("https").with_port(config.port))

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", redirect)
    return app
