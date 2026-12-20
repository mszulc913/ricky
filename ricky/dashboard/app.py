import asyncio
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

from aiohttp import hdrs, web
from aiohttp.typedefs import Handler
from pydantic import BaseModel, ValidationError

from ricky.config.root import Config
from ricky.config.sections import DashboardConfig
from ricky.config.store import ConfigStore
from ricky.dashboard import (
    backups,
    conversations,
    data,
    logs,
    memory,
    pages,
    queries,
    settings,
    system,
    voices,
)
from ricky.dashboard.auth import (
    SESSION_MAX_AGE,
    LoginLimiter,
    TokenSource,
    ensure_token,
    session_cookie,
    token_matches,
    valid_session,
)
from ricky.dashboard.clock import Clock, SystemClock
from ricky.dashboard.conversations import (
    ConversationFeed,
    DeletedEvent,
    DraftEvent,
    EntriesEvent,
    FeedEvent,
    RowEvent,
    TurnsEvent,
)
from ricky.dashboard.errors import DashboardError, NotFoundError
from ricky.dashboard.files import ModelFiles
from ricky.dashboard.listening import ListeningFeed
from ricky.dashboard.network import dashboard_urls, local_addresses
from ricky.dashboard.subscription import Subscription
from ricky.dashboard.tls import ensure_certificate, server_context
from ricky.listening import ListeningSample
from ricky.logging import get_logger
from ricky.paths import dashboard_dir, drafts_socket_path, listening_socket_path
from ricky.privacy_state import PrivacyMode

logger = get_logger()

STREAM_CHECK_SECONDS = 1.0
_COOKIE = "ricky_session"
_STATIC = Path(__file__).parent / "static"
_LOG_COUNT_SECONDS = 24 * 60 * 60
_CONFIG_STORE = web.AppKey("config_store", ConfigStore)
_TOKENS = web.AppKey("tokens", TokenSource)
_CLOCK = web.AppKey("clock", Clock)
_MACHINE = web.AppKey("machine", system.Machine)
_METRICS = web.AppKey("metrics", system.MetricsHistory)
_LISTENING = web.AppKey("listening", ListeningFeed)
_CONVERSATIONS = web.AppKey("conversations", ConversationFeed)
_FILES = web.AppKey("files", ModelFiles)
_REDIRECT = web.AppKey("redirect", web.AppRunner)
_SESSION_TOKEN = web.RequestKey("session_token", str)
_VOICE_ROUTES: tuple[tuple[str, type[BaseModel], Callable[[Config, Any], None]], ...] = (
    ("name", voices.NameVoice, voices.name_voice),
    ("assign", voices.AssignVoice, voices.assign_voice),
    ("unassign", voices.UnassignVoice, voices.unassign_voice),
    ("name-group", voices.NameVoice, voices.name_group),
    ("assign-group", voices.AssignVoice, voices.assign_group),
    ("rename", voices.RenamePerson, voices.rename_person),
    ("forget", voices.ForgetPerson, voices.forget_person),
)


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
        access_log=None,
    )


def create_app(
    config_store: ConfigStore, machine: system.Machine, clock: Clock = SystemClock()
) -> web.Application:
    app = web.Application(middlewares=[_errors, _auth, _dashboard_header])
    app[_CONFIG_STORE] = config_store
    app[_TOKENS] = TokenSource(config_store)
    app[_CLOCK] = clock
    app[_MACHINE] = machine
    app[_METRICS] = system.MetricsHistory(machine)
    app[_LISTENING] = ListeningFeed(listening_socket_path())
    app[_CONVERSATIONS] = ConversationFeed(
        lambda: config_store.current, drafts_socket_path(), clock
    )
    app[_FILES] = ModelFiles(config_store)
    app.on_startup.append(_start_feeds)
    app.on_shutdown.append(_stop_feeds)
    app.on_cleanup.append(_stop_metrics)
    app.on_response_prepare.append(_add_security_headers)
    app.on_response_prepare.append(_refresh_session)
    app.router.add_static("/static", _STATIC)
    app.router.add_get("/", _root)
    for page in pages.PAGES:
        app.router.add_get(f"/{page.name}", _page(page))
    app.router.add_get("/login", _login_page)
    app.router.add_post("/login", _login(LoginLimiter(clock)))
    app.router.add_post("/logout", _logout)
    app.router.add_get("/api/status", _status)
    app.router.add_get("/api/vitals/current", _vitals_current)
    app.router.add_get("/api/vitals/history", _vitals_history)
    app.router.add_get("/api/listening/stream", _listening_stream)
    app.router.add_get("/api/conversations", _conversations)
    app.router.add_get("/api/conversations/stream", _conversations_stream)
    app.router.add_get("/api/conversations/{conversation_id}", _conversation)
    app.router.add_delete("/api/conversations/{conversation_id}", _delete_conversation)
    app.router.add_get("/api/conversations/{conversation_id}/export", _export_conversation)
    for kind in data.RECORDING_KINDS:
        app.router.add_get(f"/api/{kind}", _recordings(kind))
        app.router.add_get(f"/api/{kind}/{{recording_id}}", _recording(kind))
        app.router.add_delete(f"/api/{kind}/{{recording_id}}", _delete_recording(kind))
        app.router.add_get(f"/api/{kind}/{{recording_id}}/audio", _recording_audio(kind))
    app.router.add_get("/api/photos/{photo_id}", _photo)
    app.router.add_get("/api/voices", _voices)
    app.router.add_get("/api/voices/map", _voice_map)
    for name, request_type, action in _VOICE_ROUTES:
        app.router.add_post(f"/api/voices/{name}", _voice_action(request_type, action))
    app.router.add_get("/api/memory", _memory)
    app.router.add_put("/api/memory/pinned", _replace_pinned)
    app.router.add_post("/api/memory/topics", _create_topic)
    app.router.add_put("/api/memory/topics/{topic}", _replace_topic)
    app.router.add_delete("/api/memory/topics/{topic}", _delete_topic)
    app.router.add_post("/api/memory/notes", _add_note)
    app.router.add_put(r"/api/memory/notes/{note_id:\d+}", _update_note)
    app.router.add_delete(r"/api/memory/notes/{note_id:\d+}", _complete_note)
    app.router.add_get("/api/jobs", _jobs)
    app.router.add_delete(r"/api/jobs/{job_id:\d+}", _cancel_job)
    app.router.add_get("/api/jobs/history", _job_history)
    app.router.add_get("/api/files", _files)
    app.router.add_get("/api/files/search", _search_files)
    app.router.add_get("/api/backups", _backups)
    app.router.add_get("/api/backups/files", _backup_files)
    app.router.add_post("/api/backups/run", _back_up_now)
    app.router.add_get("/api/config", _config)
    app.router.add_put("/api/config/{path}", _change_setting)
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
    except NotFoundError as error:
        return web.json_response({"error": str(error)}, status=404)
    except DashboardError as error:
        return web.json_response({"error": str(error)}, status=400)


@web.middleware
async def _auth(request: web.Request, handler: Handler) -> web.StreamResponse:
    if request.path == "/login" or request.path.startswith("/static/"):
        return await handler(request)
    token = request.app[_TOKENS].token()
    if not _signed_in(request, token):
        if request.path.startswith("/api/"):
            return web.json_response({"error": "login required"}, status=401)
        raise web.HTTPFound("/login")
    request[_SESSION_TOKEN] = token
    return await handler(request)


@web.middleware
async def _dashboard_header(request: web.Request, handler: Handler) -> web.StreamResponse:
    if (
        request.method != hdrs.METH_GET
        and request.path.startswith("/api/")
        and request.headers.get("X-Dashboard") != "1"
    ):
        return web.json_response({"error": "missing request header"}, status=403)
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
    _set_session_cookie(response, token, request.app[_CLOCK].time())


async def _root(_request: web.Request) -> web.StreamResponse:
    raise web.HTTPFound("/vitals")


def _page(page: pages.Page) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        return web.Response(
            text=pages.page_html(config, page),
            content_type="text/html",
        )

    return handler


async def _login_page(_request: web.Request) -> web.StreamResponse:
    return web.Response(text=pages.login_html(), content_type="text/html")


def _login(limiter: LoginLimiter) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        token = request.app[_TOKENS].token()
        client = request.remote or "unknown"
        if not limiter.allowed(client):
            return web.Response(
                text=pages.login_html(error="Too many attempts. Wait one minute."),
                content_type="text/html",
                status=429,
            )
        form = await request.post()
        candidate = str(form.get("token", ""))
        if not token_matches(token, candidate):
            limiter.record_failure(client)
            return web.Response(
                text=pages.login_html(error="The token is not correct."),
                content_type="text/html",
                status=401,
            )
        limiter.reset(client)
        response = web.HTTPFound("/vitals")
        _set_session_cookie(response, token, request.app[_CLOCK].time())
        raise response

    return handler


async def _logout(_request: web.Request) -> web.StreamResponse:
    response = web.HTTPFound("/login")
    response.del_cookie(_COOKIE, path="/")
    raise response


async def _status(request: web.Request) -> web.Response:
    machine = request.app[_MACHINE]
    online, privacy = await asyncio.gather(
        asyncio.to_thread(machine.online), asyncio.to_thread(machine.privacy)
    )
    return web.json_response({"online": online, "privacy": privacy})


async def _vitals_current(request: web.Request) -> web.Response:
    now = request.app[_CLOCK].time()
    config = request.app[_CONFIG_STORE].current
    result, log_counts, speaker_names = await asyncio.gather(
        asyncio.to_thread(queries.current_vitals, int(now * 1_000_000_000)),
        asyncio.to_thread(logs.counts, datetime.fromtimestamp(now - _LOG_COUNT_SECONDS, UTC)),
        asyncio.to_thread(voices.speaker_names, config),
    )
    return web.json_response(
        {
            **result,
            "wake_thresholds": {
                "threshold": config.wake.threshold,
                "trusted_threshold": config.wake.trusted_threshold,
            },
            "log_counts": log_counts,
            "speaker_names": speaker_names,
        }
    )


async def _vitals_history(request: web.Request) -> web.Response:
    now_ns = int(request.app[_CLOCK].time() * 1_000_000_000)
    history, titles = await asyncio.gather(
        asyncio.to_thread(queries.vitals_history, now_ns),
        request.app[_CONVERSATIONS].titles(),
    )
    conversations = [
        {**point, "title": titles.get(str(point["id"]))} for point in history["conversations"]
    ]
    return web.json_response({**history, "conversations": conversations})


async def _listening_stream(request: web.Request) -> web.StreamResponse:
    feed = request.app[_LISTENING]
    with feed.subscribe() as subscription:
        return await _serve_events(
            request,
            subscription,
            _listening_events,
            initial=_listening_events(feed.recent()),
        )


async def _conversations(request: web.Request) -> web.Response:
    rows = await request.app[_CONVERSATIONS].rows(request.query.get("q", ""))
    return web.json_response({"conversations": rows})


async def _conversations_stream(request: web.Request) -> web.StreamResponse:
    with request.app[_CONVERSATIONS].subscribe() as subscription:
        return await _serve_events(request, subscription, _feed_events)


async def _conversation(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    detail = await asyncio.to_thread(
        conversations.conversation_detail, config, request.match_info["conversation_id"]
    )
    if detail is None:
        return web.json_response({"error": "conversation not found"}, status=404)
    return web.json_response(detail)


async def _delete_conversation(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    await conversations.delete_conversation(config, request.match_info["conversation_id"])
    return web.Response(status=204)


async def _export_conversation(request: web.Request) -> web.StreamResponse:
    config = request.app[_CONFIG_STORE].current
    path = await asyncio.to_thread(
        conversations.conversation_file, config, request.match_info["conversation_id"]
    )
    if path is None:
        return web.json_response({"error": "conversation not found"}, status=404)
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


def _delete_recording(kind: data.RecordingKind) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        recording_id = request.match_info["recording_id"]
        await asyncio.to_thread(data.delete_recording, config, kind, recording_id)
        return web.Response(status=204)

    return handler


def _recording_audio(kind: data.RecordingKind) -> Handler:
    async def handler(request: web.Request) -> web.StreamResponse:
        config = request.app[_CONFIG_STORE].current
        path = await asyncio.to_thread(
            data.recording_file, config, kind, request.match_info["recording_id"]
        )
        if path is None:
            return web.json_response({"error": "recording not found"}, status=404)
        return web.FileResponse(path, headers={"Content-Type": "audio/wav"})

    return handler


async def _photo(request: web.Request) -> web.StreamResponse:
    config = request.app[_CONFIG_STORE].current
    path = await asyncio.to_thread(data.photo_file, config, request.match_info["photo_id"])
    if path is None:
        return web.json_response({"error": "photo not found"}, status=404)
    return web.FileResponse(path, headers={"Content-Type": "image/jpeg"})


async def _voices(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(voices.voices, config))


async def _voice_map(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(voices.voice_map, config))


def _voice_action[R: BaseModel](
    request_type: type[R], action: Callable[[Config, R], None]
) -> Handler:
    async def handler(request: web.Request) -> web.Response:
        body = await _body(request, request_type)
        await asyncio.to_thread(action, request.app[_CONFIG_STORE].current, body)
        return web.Response(status=204)

    return handler


async def _memory(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(memory.memory, config))


async def _replace_pinned(request: web.Request) -> web.Response:
    body = await _body(request, memory.TextReplacement)
    await asyncio.to_thread(memory.replace_pinned, request.app[_CONFIG_STORE].current, body)
    return web.Response(status=204)


async def _create_topic(request: web.Request) -> web.Response:
    body = await _body(request, memory.NewTopic)
    await asyncio.to_thread(memory.create_topic, request.app[_CONFIG_STORE].current, body)
    return web.Response(status=204)


async def _replace_topic(request: web.Request) -> web.Response:
    body = await _body(request, memory.TextReplacement)
    config = request.app[_CONFIG_STORE].current
    await asyncio.to_thread(memory.replace_topic, config, request.match_info["topic"], body)
    return web.Response(status=204)


async def _delete_topic(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    await asyncio.to_thread(memory.delete_topic, config, request.match_info["topic"])
    return web.Response(status=204)


async def _add_note(request: web.Request) -> web.Response:
    body = await _body(request, memory.NoteFields)
    await asyncio.to_thread(memory.add_note, request.app[_CONFIG_STORE].current, body)
    return web.Response(status=204)


async def _update_note(request: web.Request) -> web.Response:
    body = await _body(request, memory.NoteFields)
    config = request.app[_CONFIG_STORE].current
    note_id = int(request.match_info["note_id"])
    await asyncio.to_thread(memory.update_note, config, note_id, body)
    return web.Response(status=204)


async def _complete_note(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    note_id = int(request.match_info["note_id"])
    await asyncio.to_thread(memory.complete_note, config, note_id)
    return web.Response(status=204)


async def _jobs(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await asyncio.to_thread(data.jobs, config))


async def _cancel_job(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    await asyncio.to_thread(data.cancel_job, config, int(request.match_info["job_id"]))
    return web.Response(status=204)


async def _job_history(request: web.Request) -> web.Response:
    job = request.query.get("job") or None
    history = await asyncio.to_thread(data.job_history, request.app[_CONFIG_STORE], job)
    return web.json_response(history)


async def _files(request: web.Request) -> web.Response:
    listing = await request.app[_FILES].listing(request.query.get("path", "/"))
    return web.json_response(listing)


async def _search_files(request: web.Request) -> web.Response:
    pattern = request.query.get("pattern", "")
    if not pattern:
        raise DashboardError("give a pattern to search for")
    found = await request.app[_FILES].search(pattern, request.query.get("path", "/"))
    return web.json_response(found)


async def _backups(request: web.Request) -> web.Response:
    store = request.app[_CONFIG_STORE]
    return web.json_response(await asyncio.to_thread(backups.backup_status, store))


async def _backup_files(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response(await backups.backup_files(config))


async def _back_up_now(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    await asyncio.to_thread(backups.request_backup, config, request.app[_MACHINE])
    return web.Response(status=204)


async def _config(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    return web.json_response({"options": await asyncio.to_thread(settings.config_values, config)})


async def _change_setting(request: web.Request) -> web.Response:
    body = await _body(request, settings.SettingChange)
    store = request.app[_CONFIG_STORE]
    await asyncio.to_thread(settings.change_setting, store, request.match_info["path"], body)
    return web.Response(status=204)


async def _system(request: web.Request) -> web.Response:
    config = request.app[_CONFIG_STORE].current
    machine = request.app[_MACHINE]
    metrics = request.app[_METRICS]
    level = request.query.get("level")
    min_level = level if level in logs.MIN_LEVELS else None
    health, services, log_entries = await asyncio.gather(
        asyncio.to_thread(machine.health, config, metrics.latest()),
        asyncio.to_thread(machine.services),
        asyncio.to_thread(logs.log_entries, min_level),
    )
    return web.json_response(
        {
            "health": health,
            "history": metrics.snapshot(),
            "services": services,
            "logs": log_entries,
        }
    )


def _action(action: Callable[[], None]) -> Handler:
    async def handler(_request: web.Request) -> web.Response:
        await asyncio.to_thread(action)
        return web.Response(status=204)

    return handler


async def _serve_events[T](
    request: web.Request,
    subscription: Subscription[T],
    encode: Callable[[list[T]], Iterable[tuple[str, object]]],
    *,
    initial: Iterable[tuple[str, object]] = (),
) -> web.StreamResponse:
    clock = request.app[_CLOCK]
    response = web.StreamResponse(
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store"}
    )
    await response.prepare(request)
    with suppress(ConnectionResetError):
        for name, payload in initial:
            await _send_event(response, name, payload)
        check_due = clock.monotonic()
        while True:
            if clock.monotonic() >= check_due:
                if not _signed_in(request, request.app[_TOKENS].token()):
                    break
                await _send_event(response, "clock", {"now_ns": int(clock.time() * 1e9)})
                check_due = clock.monotonic() + STREAM_CHECK_SECONDS
            try:
                async with asyncio.timeout(max(0.01, check_due - clock.monotonic())):
                    batch = await subscription.next_batch()
            except TimeoutError:
                continue
            if batch is None:
                break
            for name, payload in encode(batch):
                await _send_event(response, name, payload)
    return response


def _listening_events(batch: list[ListeningSample]) -> list[tuple[str, object]]:
    return [("samples", [sample.model_dump() for sample in batch])]


def _feed_events(batch: list[FeedEvent]) -> Iterator[tuple[str, object]]:
    for event in batch:
        match event:
            case RowEvent(row=row):
                yield "conversation", row
            case EntriesEvent(conversation_id=conversation_id, entries=entries):
                yield "entries", {"conversation_id": conversation_id, "entries": entries}
            case TurnsEvent(
                conversation_id=conversation_id, turns=turns, recording_ids=recording_ids
            ):
                yield (
                    "turns",
                    {
                        "conversation_id": conversation_id,
                        "turns": turns,
                        "recording_ids": recording_ids,
                    },
                )
            case DraftEvent(draft=draft):
                yield "draft", draft
            case DeletedEvent(conversation_id=conversation_id):
                yield "deleted", {"conversation_id": conversation_id}


async def _send_event(response: web.StreamResponse, name: str, payload: object) -> None:
    await response.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())


async def _body[R: BaseModel](request: web.Request, request_type: type[R]) -> R:
    try:
        return request_type.model_validate_json(await request.read())
    except ValidationError as error:
        raise DashboardError(_invalid_body(error)) from error


def _signed_in(request: web.Request, token: str) -> bool:
    cookie = request.cookies.get(_COOKIE, "")
    return valid_session(token, cookie, request.app[_CLOCK].time())


def _invalid_body(error: ValidationError) -> str:
    problems = [
        f"{'.'.join(str(part) for part in item['loc']) or 'body'}: {item['msg']}"
        for item in error.errors()
    ]
    return f"the request body is not valid ({'; '.join(problems)})"


def _set_session_cookie(response: web.StreamResponse, token: str, now: float) -> None:
    cookie = SimpleCookie()
    cookie[_COOKIE] = session_cookie(token, now)
    morsel = cookie[_COOKIE]
    morsel["max-age"] = str(SESSION_MAX_AGE)
    morsel["httponly"] = True
    morsel["secure"] = True
    morsel["samesite"] = "Strict"
    morsel["path"] = "/"
    response.headers.add(hdrs.SET_COOKIE, morsel.OutputString())


async def _start_feeds(app: web.Application) -> None:
    app[_METRICS].start()
    await app[_LISTENING].start()
    await app[_CONVERSATIONS].start()


async def _stop_feeds(app: web.Application) -> None:
    await app[_CONVERSATIONS].stop()
    app[_LISTENING].stop()


async def _stop_metrics(app: web.Application) -> None:
    await app[_METRICS].stop()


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
        runner = app.get(_REDIRECT)
        if runner is not None:
            await runner.cleanup()

    app.on_startup.append(start)
    app.on_cleanup.append(stop)


def _redirect_app(config: DashboardConfig) -> web.Application:
    async def redirect(request: web.Request) -> web.StreamResponse:
        raise web.HTTPPermanentRedirect(request.url.with_scheme("https").with_port(config.port))

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", redirect)
    return app
