import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from ricky.llm.storage.base import (
    Session,
    SessionEntryID,
    SessionID,
    SessionMetadata,
    SessionStore,
    SessionStoreEntry,
)
from ricky.llm.types import Block, Image, Message, Text, Thinking, ToolCall

_FORMAT_VERSION = 1


class JsonlSessionStore(SessionStore):
    def __init__(self, root: Path) -> None:
        self._root = root

    async def create_session(self, name: str) -> SessionMetadata:
        self._root.mkdir(parents=True, exist_ok=True)

        metadata = SessionMetadata(name=name)
        session = Session(metadata=metadata)
        with self._session_path(metadata.id).open("w", encoding="utf-8") as file:
            file.write(_encode_metadata(session) + "\n")
        return metadata

    async def list_sessions(self) -> list[SessionMetadata]:
        if not self._root.is_dir():
            return []

        sessions = [
            metadata
            for path in self._root.iterdir()
            if path.suffix == ".jsonl"
            if (metadata := _read_metadata_or_none(path)) is not None
        ]
        return sorted(sessions, key=lambda metadata: metadata.timestamp)

    async def get_session(self, session_id: SessionID) -> Session:
        session = _read_session(self._session_path(session_id))
        if session is None:
            raise ValueError(f"unknown session '{session_id}'")
        return session

    async def append(self, session: SessionID, message: Message | list[Message]) -> None:
        path = self._session_path(session)
        if _read_metadata(path) is None:
            raise ValueError(f"unknown session '{session}'")
        messages = [message] if isinstance(message, Message) else message
        with path.open("a", encoding="utf-8") as file:
            for item in messages:
                file.write(_encode_entry(SessionStoreEntry(message=item)) + "\n")

    def _session_path(self, session_id: SessionID) -> Path:
        return self._root / f"{session_id}.jsonl"


def _read_metadata(path: Path) -> SessionMetadata | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return _metadata(_decode(file.readline()))


def _read_metadata_or_none(path: Path) -> SessionMetadata | None:
    try:
        return _read_metadata(path)
    except (KeyError, TypeError, ValueError):
        return None


def _metadata(head: dict[str, Any]) -> SessionMetadata:
    if head.get("type") != "session":
        raise ValueError(f"session file does not start with a header: {head!r}")
    version = head.get("version")
    if version != _FORMAT_VERSION:
        raise ValueError(
            f"unsupported session format version {version!r}, expected {_FORMAT_VERSION}"
        )
    return SessionMetadata(
        name=head["name"],
        id=SessionID(UUID(head["id"])),
        timestamp=datetime.fromisoformat(head["timestamp"]),
    )


def _read_session(path: Path) -> Session | None:
    metadata = _read_metadata(path)
    if metadata is None:
        return None
    with path.open(encoding="utf-8") as file:
        next(file)
        messages = [_decode_entry(_decode(line)) for line in file if line.strip()]
    return Session(metadata=metadata, messages=messages)


def _encode_metadata(session: Session) -> str:
    return _encode(
        {
            "type": "session",
            "version": _FORMAT_VERSION,
            "name": session.metadata.name,
            "id": str(session.metadata.id),
            "timestamp": session.metadata.timestamp.isoformat(),
        }
    )


def _encode_entry(entry: SessionStoreEntry) -> str:
    return _encode(
        {
            "type": "message",
            "id": str(entry.id),
            "timestamp": entry.timestamp.isoformat(),
            "message": _encode_message(entry.message),
        }
    )


def _encode_message(message: Message) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": [_encode_block(block) for block in message.content],
        "tool_call_id": message.tool_call_id,
    }


def _encode_block(block: Block) -> dict[str, Any]:
    match block:
        case Thinking():
            return {
                "type": "thinking",
                "content": block.content,
                "signature": block.signature,
                "format": block.format,
            }
        case Text():
            return {"type": "text", "content": block.content}
        case ToolCall():
            return {
                "type": "tool_call",
                "name": block.name,
                "id": block.id,
                "arguments": block.arguments,
                "thinking_signature": block.thinking_signature,
            }
        case Image():
            return {"type": "image", "content_b64": block.content_b64}


def _decode_entry(log: dict[str, Any]) -> SessionStoreEntry:
    return SessionStoreEntry(
        id=SessionEntryID(UUID(log["id"])),
        timestamp=datetime.fromisoformat(log["timestamp"]),
        message=_decode_message(log["message"]),
    )


def _decode_message(raw: dict[str, Any]) -> Message:
    return Message(
        role=raw["role"],
        content=[_decode_block(block) for block in raw["content"]],
        tool_call_id=raw["tool_call_id"],
    )


def _decode_block(raw: dict[str, Any]) -> Block:
    match raw["type"]:
        case "thinking":
            return Thinking(
                content=raw["content"],
                signature=raw["signature"],
                format=raw["format"],
            )
        case "text":
            return Text(content=raw["content"])
        case "tool_call":
            return ToolCall(
                name=raw["name"],
                id=raw["id"],
                arguments=raw["arguments"],
                thinking_signature=raw["thinking_signature"],
            )
        case "image":
            return Image(content_b64=raw["content_b64"])
        case unknown:
            raise ValueError(f"unknown block type {unknown!r}")


def _encode(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _decode(line: str) -> dict[str, Any]:
    return json.loads(line)
