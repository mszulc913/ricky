from datetime import date
from typing import Annotated

from pydantic import Field

from ricky.durable import READ_ERRORS
from ricky.plugins.memory.memory import MEMORY, PinnedMemory, PinnedMemoryMount
from ricky.plugins.memory.notes import Note, Notes, NotesFile
from ricky.plugins.memory.topics import TopicNotFoundError, Topics, TopicsMount
from ricky.sdk import (
    EditRefusedError,
    Plugin,
    PluginSettings,
    Ricky,
    StaticSystemPromptSection,
    ToolError,
)

__all__ = [
    "MEMORY",
    "EditRefusedError",
    "Note",
    "Notes",
    "NotesFile",
    "PinnedMemory",
    "PinnedMemoryMount",
    "TopicNotFoundError",
    "Topics",
    "TopicsMount",
    "plugin",
]

MEMORY_GUIDE = """\
<memory-guide>
You keep three stores. A change shows in your prompt from the next conversation on.
Pinned memory: what is true for good and shapes every reply.
Notes: what is true or matters only for a while, such as a plan, a deadline, a follow-up, or \
that someone is ill this week. Your prompt shows your notes in every conversation, so you \
know them without a search. When you know the last day a note matters, set it. Bring up \
the notes that are due now early. When a note is due or the conversation touches it, act on \
it without being asked: ask the follow-up, give the reminder, or do the task. \
Complete a note in the same turn it is done, no longer applies, or is replaced.
Topics: anything you want to keep and look up later, such as what you know about a person \
or a project, a list, or a scratchpad.
</memory-guide>"""

_TOOL_ERRORS = (EditRefusedError, *READ_ERRORS)


def setup(ricky: Ricky[PluginSettings]) -> None:
    pinned = PinnedMemory(ricky.storage)
    notes = Notes(ricky.storage, ricky.timezone, now=ricky.now)
    topics = Topics(ricky.storage, ricky.timezone)
    ricky.system_prompt_section(StaticSystemPromptSection("memory-guide", MEMORY_GUIDE))
    ricky.system_prompt_section(pinned)
    ricky.system_prompt_section(notes)
    ricky.system_prompt_section(topics)
    ricky.mount("pinned.md", PinnedMemoryMount(pinned))
    ricky.mount("topics", TopicsMount(topics))

    @ricky.tool
    async def add_note(
        text: Annotated[
            str,
            Field(
                description=(
                    "One line. Use absolute dates (YYYY-MM-DD), with your best guess when a date "
                    "is unsure."
                )
            ),
        ],
        due: Annotated[
            date | None,
            Field(
                description=(
                    "The day to act on the note or bring it up. Leave it out when there is none."
                )
            ),
        ] = None,
        expires: Annotated[
            date | None,
            Field(
                description=(
                    "The last day the note matters. Leave it out to keep it until you complete it."
                )
            ),
        ] = None,
    ) -> str:
        """Save a note for your future self. Say who it is about and the next step, if there is
        one. To change a note, complete it and add a new one."""
        try:
            note = notes.add(text, due=due, expires=expires)
        except _TOOL_ERRORS as e:
            raise ToolError(str(e)) from None
        return f"Added note {note.id}."

    @ricky.tool
    async def complete_note(
        id: Annotated[int, Field(description="The number in square brackets before the note.")],  # noqa: A002
    ) -> str:
        """Close one of your notes."""
        try:
            notes.complete(id)
        except _TOOL_ERRORS as e:
            raise ToolError(str(e)) from None
        return f"Completed note {id}."


plugin = Plugin(MEMORY, "Pinned memory, notes and topics.", setup, PluginSettings)
