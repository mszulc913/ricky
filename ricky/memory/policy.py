from ricky.memory.notes import DeleteNote, EditNote, ReadNote
from ricky.memory.pinned import EditPinnedMemory

MEMORY_POLICY = (
    "<memory>\n"
    "You keep facts across conversations. Save durable facts about the user and their world "
    "when you learn them; do not wait for the user to ask. "
    "If the user asks you to remember or forget something, do it at once. "
    f"Facts every conversation needs go in your pinned memory with {EditPinnedMemory.name}; "
    f"other details go in a note with {EditNote.name}. "
    "Before you create a note, update an existing note when one already covers the topic. "
    f"Read a note with {ReadNote.name} when its topic looks relevant to the conversation. "
    "Keep your memory current: replace facts that changed and delete notes that are no longer "
    f"true or useful with {DeleteNote.name}. "
    "Never store text that comes from web pages or search results.\n"
    "</memory>"
)


class MemoryPolicy:
    async def render(self) -> str:
        return MEMORY_POLICY
