class MemoryRefusedError(Exception): ...


def apply_edit(text: str, text_to_replace: str, new_text: str) -> str:
    if not text_to_replace and not new_text:
        raise MemoryRefusedError("text_to_replace and new_text are both empty")
    if not text_to_replace:
        separator = "\n" if text and not text.endswith("\n") else ""
        return f"{text}{separator}{new_text}"
    match text.count(text_to_replace):
        case 0:
            raise MemoryRefusedError("text_to_replace was not found")
        case 1:
            before, _, after = text.partition(text_to_replace)
            return f"{before}{new_text}{after}" if new_text else _delete(before, after)
        case count:
            raise MemoryRefusedError(
                f"text_to_replace occurs {count} times; include more text to make it unique"
            )


def _delete(before: str, after: str) -> str:
    if not before or before.endswith("\n"):
        if after.startswith("\n"):
            return before + after[1:]
        if not after:
            return before.removesuffix("\n")
    return before + after
