from collections.abc import Mapping

from ricky.fs.mount import Mount


class FilesSection:
    name = "files"

    def __init__(self, mounts: Mapping[str, Mount]) -> None:
        self._mounts = mounts

    async def render(self) -> str:
        entries = [
            _entry(point, mount) for point, mount in self._mounts.items() if mount.description
        ]
        if not entries:
            return ""
        return "\n".join(["<files>", *entries, "</files>"])


def _entry(point: str, mount: Mount) -> str:
    entry = f"{point}: {mount.description}"
    if mount.searched_from_above:
        return entry
    return f"{entry} A search of / leaves it out: give a path in {point}."
