from collections.abc import Mapping

from ricky.fs.mount import Mount


class FilesSection:
    name = "files"

    def __init__(self, mounts: Mapping[str, Mount]) -> None:
        self._mounts = mounts

    async def render(self) -> str:
        descriptions = {
            point: mount_description(point, mount) for point, mount in self._mounts.items()
        }
        entries = [f"{point}: {text}" for point, text in descriptions.items() if text is not None]
        if not entries:
            return ""
        return "\n".join(["<files>", *entries, "</files>"])


def mount_description(point: str, mount: Mount) -> str | None:
    if mount.description is None or mount.searched_from_above:
        return mount.description
    return f"{mount.description} A search of / leaves it out: give a path in {point}."
