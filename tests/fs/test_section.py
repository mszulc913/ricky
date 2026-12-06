from ricky.fs import FilesSection, FileView, TempMount


class HiddenView(FileView):
    searched_from_above = False


async def empty() -> str:
    return ""


async def test_the_section_lists_each_described_mount_in_order() -> None:
    section = FilesSection(
        {
            "/notes.md": FileView(empty, "Your notes."),
            "/tmp": TempMount(),
            "/logs": HiddenView(empty, "Your logs."),
        }
    )

    rendered = await section.render()

    assert rendered == (
        "<files>\n"
        "/notes.md: Your notes.\n"
        "/logs: Your logs. A search of / leaves it out: give a path in /logs.\n"
        "</files>"
    )


async def test_mounts_without_a_description_give_no_section() -> None:
    section = FilesSection({"/tmp": TempMount(), "/view.md": FileView(empty)})

    rendered = await section.render()

    assert rendered == ""
