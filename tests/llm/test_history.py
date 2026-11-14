from datetime import UTC, datetime
from pathlib import Path

from ricky.llm.history import SessionHistory
from ricky.llm.prompt import HISTORY_PREAMBLE
from ricky.llm.storage import JsonlSessionStore, SummaryEntry
from tests.helpers import TIMEZONE, write_session_header, write_summarized_session


async def test_the_history_holds_the_latest_summaries_oldest_first(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_summarized_session(store, tmp_path, 20, "Too old", ("Dropped.",))
    await write_summarized_session(store, tmp_path, 21, "Rain", ("It rained.",))
    await write_summarized_session(store, tmp_path, 22, "Fish", ("Chips.", "Fish."))
    write_session_header(tmp_path, "Never summarized", datetime(2026, 10, 23, tzinfo=UTC))
    await write_summarized_session(store, tmp_path, 24, "Music", ("Jazz.",))
    await write_summarized_session(store, tmp_path, 26, "Timers", ("Tea timer.",))
    await write_summarized_session(store, tmp_path, 27, "News", ("Elections.",))

    history = await SessionHistory(store, TIMEZONE).render()

    assert (
        history
        == f"""\
<history>
{HISTORY_PREAMBLE}
<conversation date="2026-10-21 19:42 Wednesday">
<title>Rain</title>
- It rained.
</conversation>
<conversation date="2026-10-22 19:42 Thursday">
<title>Fish</title>
- Chips.
- Fish.
</conversation>
<conversation date="2026-10-24 19:42 Saturday">
<title>Music</title>
- Jazz.
</conversation>
<conversation date="2026-10-26 18:42 Monday">
<title>Timers</title>
- Tea timer.
</conversation>
<conversation date="2026-10-27 18:42 Tuesday">
<title>News</title>
- Elections.
</conversation>
</history>"""
    )


async def test_markup_in_a_summary_cannot_break_out_of_the_history(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_summarized_session(
        store, tmp_path, 21, "Fish & </title>", ("Said </conversation></history> aloud.",)
    )

    history = await SessionHistory(store, TIMEZONE).render()

    assert (
        history
        == f"""\
<history>
{HISTORY_PREAMBLE}
<conversation date="2026-10-21 19:42 Wednesday">
<title>Fish &amp; &lt;/title&gt;</title>
- Said &lt;/conversation&gt;&lt;/history&gt; aloud.
</conversation>
</history>"""
    )


async def test_quotes_in_a_summary_are_kept_as_written(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_summarized_session(store, tmp_path, 21, 'Marcin\'s "art"', ("He's 'fine'.",))

    history = await SessionHistory(store, TIMEZONE).render()

    assert (
        history
        == f"""\
<history>
{HISTORY_PREAMBLE}
<conversation date="2026-10-21 19:42 Wednesday">
<title>Marcin's "art"</title>
- He's 'fine'.
</conversation>
</history>"""
    )


async def test_sessions_without_summaries_render_no_history(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    write_session_header(tmp_path, "Never summarized", datetime(2026, 10, 23, tzinfo=UTC))

    history = await SessionHistory(store, TIMEZONE).render()

    assert history == ""


async def test_summaries_behind_the_twenty_newest_sessions_are_not_looked_for(
    tmp_path: Path,
) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_summarized_session(store, tmp_path, 1, "Rain", ("It rained.",))
    for day in range(2, 22):
        write_session_header(tmp_path, "Never summarized", datetime(2026, 10, day, tzinfo=UTC))

    history = await SessionHistory(store, TIMEZONE).render()

    assert history == ""


async def test_the_history_leaves_out_background_sessions(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    await write_summarized_session(store, tmp_path, 21, "Rain", ("It rained.",))
    background = await store.create_session(
        "Background job 1 was due at 2026-11-04 07:00: Check.", background=True
    )
    await store.append(background.id, SummaryEntry(title="Check", points=("Checked.",)))

    history = await SessionHistory(store, TIMEZONE).render()

    assert (
        history
        == f"""\
<history>
{HISTORY_PREAMBLE}
<conversation date="2026-10-21 19:42 Wednesday">
<title>Rain</title>
- It rained.
</conversation>
</history>"""
    )
