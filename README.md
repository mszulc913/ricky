# ricky

A home buddy living on a [Reachy Mini](https://pollen-robotics.com/reachy-mini/).

`ricky` is not an OpenClaw-style everything-assistant. It is small, it lives on
a shelf, and it is useful without trying to run your life.

Wake word → speech-to-text → LLM agent with tools → speech and motion on the robot.

> Work in progress. Everything here is subject to change.

## Development

```bash
uv sync
make check
```

## Running

On the robot:

```bash
uv run ricky run
```

Without one, on the microphone and speakers of the machine you are on:

```bash
uv run ricky local
```

Use headphones for this one: unlike the robot, a laptop offers no echo
cancellation, so open speakers let ricky hear its own voice, interrupt itself and
answer what it just said.

Without any audio hardware, typing instead of speaking (a line is a turn, and
typing while ricky answers interrupts it, the way speaking over it would):

```bash
uv run ricky local --text
```

Configuration comes from `RICKY_`-prefixed environment variables, read from the
environment or from the nearest `.env` file at or above the working directory,
grouped by concern (see `ricky/config.py`):

```bash
RICKY_API_URL=https://openrouter.ai/api/v1
RICKY_API_KEY=...
RICKY_LLM_MODEL=...
RICKY_STT_MODEL=...
RICKY_TTS_VOICE=en_paul_neutral
RICKY_WEB_SEARCH_PROVIDER=ddgs
RICKY_SESSION_TIMEOUT=120
RICKY_VOICE_WAKE_PHRASES="hey ricky,hej riki"
RICKY_AUDIO_INPUT_DEVICE=""    # substring of a device name, empty for the default
RICKY_AUDIO_OUTPUT_DEVICE=""   # the same, for the speaker
```
