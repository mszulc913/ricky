# Ricky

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

```bash
uv run ricky run
```

Configuration comes from `RICKY_`-prefixed environment variables (see `ricky/config.py`):

```bash
RICKY_API_URL=https://openrouter.ai/api/v1
RICKY_API_KEY=...
RICKY_MODEL=...
```
