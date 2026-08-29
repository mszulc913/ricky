# Ricky

An AI assistant controlling [reachy-mini](https://reachymini.net/).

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
