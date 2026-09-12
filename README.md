# ricky

A home buddy living on a [Reachy Mini](https://pollen-robotics.com/reachy-mini/).

`ricky` is not an OpenClaw-style everything-assistant. It's just a good buddy.

> Work in progress.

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

You can debug and test without a physical robot:

```bash
uv run ricky local
```

Use headphones for this one: unlike the robot, a laptop offers no echo
cancellation, so open speakers let ricky hear its own voice, interrupt itself and
answer what it just said.

You can also run it in the text mode, typing instead of speaking (a line is a turn, and
typing while ricky answers interrupts it, the way speaking over it would):

```bash
uv run ricky local --text
```

Configuration comes from `RICKY_`-prefixed environment variables, read from the
environment or from the nearest `.env`. Copy `.env.example` and fill it to your needs.
