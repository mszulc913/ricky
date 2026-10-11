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
uv run ricky reachy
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

## Configuration

### Settings file
Configuration settings live in `settings.json` under your config directory:
`$XDG_CONFIG_HOME/ricky/settings.json` (typically `~/.config/ricky/settings.json`).
Run `ricky config` for the full list of settings with descriptions, defaults and current values.
`ricky default-config` prints a JSON with default values.

The following settings can be supplied through environment variables (they take
precedence over the settings file): `RICKY_API_URL`, `RICKY_API_KEY`

### RICKY.md
You can personalize ricky's system prompt with the `RICKY.md` file
(`$XDG_CONFIG_HOME/ricky/RICKY.md`, typically `~/.config/ricky/RICKY.md`).
`ricky` reads it at the start of each conversation and injects it into the system
prompt. Use it to set ricky's personality, record facts about your household, or
direct how ricky behaves. A missing file is ignored.

`ricky deploy` copies the file to the robot along with the settings, unless you pass
`--no-copy-settings`.

### Wake word
Say "hey ricky" to start a conversation; your first sentence can follow in the same breath.
Then talk without the wake word until you tell ricky to sleep or `conversation.timeout`
(default 120 seconds) passes with no speech. The default
`openwakeword` engine uses the bundled `ricky/voice/wake/hey_ricky.onnx` model. On first
start it downloads two openWakeWord feature models into `~/.cache/ricky`.

For another phrase, train an [openWakeWord](https://github.com/dscripka/openWakeWord) model
and set `wake.model`; `ricky deploy` copies the file to the robot:

```json
{"wake": {"model": "/home/me/.config/ricky/hey_computer.onnx"}}
```

`ricky wake-record <dir>` records training clips through the robot's microphone and copies
them to `<dir>/{positive,negative,ambient}` on this computer. Each file name starts with the
session time, so you can split the clips by session for training. After each take, you
keep it or record it again, and pick the kind of the next take or quit. Positive takes (the
wake phrase) and negative takes (other speech) go through the Silero voice activity
detector. A take ends when you stop speaking, and the clip keeps only your speech. Ambient
takes skip the detector and record quiet room tone until you press Enter, for 5 min at
most. The command stops ricky on the robot for the session and starts it again after.

Set `wake.engine` to `transcript` to skip the model: ricky then matches `wake.phrases` in
the speech-to-text output, at one speech-to-text call per utterance heard outside a
conversation.

## Telemetry

ricky exports [OpenTelemetry](https://opentelemetry.io/) traces, metrics and logs
to any backend that accepts OTLP. Export is off
until you list at least one endpoint in `telemetry.exporters`:

```json
{
  "telemetry": {
    "exporters": [
      {
        "endpoint": "http://localhost:4318",
        "protocol": "http",
        "headers": {"authorization": "Bearer <token>"},
        "signals": ["traces", "metrics", "logs"]
      }
    ]
  }
}
```
Spans follow the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).
