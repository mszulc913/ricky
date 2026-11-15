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

You can also run it in the text mode, typing instead of speaking (a line is a turn):

```bash
uv run ricky local --text
```

In this mode ricky does not speak. It writes each answer to the log, in a `completion text` line.

## Configuration

### Settings file
Configuration settings live in `settings.json` under your config directory:
`$XDG_CONFIG_HOME/ricky/settings.json` (typically `~/.config/ricky/settings.json`).
Run `ricky config` for the full list of settings with descriptions, defaults and current values.
`ricky default-config` prints a JSON with default values.
When you ask, ricky changes some settings itself, such as `language` ("speak Polish"),
and saves them to `settings.json`.

The following settings can be supplied through environment variables (they take
precedence over the settings file): `RICKY_API_URL`, `RICKY_API_KEY`,
`RICKY_DASHBOARD_TOKEN`.

### RICKY.md
You can personalize ricky's system prompt with the `RICKY.md` file
(`$XDG_CONFIG_HOME/ricky/RICKY.md`, typically `~/.config/ricky/RICKY.md`).
`ricky` reads it at the start of each conversation and injects it into the system
prompt. Use it to set ricky's character, record facts about your household, or direct how ricky
behaves. Without the file, ricky uses the default persona in
[`ricky/llm/RICKY.md`](ricky/llm/RICKY.md). Your file replaces the default completely, so
start from a copy of it. An empty file gives ricky no persona.

`ricky deploy` keeps the robot's settings. Pass `--copy-settings` to select each
setting and the persona file to copy to the robot.

### Wake word
Say "hey ricky" to start a conversation; your first sentence can follow in the same breath.
Then talk without the wake word until you tell ricky to sleep, or until no one speaks for about
two minutes. The default
`openwakeword+transcript` engine listens with the bundled `ricky/voice/wake/hey_ricky.onnx`
model. A model score at or above `wake.trusted_threshold` wakes ricky at once. For a lower score,
ricky sends the 2 s of audio that the model fired on to the speech-to-text model, and wakes only if
one of `wake.phrases` is in that transcript. On first start it downloads two
openWakeWord feature models into `~/.cache/ricky`.
The speech-to-text model hears in `language`, so with `pl` it can write "hey ricky" as
"hej riki". Add that form to `wake.phrases`.

For another phrase, train an [openWakeWord](https://github.com/dscripka/openWakeWord) model
and set `wake.model`; `ricky deploy --copy-settings` offers the file for the robot:

```json
{"wake": {"model": "/home/me/.config/ricky/hey_computer.onnx"}}
```

`ricky wake-record <dir>` records training clips through the robot's microphone into
`<dir>/{positive,negative,ambient}`. The terminal guides you. With the VAD (voice activity
detector) on, a take keeps only your speech; with it off, a take keeps raw sound until you press
Enter. `ambient` is quiet room tone, which the trainer keeps as a separate negative source.

Set `wake.engine` to `openwakeword` to wake on the model alone, with no speech-to-text call.
Set it to `transcript` to skip the model: ricky then matches `wake.phrases` in
the speech-to-text output, at one speech-to-text call per utterance heard outside a
conversation.

### Text to speech
See [docs/text-to-speech.md](docs/text-to-speech.md) to choose a provider and a voice.

## Dashboard

The dashboard shows the wait to first sound, conversations, recordings, memory, scheduled jobs, machine health, and settings.
The System tab samples CPU, memory, and temperature every 30 s and keeps the last
24 hours in memory. Start it on the robot with `uv run ricky dashboard`.

The Recordings tab plays the newest 200 utterances that the speech-to-text model transcribed,
with their transcripts. Use it to find out why ricky misheard you. ricky records nothing until you set
`stt.recordings.enabled` to true. Outside a conversation, it keeps each utterance only with the
`transcript` wake engine. It does not keep an utterance when the
transcription fails. ricky writes a WAV and a JSON file for each recording to
`$XDG_DATA_HOME/ricky/recordings`. When the recordings use more than
`stt.recordings.max_megabytes`, ricky deletes the oldest. It always keeps the newest recording.
In the Conversations tab, a spoken message has one `play` and one `open` for each utterance
that ricky merged into it. `open` shows the recording in the Recordings tab. New messages appear within about a second. If the stream
stops, the tab updates every 10 s.

The first start writes a token to `settings.json`, and
`ricky dashboard --show-token` prints it. Open `https://<robot-ip>:8080` from the
same network, accept the self-signed certificate, and enter the token. A request
on port 80 redirects to the TLS port. Set `dashboard.http_port` to change that
port. `ricky dashboard --rotate-token` replaces the token and signs out every
device.

`ricky deploy` installs `ricky.service` and `ricky-dashboard.service`. Set
`dashboard.enabled` to false to deploy without the dashboard.

## Telemetry

ricky stores spans in `$XDG_DATA_HOME/ricky/telemetry.db` for the dashboard and
deletes spans after 14 days. `telemetry.local_storage` is true by default. Set it
to false to turn local storage off.

ricky can also export [OpenTelemetry](https://opentelemetry.io/) traces, metrics,
and logs to any backend that accepts OTLP. List each endpoint in
`telemetry.exporters`:

```json
{
  "telemetry": {
    "exporters": [
      {
        "endpoint": "http://192.168.1.14:4318",
        "protocol": "http",
        "headers": {"authorization": "Bearer <token>"},
        "signals": ["traces", "metrics", "logs"]
      }
    ]
  }
}
```

Spans follow the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/).
ricky makes a separate trace for each response. That trace has a span link to each utterance and
notice that the response answers.
