# ricky

A home buddy living on a [Reachy Mini](https://pollen-robotics.com/reachy-mini/).

`ricky` is not an OpenClaw-style everything-assistant. It's just a good buddy.

> Work in progress.

## What ricky does

Say "hey ricky". It wakes, turns toward your voice, and listens.

> **Anna:** Hey ricky, remind me to take the pizza out in ten minutes.
>
> **ricky:** OK Anna, I will tell you at 18:40.

- Knows who's talking, [by voice](docs/speakers.md).
- Remembers facts and recent chats.
- Schedules reminders for you.
- Searches the web.
- Sees through camera.
- Changes its own settings: say "speak Polish", and it does.
- Reads its own logs when you ask how it's doing.
- Stops talking when you talk over it.
- Has a privacy mode: camera and mics off, no talking. While it sleeps, lift its left antenna or click **privacy on** in the dashboard. Lift it again or click **privacy off** to end it.

## Setup

Install the dependencies:

```bash
uv sync
```

Choose the API, the language, the chat models, the speech-to-text models and the voices:

```bash
uv run ricky setup
```

The setup lists the OpenRouter models, and you can listen to a voice before you choose it. It writes your choices to `~/.config/ricky/settings.json` (`$XDG_CONFIG_HOME/ricky/settings.json`).

You can also write the settings yourself:

```json
{
  "api": {"url": "https://openrouter.ai/api/v1", "key": "sk-or-..."},
  "llm": {"models": [{"model": "openai/gpt-5.6-luna", "providers": ["openai", "azure"]}]},
  "stt": {"models": [{"model": "mistralai/voxtral-mini-transcribe-3-0"}]},
  "tts": {
    "voices": [
      {
        "provider": "openrouter",
        "model": "elevenlabs/eleven-v4-turbo",
        "voice": "george",
        "emotion_tags": [
          "[excited]", "[playful]", "[curious]", "[thoughtful]", "[sad]", "[tired]",
          "[whispers]", "[laughs]", "[chuckles]", "[sighs]", "[short pause]"
        ]
      }
    ]
  }
}
```

ricky uses the first entry of `llm.models`, `stt.models` and `tts.voices`, and the rest as fallbacks.

Run `ricky config` to see all settings. You can also override some with environment variables, such as `RICKY_API_KEY`.

## Running on the robot

Install ricky on the robot and start it:

```bash
uv run ricky deploy --copy-settings
```

The robot needs `uv`. If your robot is not at `pollen@reachy-mini.local`, add `--target` or set `RICKY_TARGET`. ricky then starts with the robot. With `--copy-settings`, you choose which of your settings and files to copy.

After the install, the deploy checks the robot for [security](docs/security.md) risks, such as SSH password login, Bluetooth and open daemon ports. It asks before each fix.

To change the settings on the robot, run the setup there:

```bash
uv run ricky remote setup
```

`ricky remote` runs `setup`, `config`, `dashboard` or `backup` on the robot over SSH.

## Dashboard

`ricky deploy` also installs a dashboard on the robot. See live conversations, how fast ricky answers, what it remembers, the voices it knows, its backups, and how the robot is doing. Edit its memory and settings, and delete what you do not want it to keep. [Open it](docs/dashboard.md) from any device on your network.

![The Vitals page of the ricky dashboard](docs/images/dashboard.png)

## Persona

To personalize ricky, put a `RICKY.md` file next to `settings.json`. Write ricky's character, facts about your household, or how ricky must behave. ricky adds the file to the system prompt at the start of each conversation.

Your file replaces the default persona in [`ricky/RICKY.md`](ricky/RICKY.md), so start from a copy of it.

## Guides

- [Conversation](docs/conversation.md): wake ricky, interrupt it, and put it to sleep.
- [Wake word](docs/wake-word.md): choose how ricky hears "hey ricky", or train another phrase.
- [Text to speech](docs/text-to-speech.md): choose the voices.
- [Telemetry](docs/telemetry.md): send traces, metrics and logs to your own backend.
- [Speakers](docs/speakers.md): how ricky learns who speaks, and what it keeps about voices.
- [Motion](docs/motion.md): how ricky turns toward voices, and where you ask it to look.
- [Backups](docs/backups.md): back up ricky's memory and conversations, encrypted, and restore them.
- [Plugins](docs/plugins.md): give the model a new tool, with its own settings.
- [Security](docs/security.md): who can reach the robot, and what the deploy fixes.

## What ricky keeps and sends

ricky keeps your data in the `storage.root` directory (default `~/.local/share/ricky`) on the machine that runs it:

| Path | Content | Kept |
|---|---|---|
| `conversations` | The transcript of each conversation | Always |
| `memory` | Writable memory | Until ricky or you delete it |
| `jobs` | Scheduled jobs | Until a one-time job runs, or until ricky cancels the job |
| `recordings` | Your speech, only when `stt.recordings.enabled` is true | Up to `stt.recordings.max_megabytes` |
| `photos` | The photos that ricky took with the robot camera | Up to `photos.max_megabytes` |
| `speakers.db` | [Voiceprints](docs/speakers.md) of the people that ricky knows and of the voices that it heard. A voiceprint is a vector of 192 numbers, not audio | Unknown voices: the 1000 newest |

ricky keeps its own state in `$XDG_STATE_HOME/ricky` (default `~/.local/state/ricky`):

| Path | Content | Kept |
|---|---|---|
| `telemetry.db` | Spans for the dashboard | 14 days |
| `logs` | Logs | The last 4 MB |
| `job-history.jsonl` | When each reminder and background job ran, and its result | 90 days |

ricky sends your data to:

- **OpenRouter**: your speech, the conversation, your persona, memory, photos, and each answer to speak. Only [providers that keep no data](https://openrouter.ai/docs/guides/features/zdr) get it, and a model without one fails. To allow all providers, set `api.zero_data_retention` to false.
- **[Plugins](docs/plugins.md)**: the queries of their tools, to the services in their settings, such as a web search provider.

Choose only providers that you trust.

While ricky sleeps, the [wake word engine](docs/wake-word.md) decides which audio goes to OpenRouter. In privacy mode, no audio goes out.

## Development

```bash
uv sync
make check
```
