# ricky

A home buddy living on a [Reachy Mini](https://pollen-robotics.com/reachy-mini/).

`ricky` is not an OpenClaw-style everything-assistant. It's just a good buddy.

> Work in progress.

## What ricky does

Say "hey ricky", and ricky wakes. A wake word model on the robot listens while ricky sleeps. The robot's microphones find the direction of your voice, and ricky turns toward you.

A voice activity model on the robot finds the end of each sentence. A speech-to-text model on OpenRouter writes down the sentence. ricky also knows who spoke it, from a voice that it [learned](docs/speakers.md). The chat model answers, and a text-to-speech voice speaks the answer. Speak while ricky answers to interrupt it.

> **Anna:** Hey ricky, remind me to take the pizza out in ten minutes.
>
> **ricky:** OK Anna, I will tell you at 18:40.

ricky remembers facts and recent conversations, and wakes by itself for a reminder. It searches the web and checks the weather. Ask ricky to look at something, and it turns its body there and takes a photo with the robot camera. It changes some of its own settings: say "speak Polish", and ricky speaks Polish from then on. Ask ricky how it is, and it reads its own logs.

To keep a room private, put ricky in privacy mode. While it sleeps, lift its left antenna, or click **privacy on** in the dashboard header. ricky plays a falling tone and holds its right antenna up. In privacy mode, the robot camera and microphones are off, and ricky does not speak. Reminders and background jobs still run, and ricky speaks the waiting reminders when privacy mode ends. To end it, lift the left antenna again, or click **privacy off**. Privacy mode stays on after a restart.

## Setup

Install the dependencies:

```bash
uv sync
```

Choose the API, the language, the chat models, the speech-to-text models and the voices:

```bash
uv run ricky setup
```

The setup lists the OpenRouter models, and you can listen to a voice before you choose it. Before it saves, it sends a short request to each new model and shows the changes. It writes them to `~/.config/ricky/settings.json` (`$XDG_CONFIG_HOME/ricky/settings.json`). When settings exist, a menu shows them, and you change only the parts that you select. Choose chat models that accept images, because ricky sends them the camera photos.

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

ricky uses the first entry of `llm.models`, `stt.models` and `tts.voices`. When it fails, ricky tries the next entry. `providers` limits a chat model to these OpenRouter providers, in this order.

Run `ricky config` to see all settings. You can also override some with environment variables, such as `RICKY_API_KEY`.

## Running on the robot

Install ricky on the robot and start it:

```bash
uv run ricky deploy --copy-settings
```

The robot needs `uv`. If your robot is not at `pollen@reachy-mini.local`, add `--target` or set `RICKY_TARGET`. ricky then starts with the robot. With `--copy-settings`, you choose which of your settings and files to copy. Without it, a deploy keeps the robot's settings.

After the install, the deploy checks the robot for security risks, and asks before each fix. If you answer no, the next deploy asks again. The deploy can:

- Change Pollen's default SSH password, copy your SSH key to the robot, and turn off SSH password login. If your password is not Pollen's default, password login stays on at `10.42.0.1`. The robot has this address when it loses its Wi-Fi and starts its own hotspot.
- Turn off Bluetooth. With the PIN on the robot's label, anyone in range can move the robot to another Wi-Fi.
- Delete the robot's Hugging Face token. With this token, anyone with your Hugging Face account can watch the camera, hear the microphone and install code on the robot from the internet.

The deploy also warns about a Reachy Mini daemon older than 1.14.0, and about an OpenRouter key without a credit limit. With `--local`, the deploy skips the SSH checks.

To turn Bluetooth on again, for example to set the Wi-Fi from Pollen's app, run on the robot:

```bash
sudo rm /etc/systemd/system/reachy-mini-bluetooth.service.d/ricky.conf
sudo systemctl daemon-reload
sudo systemctl start reachy-mini-bluetooth
```

To turn SSH password login on again, delete `/etc/ssh/sshd_config.d/ricky.conf` and run `sudo systemctl reload ssh`.

To change the settings on the robot, run the setup there:

```bash
uv run ricky remote setup
```

`ricky remote` runs `setup`, `config`, `dashboard` or `backup` on the robot over SSH. When you listen to a voice, ricky stops on the robot. After the save, the setup starts ricky again, or asks to restart it.

## Dashboard

`ricky deploy` also installs a dashboard on the robot. Use it to see how fast ricky answers, your conversations, recordings, the voices it knows, memory, and the health of the robot. [Open the dashboard](docs/dashboard.md) from any device on your network.

![The Vitals page of the ricky dashboard](docs/images/dashboard.png)

## Persona

To personalize ricky, put a `RICKY.md` file next to `settings.json`. Write ricky's character, facts about your household, or how ricky must behave. ricky adds the file to the system prompt at the start of each conversation.

Your file replaces the default persona in [`ricky/RICKY.md`](ricky/RICKY.md), so start from a copy of it. An empty file gives ricky no persona.

## Guides

- [Conversation](docs/conversation.md): wake ricky, interrupt it, and put it to sleep.
- [Wake word](docs/wake-word.md): choose how ricky hears "hey ricky", or train another phrase.
- [Text to speech](docs/text-to-speech.md): choose the voices.
- [Telemetry](docs/telemetry.md): send traces, metrics and logs to your own backend.
- [Speakers](docs/speakers.md): how ricky learns who speaks, and what it keeps about voices.
- [Motion](docs/motion.md): how ricky turns toward voices, and where you ask it to look.
- [Backups](docs/backups.md): back up ricky's memory and conversations, encrypted, and restore them.
- [Plugins](docs/plugins.md): give the model a new tool, with its own settings.

## What ricky keeps and sends

ricky keeps your data in the `storage.root` directory (default `~/.local/share/ricky`) on the machine that runs it:

| Path | Content | Kept |
|---|---|---|
| `conversations` | The transcript of each conversation | Always |
| `memory` | What ricky remembers | Until ricky or you delete it |
| `jobs` | Scheduled jobs | Until a one-time job runs, or until ricky cancels the job |
| `recordings` | Your speech, only when `stt.recordings.enabled` is true | Up to `stt.recordings.max_megabytes` |
| `photos` | The photos that ricky took with the robot camera | Up to `photos.max_megabytes` |
| `speakers.db` | [Voiceprints](docs/speakers.md) of the people that ricky knows and of the voices that it heard. A voiceprint is a vector of 192 numbers, not audio | Unknown voices: the 1000 newest. The rest: until a new speaker model |

ricky keeps its own state in `$XDG_STATE_HOME/ricky` (default `~/.local/state/ricky`):

| Path | Content | Kept |
|---|---|---|
| `telemetry.db` | Spans for the dashboard | 14 days |
| `logs` | Logs | The last 4 MB |
| `job-history.jsonl` | When each reminder and background job ran, and its result | 90 days |
| `privacy` | Whether privacy mode is on | Always |

ricky also keeps these files:

| Path | Content | Kept |
|---|---|---|
| `~/.local/share/ricky-before-restore-<time>` | The files that a [restore](docs/backups.md) replaced | Until you delete it |
| `~/.cache/ricky` | Voice activity, wake word, speaker and Piper models, downloaded at first start | Always |

ricky sends to OpenRouter what you say in a conversation, the conversation with your persona, its memory and its photos, and each answer to speak. OpenRouter sends these requests only to [providers that keep no data](https://openrouter.ai/docs/guides/features/zdr), and a model without such a provider fails. To allow all providers, set `api.zero_data_retention` to false. While ricky sleeps, the [wake word engine](docs/wake-word.md) decides which audio goes to OpenRouter. In privacy mode, no audio goes out. The web tools send their queries to `plugins.web.search_provider` and `plugins.web.fetch_provider`, and the weather tool sends its queries to [MeteoGate](https://meteogate.eu/). ricky sends telemetry only to the [endpoints that you set](docs/telemetry.md), and encrypted [backups](docs/backups.md) only to the destinations that you set.

## Development

```bash
uv sync
make check
```
