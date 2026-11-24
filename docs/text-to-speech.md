# Text to speech

Ricky speaks every answer through a text-to-speech provider. Two providers exist.
Piper runs on the robot and costs nothing. OpenRouter sends the text to a cloud
service that charges for each request. Ricky uses OpenRouter by default.

Set `tts.provider` to choose one. Run `ricky config` for each setting, its default,
and its current value.

A message is the text of an answer up to a tool call or the end of the answer. Ricky sends
each message in one request, and plays the audio while it arrives. The first sound starts
only after the model has written the full message. Set `tts.chunking` to `sentence` to send
each sentence as soon as the model writes it. The first sound then starts earlier, but the
voice can sound broken between sentences.

`tts.volume_boost` multiplies each sample of the speech. When a boosted sample goes above
0.8 of full scale, a soft limiter bends it down, so that loud peaks do not clip.

## Piper

Piper is an optional dependency, because it uses the GPL-3.0 license. Install it
with the `piper` extra, for example `uv sync --extra piper`. `uv sync` for
development and `ricky deploy` with `tts.provider` set to `piper` install it
automatically. Without it, Ricky stops at start and tells you to install it.

`tts.piper.voice` accepts a voice name from the
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) repository, such as
`en_US-lessac-low`. To use your own voice, set it to the path of a `.onnx` file. Put
the voice config next to it, with the same name and `.json` added.

A Piper voice speaks one language. Choose a voice in the language of the `language` setting,
such as `pl_PL-gosia-medium` for `pl`. With Piper, ricky does not change `language` when you
ask. Change it in `settings.json` and restart ricky.

```json
{
  "tts": {
    "provider": "piper",
    "piper": {
      "voice": "~/voices/ricky.onnx"
    }
  }
}
```

`ricky deploy --copy-settings` offers a local voice and its `.json` config for
`/home/pollen/.config/ricky/` on the robot, and changes the path in the robot's
settings to match.

Piper runs on the CPU of the robot. `tts.piper.threads` sets how many cores it can
use, so that wake word detection and listening do not lag. On Reachy Mini with Ricky
running, 2 threads are the fastest. Then `en_US-ryan-low` needs about 0.5 s to make
1 s of speech, and `en_US-ryan-medium` needs about 0.7 s.

Each Piper voice has its own license on its model card.

## OpenRouter

OpenRouter uses the same API key as the language model. To use another model, set
`tts.openrouter.model`. Set `tts.openrouter.voice` to a voice that the model supports.
