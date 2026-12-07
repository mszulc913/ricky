# Text to speech

Set `tts.provider` to choose how ricky speaks. `openrouter`, the default, sends the text to a cloud service that charges for each request. `piper` runs on the robot and costs nothing.

ricky starts to speak a message only after the model has written all of it. A message is the text of an answer up to a tool call or the end of the answer. To start sooner, set `tts.chunking` to `sentence`. The voice can then sound broken between sentences.

To make the voice louder, increase `tts.volume_boost`.

## Piper

Piper uses the GPL-3.0 license, so it is an optional dependency. `uv sync` installs it for development. `ricky deploy` installs it when `tts.provider` is `piper`. To install it in other cases, run `uv sync --extra piper`.

Set `tts.piper.voice` to a voice name from the
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) repository, such as
`en_US-lessac-low`. To use your own voice, set it to the path of a `.onnx` file. Put
the voice config next to it, with the same name and `.json` added.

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

A Piper voice speaks one language. Choose a voice in your `language`, such as `pl_PL-gosia-medium` for `pl`. ricky cannot change the language when you ask. Change `language` in `settings.json` and restart ricky.

`ricky deploy --copy-settings` copies a local voice and its config to the robot, and changes the path in the robot's settings.

Piper shares the robot's CPU with wake word detection and listening. To keep them from lagging, limit Piper with `tts.piper.threads`. On Reachy Mini, 2 threads are the fastest. Then `en_US-ryan-low` needs about 0.5 s to make 1 s of speech, and `en_US-ryan-medium` needs about 0.7 s.

Check the license of each Piper voice on its model card.

## OpenRouter

Set `tts.openrouter.model` and a `tts.openrouter.voice` that the model supports. OpenRouter uses the same API key as the chat model.

To let ricky change how its voice sounds, set `tts.emotion_tags` to the tags that the model reads, such as `[laughs]` or `[whispers]` for `elevenlabs/eleven-v4-turbo`. ricky lists them in the system prompt. A model without tags speaks the brackets aloud, so empty the list when you change to such a model.

ricky tells the provider to speak in `language`, so a short answer such as "Tak." does not get a wrong accent. ElevenLabs, xAI, Speechify, HeyGen and AssemblyAI use it. Other providers, such as Mistral, take the language from the voice. If a model rejects the language, for example `elevenlabs/eleven-flash-v2`, set `tts.openrouter.send_language` to `false`.
