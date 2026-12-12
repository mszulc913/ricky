# Wake word

ricky wakes when it hears "hey ricky". It listens for the wake word only while it sleeps.

## Choosing an engine

Set `wake.engine` to choose how ricky hears the wake word. The engines differ in cost and in the audio that goes to OpenRouter.

`openwakeword+transcript` is the default. A wake word model, [`hey_ricky.onnx`](../ricky/voice/wake/hey_ricky.onnx), listens on the machine that runs ricky. When the model score is below `wake.trusted_threshold`, ricky sends 2 s of audio to the speech-to-text model. ricky then wakes only if the transcript has one of `wake.phrases`.

`openwakeword` uses the model alone. No audio goes to OpenRouter until ricky wakes.

`transcript` uses no model. ricky sends each sentence that it hears while it sleeps to the speech-to-text model, and looks for `wake.phrases`. This costs one speech-to-text call per sentence.

If ricky misses the wake word, keep `stt.silence_seconds` at 1 s or more. ricky ignores the model score after a sentence ends, and the score is highest a short time after the phrase.

The speech-to-text model hears in `language`, so it can spell the phrase differently, for example "hej riki" in `pl`. Add each spelling for your language to `wake.phrases`. The defaults cover `pl`.

## Your own wake word

To use another phrase, train an [openWakeWord](https://github.com/dscripka/openWakeWord) model. Then set `wake.model` and `wake.phrases`:

```json
{"wake": {"model": "/home/me/.config/ricky/hey_computer.onnx", "phrases": ["hey computer"]}}
```

`ricky deploy --copy-settings` copies the model to the robot.

To record training clips through the robot's microphone, run `ricky wake-record <dir>`. ricky stops on the robot while you record. To record through the microphone of this computer, run `ricky wake-record --local <dir>`.
