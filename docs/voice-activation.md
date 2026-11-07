# Voice activation

`VoiceInput` (`ricky/input/voice.py`) owns the microphone: it reads one frame, asks the
VAD whether the frame is speech, and acts on the conversation state. `Conversation`
(`ricky/conversation/conversation.py`) owns that state.

## Detecting speech

`SileroVAD` (`ricky/voice/vad.py`) runs the Silero VAD v6.2.3 model, which its first
start downloads into `~/.cache/ricky`. It scores each frame and uses two thresholds. Speech
starts when the score reaches `stt.vad_threshold` and ends only when it
drops below `stt.vad_release_threshold`. Soft syllables in the middle
of a sentence score between the two, so they do not split the utterance. An utterance
ends after `stt.silence_seconds` of frames that are not speech. On the Reachy Mini, the
VAD listens to the microphone channel `audio.vad_channel`. Speech-to-text and the wake
word always hear channel 0, the beam that the microphone array cleans of noise.
Run `ricky config` for the value of each setting.

## Conversation states

`Conversation` is always in one of three states. Each of its methods changes the state
at once, so `VoiceInput` always reads the current state. The deadline is the time the
session expires; every wake, submit and keep-alive moves it to now plus
`conversation.timeout`.

- `IDLE`: the session is closed.
- `LISTENING`: the session is open, and no turn runs.
- `RESPONDING`: a turn runs. After the deadline, it gets `conversation.turn_grace`
  more seconds, and then it is cut off.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: wake word
    IDLE --> RESPONDING: wake word with a sentence
    LISTENING --> LISTENING: speech keeps the session alive
    LISTENING --> RESPONDING: sentence submitted
    LISTENING --> IDLE: timeout
    RESPONDING --> LISTENING: answer finished
    RESPONDING --> LISTENING: barge-in
    RESPONDING --> IDLE: sleep tool or timeout
```

`wake()` sets the deadline, moving `IDLE` to `LISTENING`. `submit()` cancels a running
turn and queues the next one, moving to `RESPONDING`. One worker task runs the turns and
closes the sessions in order. So a new turn starts only after the cancelled one has
stopped. A finished turn extends the deadline. The `sleep` tool ends
the turn with `EndSession`, which closes the session and returns to `IDLE`.

## Hearing the wake word

`VoiceInput` runs one of three detectors from `ricky/voice/wake/` while idle. `wake.engine`
selects it:

- `TranscriptWakeDetector` (`transcript`) transcribes each idle utterance and matches
  `wake.phrases`. When words follow the phrase it returns the whole transcript as the
  sentence, and `VoiceInput` submits it at once; a bare phrase returns an empty
  sentence and only wakes. This costs one speech-to-text call per idle utterance.
- `OpenWakeWordDetector` (`openwakeword`) scores the raw audio against `wake.model`, but
  only while the utterance is open. When speech starts, it also scores the 1.5 s of
  audio before it, so a VAD that starts late does not cut off the phrase. In silence the
  model does not run. It returns an empty
  sentence, so `VoiceInput` records the rest of the utterance and submits the
  transcript, which carries the wake phrase as the speech-to-text heard it. Before
  submitting, `VoiceInput` checks the transcript against `wake.phrases`. A transcript
  that does not start with one of them, or whose remainder is shorter than
  `wake.min_remainder_len`, is dropped, so a bare wake word or a hallucinated transcript
  starts no turn. The detector downloads `melspectrogram.onnx` and `embedding_model.onnx`
  into `~/.cache/ricky` on its first start. The model score usually peaks a short time
  after the phrase. A `stt.silence_seconds` shorter than 1 s can close the utterance before
  the peak, and then ricky does not wake.
- `VerifiedWakeDetector` (`openwakeword+transcript`, the default) runs
  `OpenWakeWordDetector`, but does not wake when the model fires. When the utterance
  closes, it sends the utterance to the speech-to-text model and matches `wake.phrases`,
  like `TranscriptWakeDetector`. The utterance does not go into the Recordings tab. A
  failed transcription sounds the error alert. A transcript without a phrase is a false
  wake. The detector keeps only the audio of the peak model score: the last 2 s that the
  model scored, not the full utterance. It sends this audio to the speech-to-text model.
  Then it logs the result with the utterance transcript and the score, and `Recorder`
  keeps the audio and its transcript in the `false-wakes` store for the dashboard. If
  this second transcription fails, the detector logs a warning and keeps nothing. The
  `stt.silence_seconds` limit of
  `OpenWakeWordDetector` also applies here.

## Interrupting and ending

`VoiceInput` treats speech as a barge-in only while `RESPONDING`. It waits until the
utterance holds `stt.barge_in_seconds` (default 0.3) of speech; a pause shorter than
`stt.silence_seconds` does not reset that count. It then calls `Conversation.interrupt()`,
which cancels the response and returns to `LISTENING`. The recording keeps the whole
utterance, including its preroll, and is submitted as a fresh turn. If no audio played and
no tool ran, the transcript keeps no part of the cancelled response, so the new utterance
follows the previous one. Otherwise, the transcript keeps the partial answer. If the cut
comes while the model streams its answer, the transcript also gets a note that the user
interrupted it.

Ricky does not cancel the speaker echo itself. On the robot, the Reachy SDK enables
WebRTC echo cancellation in its capture pipeline. The host audio device has none.

The session closes when `conversation.timeout` passes with no speech (default 120
seconds); `wake()`, `submit()` and `keep_alive()` all restart that clock. A turn still running at the deadline gets `conversation.turn_grace` more seconds
(default 60) before `interrupt()` cuts it off.
