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
ends after `stt.silence_seconds` of frames that are not speech. Run `ricky config` for
the value of each setting.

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
    IDLE --> RESPONDING: reminder job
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

Failures and background jobs leave notices for the model in the `Inbox`. A notice waits
for the next sentence. The end of a session drops failure notices but keeps the results
of background jobs. A due reminder job (a scheduled job that must start a conversation)
calls `Conversation.notify`. This wakes ricky and queues a turn, but does not cancel a
running turn.

## Hearing the wake word

`VoiceInput` runs one of three detectors from `ricky/voice/wake/` while idle. `wake.engine`
selects it:

- `TranscriptWakeDetector` (`transcript`) transcribes each idle utterance and matches
  `wake.phrases`. The phrase can be anywhere in the transcript. When words follow the phrase,
  it returns these words as the sentence, and `VoiceInput` submits them at once. A bare
  phrase returns an empty sentence and only wakes. This costs one speech-to-text call per idle utterance.
- `OpenWakeWordDetector` (`openwakeword`) scores the raw audio against `wake.model`, but
  only while the utterance is open. When speech starts, it also scores the 1.5 s of
  audio before it, so a VAD that starts late does not cut off the phrase. In silence the
  model does not run. It returns an empty
  sentence, so `VoiceInput` records the rest of the utterance and transcribes it. Then
  `VoiceInput` finds the first of `wake.phrases` in the transcript and submits the words
  after it. A transcript without a phrase, or with words after it shorter than
  `wake.min_remainder_len`, is dropped, so a bare wake word or a hallucinated transcript
  starts no turn. The detector downloads `melspectrogram.onnx` and `embedding_model.onnx`
  into `~/.cache/ricky` on its first start. The model score usually peaks a short time
  after the phrase. A `stt.silence_seconds` shorter than 1 s can close the utterance before
  the peak, and then ricky does not wake.
- `VerifiedWakeDetector` (`openwakeword+transcript`, the default) runs
  `OpenWakeWordDetector` and checks each fire. A fire at or above `wake.trusted_threshold`
  wakes at once. A lower fire sends the 2 s of audio that the model scored to the
  speech-to-text model. If one of `wake.phrases` is anywhere in this transcript, the detector
  wakes. Then `VoiceInput` continues as for `OpenWakeWordDetector`. In one utterance, only
  a fire with a higher score than the last checked one causes a new speech-to-text call. A
  failed transcription plays the error sound. Then only a trusted score can wake ricky until the
  utterance ends. When the utterance closes with no wake, the
  detector logs a false wake. `Recorder` keeps the rejected 2 s with the highest score and
  its transcript in the `false-wakes` store for the dashboard.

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
