# Conversation

Say "hey ricky" to start a conversation. Your first sentence can follow in the same breath. Then talk without the wake word until ricky goes to sleep.

```mermaid
stateDiagram-v2
    [*] --> Asleep
    Asleep --> Listening: wake word
    Asleep --> Answering: wake word with a sentence
    Asleep --> Answering: reminder
    Listening --> Answering: sentence
    Listening --> Answering: check on you
    Answering --> Listening: answer ends
    Answering --> Listening: you interrupt
    Answering --> Asleep: ricky goes to sleep
    Listening --> Asleep: silence after the last check
```

## Talking

ricky answers after `stt.silence_seconds` of silence. If ricky answers before you finish, increase it. If ricky hears noise as speech, increase `stt.vad_threshold`. If ricky stops listening in the middle of a quiet sentence, decrease `stt.vad_release_threshold`.

A due reminder wakes ricky, and ricky speaks first. ricky learns about finished background jobs and failures when you speak next. If an answer takes longer than `conversation.max_turn_duration`, ricky stops it and plays the error sound.

## Interrupting

To interrupt ricky, speak while it answers. ricky stops after `stt.barge_in_seconds` of your speech and answers you. ricky remembers only the part of its answer that you heard.

## Ending

Tell ricky to go to sleep. It says goodbye and sleeps.

If you stop talking, ricky checks on you after each `conversation.tick_interval`. It asks if you are still there, stays quiet, or goes to sleep. After `conversation.max_ticks` checks, it goes to sleep. To keep ricky awake longer, ask it to wait, for example for five minutes.

Each check costs one chat model request. With the default settings, ricky sleeps after about two minutes of silence.
