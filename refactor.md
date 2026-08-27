```python
class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    RESPONDING = "responding"


@dataclass(frozen=True)
class WakeDetection:
    detected: bool
    remainder: str = ""  # "" when the phrase was the whole utterance


class WakeWords:
    def __init__(self, phrases, *, min_remainder_len):
        self._phrases = [_normalize(phrase) for phrase in phrases]
        self._min_remainder_len = min_remainder_len

    def detect(self, text) -> WakeDetection:
        ...


class VoiceInput:
    def __init__(self, audio, vad, asr, motion, conversation, *, wake_words):
        self._audio, self._vad, self._asr = audio, vad, asr
        self._motion, self._conversation = motion, conversation
        self._wake_words = wake_words
        self._preroll = RingBuffer(PREROLL)
        self._recording = None

    async def run(self):
        while True:
            # audio holds an internal queue
            frame = await self._audio.frame()
            is_speech = await self._vad.is_speech(frame)
            self._preroll.append(frame)

            if self._recording is not None:
                await self._on_recording_frame(frame, is_speech)
            elif is_speech:
                await self._on_speech_start(frame)

    async def _on_recording_frame(self, frame, is_speech):
        self._recording.append(frame, is_speech)
        if is_speech:
            self._conversation.keep_alive()
        elif self._recording.silent_for(SILENCE_MS):
            await self._submit()

    async def _on_speech_start(self, frame):
        if self._conversation.state is ConversationState.RESPONDING:
            if not self._is_barge_in():
                return
            self._conversation.interrupt()

        self._motion.look_towards(frame.doa)
        self._recording = Recording(
            self._preroll.snapshot(),
            needs_wake=self._conversation.state is ConversationState.IDLE,
        )

    async def _submit(self):
        recording, self._recording = self._recording, None
        text = await self._asr.transcribe(recording.frames())

        if recording.needs_wake:
            wake = self._wake_words.detect(text)
            if not wake.detected:
                return
            self._conversation.wake()
            text = wake.remainder

        if text:
            self._conversation.submit(text)

    def _is_barge_in(self) -> bool:
        ...


class Effect(BaseModel):
    model_config = ConfigDict(frozen=True)


class PerformMove(Effect):
    move: str


class EndSession(Effect):
    ...


class ToolResultsSuccess(BaseModel):
    source: ToolName
    results: list[ToolResult] | ToolResult
    effects: list[Effect] = Field(default=[], exclude=True)


class Move(Tool[MoveArgs]):
    def __init__(self, moves):
        self._moves = moves

    @property
    def description(self):
        return f"...Available moves: {', '.join(self._moves)}"

    async def _run(self, args, _context):
        if args.move not in self._moves:
            raise ToolError(error="unknown movement", detail=f"'{args.move}' not found.")
        return ToolResultsSuccess(
            source=self.name,
            results=ToolResult({"content": f"Performing movement: {args.move}"}),
            effects=[PerformMove(move=args.move)],
        )


class Sleep(Tool[SleepArgs]):
    @property
    def description(self):
        return "Call this tool to go to sleep (idle mode)."

    async def _run(self, _args, _context):
        return ToolResultsSuccess(
            source=self.name,
            results=ToolResult({"status": "Going to sleep"}),
            effects=[EndSession()],
        )


class Agent:
    def __init__(self, completion, history, tools, *, max_iterations):
        self._completion, self._history = completion, history
        self._tools = {tool.name: tool for tool in tools}
        self._max_iterations = max_iterations

    def turn(self):
        return Turn(self._run())

    async def _run(self):
        for remaining in reversed(range(self._max_iterations)):
            stream = self._completion.stream(
                self._history.messages(),
                self._tools.values(),
                tool_choice="auto" if remaining else "none",
            )
            async for event in stream:
                yield event
            self._history.add_message(stream.message)

            tool_calls = stream.message.tool_calls()
            if not tool_calls:
                return

            for effect in await self._call_tools(tool_calls):
                match effect:
                    case PerformMove(move=move):
                        yield Moving(move=move)
                    case _:
                        yield effect

    async def _call_tools(self, tool_calls):
        effects = []
        for tool_call in tool_calls:
            result = await self._tools[tool_call.name].execute(
                tool_call, ToolContext(messages=self._history.messages())
            )
            self._history.add_message(
                Message(
                    role=MessageRole.TOOL,
                    content=[Text(text=result.model_dump_json())],
                    tool_call_id=tool_call.id,
                )
            )
            effects.extend(result.effects)
        return effects


class Turn:
    def __init__(self, blocks):
        self._blocks, self.ended_session = blocks, False

    async def __aiter__(self):
        async for block in self._blocks:
            if isinstance(block, EndSession):
                self.ended_session = True
            else:
                yield block


class Conversation:
    def __init__(self, agent, history, output, motion):
        self._agent, self._history = agent, history
        self._output, self._motion = output, motion
        self._response = None
        self._draining = None
        self._deadline = None
        self._expiry = None
        self._interrupted = False

    @property
    def state(self):
        if self._deadline is None:
            return ConversationState.IDLE
        if self._response is not None and not self._response.done():
            return ConversationState.RESPONDING
        return ConversationState.LISTENING

    def submit(self, text):
        self.interrupt()
        self.wake()
        self._history.add_user_message(text, interrupted=self._take_interrupted())
        self._response = asyncio.create_task(self._respond(self._draining))

    def interrupt(self):
        if self._response is None:
            return
        self._draining = asyncio.create_task(self._drain(self._response, self._draining))
        self._response.cancel()
        self._response = None
        self._interrupted = True

    def wake(self):
        if self._deadline is None:
            self._motion.wake()
            self._history.start_session()
        self._extend()
        if self._expiry is None:
            self._expiry = asyncio.create_task(self._expire())

    def keep_alive(self):
        if self._deadline is not None:
            self._extend()

    async def _expire(self):
        while self._deadline is not None:
            if remaining := max(self._deadline - time.monotonic(), 0):
                await asyncio.sleep(remaining)
            elif self._response is not None and not self._response.done():
                # wait(), not await: an interrupted response would cancel us too
                await asyncio.wait({self._response})
            else:
                return self._close_session()

    async def _respond(self, draining):
        # TODO: add try catch
        if draining:
            await draining

        turn = self._agent.turn()
        await self._output.render(turn)

        if turn.ended_session:
            self._close_session()
        else:
            self.keep_alive()

    async def _drain(self, response, previous):
        # chained: a second interrupt mid-drain must not let the new response
        # start speaking before the older teardown released the speaker
        if previous:
            await previous
        try:
            await response
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("response teardown failed")

    def _extend(self):
        self._deadline = time.monotonic() + SESSION_TIMEOUT

    def _close_session(self):
        if self._expiry is not None and self._expiry is not asyncio.current_task():
            self._expiry.cancel()
        self._expiry = None
        self._motion.sleep()
        self._history.close_session()
        self._deadline = None
        self._interrupted = False

    def _take_interrupted(self):
        ...


class TextInput:
    def __init__(self, conversation):
        self._conversation = conversation

    async def on_message(self, text):
        self._conversation.submit(text)


class ResponseOutput:
    def __init__(self, tts, audio, motion):
        self._tts, self._audio, self._motion = tts, audio, motion

    async def render(self, turn):
        # both directions are children, so a tts failure cancels the llm stream here
        # instead of reaching into the caller and coming back out as an ExceptionGroup
        queue = asyncio.Queue(maxsize=2)  # don't synth a reply nobody will hear in case of cancellation
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._synthesize(queue))
                tg.create_task(self._feed(turn, queue))
            await self._audio.drained()
        except BaseException:
            self._audio.stop()
            raise

    async def _feed(self, turn, queue):
        sentences = _SentenceBuffer()
        async for event in turn:
            match event:
                case TextDelta():
                    for sentence in sentences.feed(event.text):
                        await queue.put(sentence)
                ...
                case Moving():
                    self._motion.play(event.move)
        await self._flush(sentences, queue)
        queue.shutdown()

    async def _flush(self, sentences, queue):
        if sentence := sentences.drain():
            await queue.put(sentence)

    async def _synthesize(self, queue):
        while True:
            try:
                sentence = await queue.get()
            except asyncio.QueueShutDown:
                return
            self._audio.play(await self._tts.synth(sentence))


class _SentenceBuffer:
    def __init__(self):
        self._buffer = ""

    def feed(self, text):
        self._buffer += text
        while sentence := self._take_sentence():
            yield sentence

    def drain(self):
        text, self._buffer = self._buffer.strip(), ""
        return text

    def _take_sentence(self):
        ...


class AudioDevice:  # full duplex: speaker and mic share a room, so AEC lives here
    # TODO: barge-in means the mic can no longer be muted during playback
    async def frame(self): ...  # carries its own doa, sampling it later points at a stale angle
    def play(self, pcm): ...
    def stop(self): ...
    async def drained(self):
        # resolves at queued_duration + margin whatever the device says;
        # a stalled speaker must not pin the state at RESPONDING and gate the mic
        ...


class Motion:
    def __init__(self, mini): ...
    def wake(self): ...
    def sleep(self): ...
    def thinking(self): ...
    def stop_thinking(self): ...
    def look_towards(self, angle): ...
    def play(self, move): ...


audio = AudioDevice(mini)
motion = Motion(mini)

agent = Agent(
    completion,
    history,
    tools=[
        Move(moves),
        WebSearch(),
        Weather(),
        CurrentTime(),
        WebScrape(),
        Sleep(),
    ],
    max_iterations=CONFIG.max_iterations,
)
output = ResponseOutput(tts, audio, motion)
conversation = Conversation(agent, history, output, motion)
wake_words = WakeWords(
    CONFIG.wake_word_phrases, min_remainder_len=CONFIG.wake_min_remainder_len
)
voice = VoiceInput(audio, vad, asr, motion, conversation, wake_words=wake_words)
text = TextInput(conversation)
```

Structure:
```bash
/inference
/viewer
/session
/utils
/persistance
/agent
  /providers
  /tools
  agent.py
  completion.py
  history.py
/speech
/robot
app.py
main.py
`