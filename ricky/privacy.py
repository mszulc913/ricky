import asyncio
from collections.abc import Awaitable, Callable

from ricky.conversation import Conversation
from ricky.failures import Failures, PrivacyChangeFailed
from ricky.logging import get_logger
from ricky.privacy_state import PrivacyMode, PrivacyStore, PrivacySwitch
from ricky.robot import AudioDevice, MotionDevice
from ricky.sounds import Sound, Sounds

logger = get_logger()


class Privacy:
    def __init__(
        self,
        store: PrivacyStore,
        switch: PrivacySwitch,
        conversation: Conversation,
        motion: MotionDevice,
        audio: AudioDevice | None,
        sounds: Sounds,
        failures: Failures,
    ) -> None:
        self._store = store
        self._switch = switch
        self._conversation = conversation
        self._motion = motion
        self._audio = audio
        self._sounds = sounds
        self._failures = failures
        self._mode = store.read()
        self._sensing = asyncio.Event()
        self._lock = asyncio.Lock()
        self._while_sensing: set[asyncio.Task[None]] = set()

    @property
    def is_private(self) -> bool:
        return self._mode is PrivacyMode.ON

    async def start(self) -> None:
        async with self._lock:
            match self._mode:
                case PrivacyMode.OFF:
                    if self._audio is not None:
                        await self._audio.acquire()
                    self._sounds.play(Sound.ONLINE)
                    self._sensing.set()
                case PrivacyMode.ON:
                    await self._conversation.enter_privacy()
                    if self._audio is not None:
                        await self._audio.release()
            self._motion.set_privacy(self._mode)
        logger.info("started", privacy=self._mode.value)

    async def run(self) -> None:
        while True:
            await self.turn(await self._switch.next_flip())

    async def reload(self) -> None:
        await self.turn(self._store.read())

    async def turn(self, mode: PrivacyMode) -> None:
        async with self._lock:
            if mode is self._mode:
                return
            match mode:
                case PrivacyMode.ON:
                    await self._enter()
                case PrivacyMode.OFF:
                    await self._leave()

    async def run_while_sensing(self, run: Callable[[], Awaitable[None]]) -> None:
        while True:
            while not self._sensing.is_set():
                await self._sensing.wait()
            task = asyncio.ensure_future(run())
            self._while_sensing.add(task)
            try:
                await asyncio.wait({task})
            finally:
                self._while_sensing.discard(task)
                if not task.done():
                    task.cancel()
                    await asyncio.wait({task})
            if not task.cancelled():
                task.result()
                return

    async def _enter(self) -> None:
        self._mode = PrivacyMode.ON
        self._save()
        self._sensing.clear()
        stopping = list(self._while_sensing)
        for task in stopping:
            task.cancel()
        if stopping:
            await asyncio.wait(stopping)
        await self._conversation.enter_privacy()
        self._motion.set_privacy(PrivacyMode.ON)
        if self._audio is not None:
            self._sounds.play(Sound.PRIVACY_ON)
            await self._audio.wait_until_drained()
            try:
                await self._audio.release()
            except Exception:
                logger.exception("releasing the microphone and speaker failed")
                self._failures.report(PrivacyChangeFailed(PrivacyMode.ON))
        logger.info("privacy mode on")

    async def _leave(self) -> None:
        # Taking the media back from the daemon takes seconds; the body answers at once.
        self._motion.set_privacy(PrivacyMode.OFF)
        if self._audio is not None:
            try:
                await self._audio.acquire()
            except Exception:
                logger.exception("acquiring the microphone and speaker failed")
                self._failures.report(PrivacyChangeFailed(PrivacyMode.OFF))
                self._motion.set_privacy(PrivacyMode.ON)
                self._save()
                return
            self._sounds.play(Sound.PRIVACY_OFF)
        self._mode = PrivacyMode.OFF
        self._save()
        self._sensing.set()
        self._conversation.leave_privacy()
        logger.info("privacy mode off")

    def _save(self) -> None:
        try:
            self._store.write(self._mode)
        except OSError:
            logger.exception("saving the privacy mode failed", privacy=self._mode.value)
