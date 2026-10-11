from collections.abc import Callable
from pathlib import Path

from ricky.config import WakeConfig
from ricky.voice.stt import SpeechToText
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.openwakeword import FeatureModels, OpenWakeWordDetector, WakeScorer
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases

HEY_RICKY_MODEL = Path(__file__).parent / "hey_ricky.onnx"


def build_wake_detector(
    config: WakeConfig, stt: SpeechToText, features: Callable[[], FeatureModels]
) -> WakeDetector:
    match config.engine:
        case "transcript":
            return TranscriptWakeDetector(stt, WakePhrases.from_config(config))
        case "openwakeword":
            scorer = WakeScorer(config.model or HEY_RICKY_MODEL, features())
            return OpenWakeWordDetector(scorer, threshold=config.threshold)
