from collections.abc import Callable
from pathlib import Path

from ricky.config.sections import WakeConfig
from ricky.failures import Failures
from ricky.voice.recordings import Recorder
from ricky.voice.stt import SpeechToText
from ricky.voice.stt_recording import RecordingSpeechToText
from ricky.voice.wake.detector import WakeDetector
from ricky.voice.wake.openwakeword import FeatureModels, OpenWakeWordDetector, WakeScorer
from ricky.voice.wake.transcript import TranscriptWakeDetector, WakePhrases
from ricky.voice.wake.verified import VerifiedWakeDetector

HEY_RICKY_MODEL = Path(__file__).parent / "hey_ricky.onnx"


def build_wake_detector(
    config: WakeConfig,
    stt: SpeechToText,
    features: Callable[[], FeatureModels],
    *,
    recorder: Recorder,
    failures: Failures,
) -> WakeDetector:
    match config.engine:
        case "transcript":
            return TranscriptWakeDetector(
                RecordingSpeechToText(stt, recorder), WakePhrases.from_config(config)
            )
        case "openwakeword":
            return _openwakeword_detector(config, features)
        case "openwakeword+transcript":
            return VerifiedWakeDetector(
                _openwakeword_detector(config, features),
                stt,
                WakePhrases.from_config(config),
                trusted_threshold=config.trusted_threshold,
                recorder=recorder,
                failures=failures,
            )


def _openwakeword_detector(
    config: WakeConfig, features: Callable[[], FeatureModels]
) -> OpenWakeWordDetector:
    scorer = WakeScorer(config.model or HEY_RICKY_MODEL, features())
    return OpenWakeWordDetector(scorer, threshold=config.threshold)
