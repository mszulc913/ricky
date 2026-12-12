import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from ricky.config.sections import ApiConfig, Language, LlmModelConfig, SttModelConfig, VoiceConfig
from ricky.config.store import ConfigStore
from ricky.paths import settings_path
from ricky.robot import Audio
from ricky.setup.catalog import Catalog, CatalogError, CatalogModel
from ricky.setup.checks import CheckError
from ricky.setup.wizard import SECTIONS, Section, run_wizard

type Step = tuple[str, object]

CATALOG = Catalog(
    chat=(CatalogModel("acme/chat"), CatalogModel("acme/backup"), CatalogModel("deepseek/v4")),
    transcription=(CatalogModel("acme/ears"),),
    speech=(CatalogModel("acme/voice", ("anna", "bob")), CatalogModel("acme/plain")),
)

CONFIGURED = {
    "api": {"url": "https://openrouter.ai/api/v1", "key": "sk-old"},
    "language": "en",
    "llm": {"models": [{"model": "acme/a"}, {"model": "acme/b"}]},
    "stt": {"models": [{"model": "acme/ears"}]},
    "tts": {"voices": [{"provider": "openrouter", "model": "acme/voice", "voice": "anna"}]},
}


class ScriptedPrompter:
    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.said: list[str] = []
        self.offered: dict[str, list[str]] = {}
        self.defaults: dict[str, object] = {}

    def say(self, message: str) -> None:
        self.said.append(message)

    async def choose(
        self, message: str, choices: Sequence[str], *, default: str | None = None
    ) -> str:
        self.offered[message] = list(choices)
        self.defaults[message] = default
        answer = self._answer(message)
        assert answer in choices
        return str(answer)

    async def text(
        self, message: str, *, suggestions: Sequence[str] = (), default: str = ""
    ) -> str:
        self.offered[message] = list(suggestions)
        self.defaults[message] = default
        return str(self._answer(message))

    async def secret(self, message: str) -> str:
        return str(self._answer(message))

    async def confirm(self, message: str, *, default: bool) -> bool:
        self.defaults[message] = default
        return bool(self._answer(message))

    def _answer(self, message: str) -> object:
        assert self.steps, f"unexpected question: {message}"
        expected, answer = self.steps.pop(0)
        assert message == expected
        return answer


class FakeCatalogs:
    def __init__(
        self,
        catalog: Catalog = CATALOG,
        *,
        lists_models: bool = True,
        providers: Mapping[str, tuple[str, ...]] | None = None,
        piper_voices: tuple[str, ...] = (),
        failing: bool = False,
    ) -> None:
        self.catalog = catalog
        self._lists_models = lists_models
        self._providers = providers or {}
        self._piper_voices = piper_voices
        self.failing = failing
        self.piper_languages: list[Language] = []

    @property
    def lists_models(self) -> bool:
        return self._lists_models

    async def models(self) -> Catalog:
        if self.failing:
            raise CatalogError("status 503")
        return self.catalog

    async def providers(self, model: str) -> tuple[str, ...]:
        return self._providers.get(model, ())

    async def piper_voices(self, language: Language) -> tuple[str, ...]:
        self.piper_languages.append(language)
        return self._piper_voices


class FakeChecks:
    def __init__(self, *, failing: Collection[str] = ()) -> None:
        self.failing = set(failing)
        self.chatted: list[tuple[str, str]] = []
        self.synthesized: list[tuple[str, str, Language]] = []
        self.transcribed: list[tuple[str, str, Language, float]] = []
        self.played: list[float] = []

    async def play(self, sample: Audio) -> None:
        self.played.append(float(sample.pcm[0]))

    async def chat(self, api: ApiConfig, entry: LlmModelConfig) -> str:
        self.chatted.append((api.key, entry.model))
        if entry.model in self.failing:
            raise CheckError("status 404")
        return "Ready."

    async def synthesize(self, api: ApiConfig, voice: VoiceConfig, language: Language) -> Audio:
        self.synthesized.append((api.key, voice.voice, language))
        if voice.voice in self.failing:
            raise CheckError("unknown voice")
        return Audio(pcm=np.array([len(self.synthesized)], dtype=np.float32), sample_rate=16_000)

    async def transcribe(
        self, api: ApiConfig, entry: SttModelConfig, language: Language, sample: Audio
    ) -> str:
        self.transcribed.append((api.key, entry.model, language, float(sample.pcm[0])))
        if entry.model in self.failing:
            raise CheckError("status 500")
        return "hello"


def write_settings(settings: Mapping[str, object]) -> ConfigStore:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    return ConfigStore(settings)


def saved_settings() -> dict[str, Any]:
    return json.loads(settings_path().read_text(encoding="utf-8"))


def row(title: str, summary: str) -> str:
    return f"{title:<16}{summary}"


def save_question() -> Step:
    return (f"Save them to {settings_path()}?", True)


CONFIGURED_MENU = [
    row("API", "openrouter.ai, key set, no data kept"),
    row("Language", "English"),
    row("Chat models", "acme/a @ any, acme/b @ any"),
    row("Speech-to-text", "acme/ears"),
    row("Voices", "acme/voice anna"),
    "Save and exit",
    "Exit without saving",
]


async def set_up(
    store: ConfigStore,
    sections: Collection[Section],
    prompter: ScriptedPrompter,
    *,
    catalogs: FakeCatalogs | None = None,
    checks: FakeChecks | None = None,
    fixed: Mapping[str, str] | None = None,
) -> bool:
    fake_checks = checks or FakeChecks()
    saved = await run_wizard(
        store,
        sections,
        prompter=prompter,
        fixed=fixed or {},
        catalogs=lambda _api: catalogs or FakeCatalogs(),
        checks=fake_checks,
        play=fake_checks.play,
    )
    assert prompter.steps == []
    return saved


async def test_a_first_setup_asks_each_section_and_saves_every_choice() -> None:
    store = ConfigStore({})
    checks = FakeChecks()
    catalogs = FakeCatalogs(
        providers={"deepseek/v4": ("fireworks", "deepinfra", "novita")},
        piper_voices=("pl_PL-gosia-medium",),
    )
    prompter = ScriptedPrompter(
        [
            ("API URL", "https://openrouter.ai/api/v1"),
            ("API key", "sk-new"),
            ("Use only providers that keep no data?", True),
            ("Language", "Polish (pl)"),
            ("Chat model", "deepseek/v4"),
            ("Provider of deepseek/v4", "fireworks"),
            ("Add a fallback chat model?", True),
            ("Chat model", "deepseek/v4"),
            ("Provider of deepseek/v4", "deepinfra"),
            ("Add a fallback chat model?", True),
            ("Chat model", "acme/backup"),
            ("Add a fallback chat model?", False),
            ("Speech-to-text model", "acme/ears"),
            ("Add a fallback speech-to-text model?", False),
            ("Voice provider", "openrouter"),
            ("Text-to-speech model", "acme/voice"),
            ("Voice", "bob"),
            ("acme/voice bob", "use it"),
            ("Add a fallback voice?", True),
            ("Voice provider", "piper"),
            ("Piper voice", "pl_PL-gosia-medium"),
            ("piper pl_PL-gosia-medium", "use it"),
            ("Add a fallback voice?", False),
            save_question(),
        ]
    )

    saved = await set_up(store, SECTIONS, prompter, catalogs=catalogs, checks=checks)

    assert saved is True
    assert saved_settings() == {
        "api": {"url": "https://openrouter.ai/api/v1", "key": "sk-new"},
        "language": "pl",
        "llm": {
            "models": [
                {"model": "deepseek/v4", "providers": ["fireworks"]},
                {"model": "deepseek/v4", "providers": ["deepinfra"]},
                {"model": "acme/backup", "providers": []},
            ]
        },
        "stt": {"models": [{"model": "acme/ears"}]},
        "tts": {
            "voices": [
                {
                    "provider": "openrouter",
                    "model": "acme/voice",
                    "voice": "bob",
                    "response_format": "pcm",
                    "send_language": True,
                    "emotion_tags": [],
                },
                {"provider": "piper", "voice": "pl_PL-gosia-medium", "threads": 2},
            ]
        },
    }
    assert prompter.offered == {
        "API URL": [],
        "Language": [
            "English (en)",
            "Polish (pl)",
            "German (de)",
            "French (fr)",
            "Spanish (es)",
        ],
        "Chat model": ["acme/chat", "acme/backup", "deepseek/v4"],
        "Provider of deepseek/v4": ["any", "fireworks", "deepinfra", "novita"],
        "Speech-to-text model": ["acme/ears"],
        "Voice provider": ["openrouter", "piper"],
        "Text-to-speech model": ["acme/voice", "acme/plain"],
        "Voice": ["anna", "bob"],
        "acme/voice bob": ["use it", "listen", "choose another"],
        "Piper voice": ["pl_PL-gosia-medium"],
        "piper pl_PL-gosia-medium": ["use it", "listen", "choose another"],
    }
    assert prompter.said == [
        "Getting the model list...",
        "Checking the chat models...",
        "✓ deepseek/v4 @ fireworks: Ready.",
        "✓ deepseek/v4 @ deepinfra: Ready.",
        "✓ acme/backup @ any: Ready.",
        "Checking the voices...",
        "✓ acme/voice bob: made a sample",
        "✓ piper pl_PL-gosia-medium: made a sample",
        "Checking the speech-to-text models...",
        "✓ acme/ears: 'hello'",
        "Changes:",
        '  api.url: "" -> "https://openrouter.ai/api/v1"',
        "  api.key: not set -> <set>",
        '  language: "en" -> "pl"',
        (
            '  llm.models: [] -> [{"model": "deepseek/v4", "providers": ["fireworks"]}, '
            '{"model": "deepseek/v4", "providers": ["deepinfra"]}, '
            '{"model": "acme/backup", "providers": []}]'
        ),
        '  stt.models: [] -> [{"model": "acme/ears"}]',
        (
            '  tts.voices: [] -> [{"provider": "openrouter", "model": "acme/voice", '
            '"voice": "bob", "response_format": "pcm", "send_language": true, '
            '"emotion_tags": []}, '
            '{"provider": "piper", "voice": "pl_PL-gosia-medium", "threads": 2}]'
        ),
        "Saved.",
    ]
    assert (checks.chatted, checks.synthesized, checks.transcribed, checks.played) == (
        [("sk-new", "deepseek/v4"), ("sk-new", "deepseek/v4"), ("sk-new", "acme/backup")],
        [("sk-new", "bob", "pl"), ("sk-new", "pl_PL-gosia-medium", "pl")],
        [("sk-new", "acme/ears", "pl", 1.0)],
        [],
    )
    assert catalogs.piper_languages == ["pl"]


async def test_declining_the_first_save_opens_the_menu() -> None:
    store = ConfigStore({})
    prompter = ScriptedPrompter(
        [
            ("Language", "German (de)"),
            (f"Save them to {settings_path()}?", False),
            ("Settings", "Exit without saving"),
        ]
    )

    saved = await set_up(store, ["language"], prompter)

    assert saved is False
    assert prompter.offered["Settings"] == [
        row("Language", "German"),
        "Save and exit",
        "Exit without saving",
    ]
    assert not settings_path().exists()


async def test_existing_settings_open_the_menu_with_the_current_values() -> None:
    store = write_settings(CONFIGURED)
    before = settings_path().read_text(encoding="utf-8")
    checks = FakeChecks()
    prompter = ScriptedPrompter([("Settings", "Save and exit")])

    saved = await set_up(store, SECTIONS, prompter, checks=checks)

    assert saved is False
    assert prompter.offered["Settings"] == CONFIGURED_MENU
    assert prompter.said == ["Nothing changed."]
    assert (checks.chatted, checks.synthesized, checks.transcribed) == ([], [], [])
    assert settings_path().read_text(encoding="utf-8") == before


async def test_the_menu_shows_only_the_named_sections() -> None:
    store = write_settings(CONFIGURED)
    prompter = ScriptedPrompter([("Settings", "Exit without saving")])

    await set_up(store, ["llm", "tts"], prompter)

    assert prompter.offered["Settings"] == [
        row("Chat models", "acme/a @ any, acme/b @ any"),
        row("Voices", "acme/voice anna"),
        "Save and exit",
        "Exit without saving",
    ]


async def test_a_new_language_checks_every_model_with_it() -> None:
    store = write_settings(CONFIGURED)
    checks = FakeChecks()
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Language", "English")),
            ("Language", "German (de)"),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    saved = await set_up(store, SECTIONS, prompter, checks=checks)

    assert saved is True
    assert saved_settings()["language"] == "de"
    assert prompter.defaults["Language"] == "English (en)"
    assert (checks.chatted, checks.synthesized, checks.transcribed) == (
        [("sk-old", "acme/a"), ("sk-old", "acme/b")],
        [("sk-old", "anna", "de")],
        [("sk-old", "acme/ears", "de", 1.0)],
    )


@pytest.mark.parametrize(
    ("edits", "models"),
    [
        (
            [("Chat models", "2. acme/b @ any"), ("2. acme/b @ any", "move it up")],
            [{"model": "acme/b"}, {"model": "acme/a"}],
        ),
        (
            [("Chat models", "1. acme/a @ any"), ("1. acme/a @ any", "move it down")],
            [{"model": "acme/b"}, {"model": "acme/a"}],
        ),
        (
            [("Chat models", "1. acme/a @ any"), ("1. acme/a @ any", "remove it")],
            [{"model": "acme/b"}],
        ),
        (
            [
                ("Chat models", "1. acme/a @ any"),
                ("1. acme/a @ any", "replace it"),
                ("Chat model", "acme/chat"),
                ("Provider of acme/chat", "gamma"),
            ],
            [{"model": "acme/chat", "providers": ["gamma"]}, {"model": "acme/b"}],
        ),
        (
            [
                ("Chat models", "add a fallback chat model"),
                ("Chat model", "acme/b"),
                ("Provider of acme/b", "beta"),
            ],
            [
                {"model": "acme/a"},
                {"model": "acme/b"},
                {"model": "acme/b", "providers": ["beta"]},
            ],
        ),
        (
            [
                ("Chat models", "add a fallback chat model"),
                ("Chat model", "acme/b"),
                ("Provider of acme/b", "any"),
            ],
            [{"model": "acme/a"}, {"model": "acme/b"}, {"model": "acme/b"}],
        ),
    ],
)
async def test_the_cascade_editor_changes_one_entry(
    edits: list[Step], models: list[dict[str, object]]
) -> None:
    store = write_settings(CONFIGURED)
    catalogs = FakeCatalogs(providers={"acme/chat": ("gamma",), "acme/b": ("beta",)})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Chat models", "acme/a @ any, acme/b @ any")),
            *edits,
            ("Chat models", "back"),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    await set_up(store, SECTIONS, prompter, catalogs=catalogs)

    assert saved_settings()["llm"]["models"] == [{"providers": [], **model} for model in models]


async def test_the_cascade_editor_moves_an_entry_only_where_it_can_go() -> None:
    three = [{"model": "acme/a"}, {"model": "acme/b"}, {"model": "acme/c"}]
    store = write_settings({**CONFIGURED, "llm": {"models": three}})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Chat models", "acme/a @ any, acme/b @ any, acme/c @ any")),
            ("Chat models", "1. acme/a @ any"),
            ("1. acme/a @ any", "back"),
            ("Chat models", "2. acme/b @ any"),
            ("2. acme/b @ any", "back"),
            ("Chat models", "3. acme/c @ any"),
            ("3. acme/c @ any", "back"),
            ("Chat models", "back"),
            ("Settings", "Exit without saving"),
        ]
    )

    await set_up(store, SECTIONS, prompter)

    assert prompter.offered["Chat models"] == [
        "1. acme/a @ any",
        "2. acme/b @ any",
        "3. acme/c @ any",
        "add a fallback chat model",
        "back",
    ]
    assert prompter.offered["1. acme/a @ any"] == [
        "move it down",
        "replace it",
        "remove it",
        "back",
    ]
    assert prompter.offered["2. acme/b @ any"] == [
        "move it up",
        "move it down",
        "replace it",
        "remove it",
        "back",
    ]
    assert prompter.offered["3. acme/c @ any"] == [
        "move it up",
        "replace it",
        "remove it",
        "back",
    ]


@pytest.mark.parametrize(
    ("answers", "saves", "models"),
    [
        (
            [
                ("acme/c @ any failed", "choose another"),
                ("Chat model", "acme/d"),
            ],
            True,
            ["acme/a", "acme/b", "acme/d"],
        ),
        ([("acme/c @ any failed", "remove it")], False, ["acme/a", "acme/b"]),
        ([("acme/c @ any failed", "keep it")], True, ["acme/a", "acme/b", "acme/c"]),
    ],
)
async def test_a_failed_check_keeps_replaces_or_removes_the_model(
    answers: list[Step], saves: bool, models: list[str]
) -> None:
    store = write_settings(CONFIGURED)
    checks = FakeChecks(failing={"acme/c"})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Chat models", "acme/a @ any, acme/b @ any")),
            ("Chat models", "add a fallback chat model"),
            ("Chat model", "acme/c"),
            ("Chat models", "back"),
            ("Settings", "Save and exit"),
            *answers,
            *([save_question()] if saves else []),
        ]
    )

    await set_up(store, ["llm"], prompter, checks=checks)

    assert [entry["model"] for entry in saved_settings()["llm"]["models"]] == models
    assert "✗ acme/c @ any: status 404" in prompter.said
    assert (checks.synthesized, checks.transcribed) == ([], [])


async def test_the_last_model_cannot_be_removed() -> None:
    store = write_settings({**CONFIGURED, "llm": {"models": [{"model": "acme/a"}]}})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Chat models", "acme/a @ any")),
            ("Chat models", "1. acme/a @ any"),
            ("1. acme/a @ any", "replace it"),
            ("Chat model", "acme/x"),
            ("Chat models", "back"),
            ("Settings", "Save and exit"),
            ("acme/x @ any failed", "keep it"),
            save_question(),
        ]
    )

    await set_up(store, ["llm"], prompter, checks=FakeChecks(failing={"acme/x"}))

    assert prompter.offered["acme/x @ any failed"] == ["keep it", "choose another"]


async def test_listening_plays_the_voice_before_it_is_chosen() -> None:
    store = write_settings(CONFIGURED)
    checks = FakeChecks(failing={"bob"})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Voices", "acme/voice anna")),
            ("Voices", "add a fallback voice"),
            ("Voice provider", "openrouter"),
            ("Text-to-speech model", "acme/voice"),
            ("Voice", "bob"),
            ("acme/voice bob", "listen"),
            ("acme/voice bob", "choose another"),
            ("Voice provider", "openrouter"),
            ("Text-to-speech model", "acme/voice"),
            ("Voice", "anna"),
            ("acme/voice anna", "listen"),
            ("acme/voice anna", "listen"),
            ("acme/voice anna", "use it"),
            ("Voices", "back"),
            ("Settings", "Exit without saving"),
        ]
    )

    await set_up(store, ["tts"], prompter, checks=checks)

    assert checks.synthesized == [
        ("sk-old", "bob", "en"),
        ("sk-old", "anna", "en"),
        ("sk-old", "anna", "en"),
    ]
    assert checks.played == [2.0, 3.0]
    assert prompter.said == ["Getting the model list...", "✗ acme/voice bob: unknown voice"]


async def test_a_setting_from_the_environment_is_not_asked_or_saved() -> None:
    store = write_settings(CONFIGURED)
    prompter = ScriptedPrompter(
        [
            ("Settings", row("API", "openrouter.ai, key set, no data kept")),
            ("API URL", "https://openrouter.ai/api/v1"),
            ("Use only providers that keep no data?", False),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    await set_up(store, ["api"], prompter, fixed={"api.key": "RICKY_API_KEY"})

    assert prompter.said[0] == "api.key comes from RICKY_API_KEY."
    assert saved_settings()["api"] == {
        "url": "https://openrouter.ai/api/v1",
        "key": "sk-old",
        "zero_data_retention": False,
    }


@pytest.mark.parametrize(
    ("catalogs", "message"),
    [
        (
            FakeCatalogs(lists_models=False),
            "The API cannot list its models, so type the model IDs.",
        ),
        (
            FakeCatalogs(failing=True),
            "Cannot get the model list, so type the model IDs: status 503",
        ),
    ],
)
async def test_without_a_model_list_the_models_are_typed(
    catalogs: FakeCatalogs, message: str
) -> None:
    store = write_settings(CONFIGURED)
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Chat models", "acme/a @ any, acme/b @ any")),
            ("Chat models", "1. acme/a @ any"),
            ("1. acme/a @ any", "replace it"),
            ("Chat model", "acme/typed"),
            ("Chat models", "back"),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    await set_up(store, ["llm"], prompter, catalogs=catalogs)

    assert message in prompter.said
    assert prompter.offered["Chat model"] == []
    assert saved_settings()["llm"]["models"] == [
        {"model": "acme/typed", "providers": []},
        {"model": "acme/b", "providers": []},
    ]


async def test_the_speech_to_text_check_uses_the_first_voice_that_makes_a_sample() -> None:
    voices = [
        {"provider": "openrouter", "model": "acme/voice", "voice": "broken"},
        {"provider": "openrouter", "model": "acme/voice", "voice": "anna"},
    ]
    store = write_settings({**CONFIGURED, "tts": {"voices": voices}})
    checks = FakeChecks(failing={"broken"})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Speech-to-text", "acme/ears")),
            ("Speech-to-text", "add a fallback speech-to-text model"),
            ("Speech-to-text model", "acme/ears-2"),
            ("Speech-to-text", "back"),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    await set_up(store, ["stt"], prompter, checks=checks)

    assert (checks.synthesized, checks.transcribed, checks.played) == (
        [("sk-old", "broken", "en"), ("sk-old", "anna", "en")],
        [("sk-old", "acme/ears", "en", 2.0), ("sk-old", "acme/ears-2", "en", 2.0)],
        [],
    )


async def test_without_a_voice_the_speech_to_text_models_are_not_checked() -> None:
    store = write_settings(CONFIGURED)
    checks = FakeChecks(failing={"anna"})
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Speech-to-text", "acme/ears")),
            ("Speech-to-text", "1. acme/ears"),
            ("1. acme/ears", "replace it"),
            ("Speech-to-text model", "acme/ears-2"),
            ("Speech-to-text", "back"),
            ("Settings", "Save and exit"),
            save_question(),
        ]
    )

    await set_up(store, ["stt"], prompter, checks=checks)

    assert checks.transcribed == []
    assert "No voice can make a sample, so the speech-to-text models are not checked." in (
        prompter.said
    )


async def test_declining_the_save_returns_to_the_menu() -> None:
    store = write_settings(CONFIGURED)
    before = settings_path().read_text(encoding="utf-8")
    prompter = ScriptedPrompter(
        [
            ("Settings", row("Language", "English")),
            ("Language", "German (de)"),
            ("Settings", "Save and exit"),
            (f"Save them to {settings_path()}?", False),
            ("Settings", "Exit without saving"),
        ]
    )

    saved = await set_up(store, ["language"], prompter)

    assert saved is False
    assert prompter.offered["Settings"] == [
        row("Language", "German"),
        "Save and exit",
        "Exit without saving",
    ]
    assert settings_path().read_text(encoding="utf-8") == before
