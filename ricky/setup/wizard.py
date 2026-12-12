import json
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, Self, get_args
from urllib.parse import urlparse

from ricky.config.options import config_options
from ricky.config.root import Config
from ricky.config.sections import (
    LANGUAGE_NAMES,
    ApiConfig,
    Language,
    LlmModelConfig,
    OpenRouterVoiceConfig,
    PiperVoiceConfig,
    SttModelConfig,
    VoiceConfig,
)
from ricky.config.store import ConfigStore
from ricky.paths import settings_path
from ricky.robot import Audio
from ricky.setup.catalog import OPENROUTER_URL, Catalog, CatalogError
from ricky.setup.checks import CheckError, Checks
from ricky.setup.prompter import Prompter

Section = Literal["api", "language", "llm", "stt", "tts"]
SECTIONS: tuple[Section, ...] = get_args(Section)

type _Outcome = Literal["saved", "unchanged", "declined"]

_SAVE = "Save and exit"
_EXIT = "Exit without saving"
_BACK = "back"
_KEEP = "keep it"
_CHOOSE_ANOTHER = "choose another"
_REMOVE = "remove it"
_REPLACE = "replace it"
_MOVE_UP = "move it up"
_MOVE_DOWN = "move it down"
_ANY = "any"
_USE = "use it"
_LISTEN = "listen"
_SECRETS = frozenset(option.path for option in config_options() if option.secret)


class Catalogs(Protocol):
    @property
    def lists_models(self) -> bool: ...

    async def models(self) -> Catalog: ...

    async def providers(self, model: str) -> tuple[str, ...]: ...

    async def piper_voices(self, language: Language) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Draft:
    api: ApiConfig
    language: Language
    llm_models: tuple[LlmModelConfig, ...]
    stt_models: tuple[SttModelConfig, ...]
    voices: tuple[VoiceConfig, ...]

    @classmethod
    def of(cls, config: Config) -> Self:
        return cls(
            api=config.api,
            language=config.language,
            llm_models=config.llm.models,
            stt_models=config.stt.models,
            voices=config.tts.voices,
        )

    @property
    def configured(self) -> bool:
        return bool(self.api.key or self.llm_models or self.stt_models or self.voices)

    def settings(self) -> dict[str, object]:
        return {
            "api.url": self.api.url,
            "api.key": self.api.key,
            "api.zero_data_retention": self.api.zero_data_retention,
            "language": self.language,
            "llm.models": [entry.model_dump(mode="json") for entry in self.llm_models],
            "stt.models": [entry.model_dump(mode="json") for entry in self.stt_models],
            "tts.voices": [voice.model_dump(mode="json") for voice in self.voices],
        }


async def run_wizard(
    store: ConfigStore,
    sections: Collection[Section],
    *,
    prompter: Prompter,
    fixed: Mapping[str, str],
    catalogs: Callable[[ApiConfig], Catalogs],
    checks: Checks,
    play: Callable[[Audio], Awaitable[None]],
) -> bool:
    wizard = _Wizard(prompter, Draft.of(store.current), fixed, catalogs, checks, play)
    if not wizard.draft.configured:
        for section in sections:
            await wizard.ask(section)
        outcome = await wizard.save(store)
        if outcome != "declined":
            return outcome == "saved"
    while True:
        rows = {wizard.row(section): section for section in sections}
        answer = await prompter.choose("Settings", [*rows, _SAVE, _EXIT])
        if answer == _EXIT:
            return False
        if answer == _SAVE:
            outcome = await wizard.save(store)
            if outcome != "declined":
                return outcome == "saved"
            continue
        await wizard.edit(rows[answer])


class _Wizard:
    def __init__(
        self,
        prompter: Prompter,
        draft: Draft,
        fixed: Mapping[str, str],
        catalogs: Callable[[ApiConfig], Catalogs],
        checks: Checks,
        play: Callable[[Audio], Awaitable[None]],
    ) -> None:
        self.draft = draft
        self._before = draft
        self._prompter = prompter
        self._fixed = fixed
        self._open_catalogs = catalogs
        self._checks = checks
        self._play = play
        self._catalogs: tuple[ApiConfig, Catalogs, Catalog] | None = None
        self._piper_voices: dict[Language, tuple[str, ...]] = {}

    def row(self, section: Section) -> str:
        match section:
            case "api":
                host = urlparse(self.draft.api.url or OPENROUTER_URL).hostname
                key = "key set" if self.draft.api.key else "no key"
                retention = ", no data kept" if self.draft.api.zero_data_retention else ""
                summary = f"{host}, {key}{retention}"
            case "language":
                summary = LANGUAGE_NAMES[self.draft.language]
            case _:
                kind = _KINDS[section]
                labels = [kind.label(entry) for entry in kind.entries(self.draft)]
                summary = ", ".join(labels) or "none"
        return f"{_TITLES[section]:<16}{summary}"

    async def ask(self, section: Section) -> None:
        match section:
            case "api" | "language":
                await self.edit(section)
            case _:
                kind = _KINDS[section]
                entries = [await kind.ask(self)]
                while await self._prompter.confirm(
                    f"Add a fallback {kind.singular}?", default=False
                ):
                    entries.append(await kind.ask(self))
                self.draft = kind.with_entries(self.draft, tuple(entries))

    async def edit(self, section: Section) -> None:
        match section:
            case "api":
                self.draft = replace(self.draft, api=await self._ask_api())
            case "language":
                self.draft = replace(self.draft, language=await self._ask_language())
            case _:
                await self._edit_list(_KINDS[section])

    async def save(self, store: ConfigStore) -> _Outcome:
        if not self._changes():
            self._prompter.say("Nothing changed.")
            return "unchanged"
        await self._check()
        old = self._before.settings()
        changes = self._changes()
        if not changes:
            self._prompter.say("Nothing changed.")
            return "unchanged"
        self._prompter.say("Changes:")
        for path, value in changes.items():
            self._prompter.say(f"  {path}: {_shown(path, old[path])} -> {_shown(path, value)}")
        if not await self._prompter.confirm(f"Save them to {settings_path()}?", default=True):
            return "declined"
        store.apply(changes)
        self._prompter.say("Saved.")
        return "saved"

    async def ask_chat_model(self) -> LlmModelConfig:
        catalogs, catalog = await self._catalog()
        model = await self._prompter.text(
            "Chat model", suggestions=[entry.id for entry in catalog.chat]
        )
        provider = await self._ask_provider(catalogs, model) if catalogs.lists_models else None
        return LlmModelConfig(model=model, providers=() if provider is None else (provider,))

    async def ask_stt_model(self) -> SttModelConfig:
        _catalogs, catalog = await self._catalog()
        model = await self._prompter.text(
            "Speech-to-text model", suggestions=[entry.id for entry in catalog.transcription]
        )
        return SttModelConfig(model=model)

    async def ask_voice(self) -> VoiceConfig:
        while True:
            voice = await self._pick_voice()
            while True:
                answer = await self._prompter.choose(
                    _voice_label(voice), [_USE, _LISTEN, _CHOOSE_ANOTHER]
                )
                if answer == _USE:
                    return voice
                if answer == _CHOOSE_ANOTHER:
                    break
                await self._listen(voice)

    async def _pick_voice(self) -> VoiceConfig:
        if await self._prompter.choose("Voice provider", ["openrouter", "piper"]) == "piper":
            voice = await self._prompter.text(
                "Piper voice", suggestions=await self._piper_suggestions()
            )
            return PiperVoiceConfig(provider="piper", voice=voice)
        _catalogs, catalog = await self._catalog()
        model = await self._prompter.text(
            "Text-to-speech model", suggestions=[entry.id for entry in catalog.speech]
        )
        voices = next((entry.voices for entry in catalog.speech if entry.id == model), ())
        voice = (
            await self._prompter.choose("Voice", voices)
            if voices
            else await self._prompter.text("Voice")
        )
        return OpenRouterVoiceConfig(provider="openrouter", model=model, voice=voice)

    async def _listen(self, voice: VoiceConfig) -> None:
        try:
            sample = await self._checks.synthesize(self.draft.api, voice, self.draft.language)
            await self._play(sample)
        except CheckError as e:
            self._prompter.say(f"✗ {_voice_label(voice)}: {e}")

    async def _edit_list[T](self, kind: "_Kind[T]") -> None:
        while True:
            entries = list(kind.entries(self.draft))
            rows = [f"{index}. {kind.label(entry)}" for index, entry in enumerate(entries, 1)]
            add = f"add a fallback {kind.singular}" if entries else f"add a {kind.singular}"
            answer = await self._prompter.choose(kind.title, [*rows, add, _BACK])
            if answer == _BACK:
                return
            if answer == add:
                entries.append(await kind.ask(self))
            else:
                index = rows.index(answer)
                moves = [
                    *([_MOVE_UP] if index > 0 else []),
                    *([_MOVE_DOWN] if index < len(entries) - 1 else []),
                ]
                action = await self._prompter.choose(answer, [*moves, _REPLACE, _REMOVE, _BACK])
                if action == _REPLACE:
                    entries[index] = await kind.ask(self)
                elif action == _MOVE_UP:
                    entries[index - 1], entries[index] = entries[index], entries[index - 1]
                elif action == _MOVE_DOWN:
                    entries[index], entries[index + 1] = entries[index + 1], entries[index]
                elif action == _REMOVE:
                    del entries[index]
            self.draft = kind.with_entries(self.draft, tuple(entries))

    async def _check(self) -> None:
        sections = self._changed_sections()
        if "llm" in sections:
            self._prompter.say("Checking the chat models...")
            await self._check_list(_CHAT, lambda entry: self._checks.chat(self.draft.api, entry))
        samples: list[Audio] = []
        if "tts" in sections:
            self._prompter.say("Checking the voices...")

            async def synthesize(voice: VoiceConfig) -> str:
                samples.append(
                    await self._checks.synthesize(self.draft.api, voice, self.draft.language)
                )
                return "made a sample"

            await self._check_list(_VOICES, synthesize)
        if "stt" in sections:
            sample = samples[0] if samples else await self._sample()
            if sample is None:
                self._prompter.say(
                    "No voice can make a sample, so the speech-to-text models are not checked."
                )
                return

            async def transcribe(entry: SttModelConfig) -> str:
                return repr(
                    await self._checks.transcribe(
                        self.draft.api, entry, self.draft.language, sample
                    )
                )

            self._prompter.say("Checking the speech-to-text models...")
            await self._check_list(_STT, transcribe)

    async def _check_list[T](self, kind: "_Kind[T]", check: Callable[[T], Awaitable[str]]) -> None:
        entries = kind.entries(self.draft)
        kept: list[T] = []
        for index, entry in enumerate(entries):
            while True:
                try:
                    outcome = await check(entry)
                except CheckError as e:
                    self._prompter.say(f"✗ {kind.label(entry)}: {e}")
                    others = len(kept) + len(entries) - index - 1
                    answer = await self._prompter.choose(
                        f"{kind.label(entry)} failed",
                        [_KEEP, _CHOOSE_ANOTHER, *([_REMOVE] if others else [])],
                    )
                    if answer == _CHOOSE_ANOTHER:
                        entry = await kind.ask(self)
                        continue
                    if answer == _REMOVE:
                        break
                else:
                    self._prompter.say(f"✓ {kind.label(entry)}: {outcome}")
                kept.append(entry)
                break
        self.draft = kind.with_entries(self.draft, tuple(kept))

    async def _sample(self) -> Audio | None:
        for voice in self.draft.voices:
            try:
                return await self._checks.synthesize(self.draft.api, voice, self.draft.language)
            except CheckError:
                continue
        return None

    def _changes(self) -> dict[str, object]:
        old = self._before.settings()
        return {path: value for path, value in self.draft.settings().items() if old[path] != value}

    def _changed_sections(self) -> set[Section]:
        before, after = self._before, self.draft
        if before.api != after.api or before.language != after.language:
            return {"llm", "stt", "tts"}
        return {
            section
            for section, kind in _KINDS.items()
            if kind.entries(before) != kind.entries(after)
        }

    async def _ask_api(self) -> ApiConfig:
        api = self.draft.api
        url = api.url
        if "api.url" in self._fixed:
            self._prompter.say(f"api.url comes from {self._fixed['api.url']}.")
        else:
            url = await self._prompter.text("API URL", default=api.url or OPENROUTER_URL)
        key = api.key
        if "api.key" in self._fixed:
            self._prompter.say(f"api.key comes from {self._fixed['api.key']}.")
        elif not key or not await self._prompter.confirm("Keep the API key?", default=True):
            key = await self._prompter.secret("API key")
        zero_data_retention = await self._prompter.confirm(
            "Use only providers that keep no data?", default=api.zero_data_retention
        )
        return ApiConfig(url=url, key=key, zero_data_retention=zero_data_retention)

    async def _ask_language(self) -> Language:
        names = {f"{name} ({code})": code for code, name in LANGUAGE_NAMES.items()}
        answer = await self._prompter.choose(
            "Language",
            list(names),
            default=next(label for label, code in names.items() if code == self.draft.language),
        )
        return names[answer]

    async def _catalog(self) -> tuple[Catalogs, Catalog]:
        api = self.draft.api
        if self._catalogs is None or self._catalogs[0] != api:
            catalogs = self._open_catalogs(api)
            self._catalogs = (api, catalogs, await self._fetch_models(catalogs))
        _api, catalogs, catalog = self._catalogs
        return catalogs, catalog

    async def _fetch_models(self, catalogs: Catalogs) -> Catalog:
        if not catalogs.lists_models:
            self._prompter.say("The API cannot list its models, so type the model IDs.")
            return Catalog()
        self._prompter.say("Getting the model list...")
        try:
            return await catalogs.models()
        except CatalogError as e:
            self._prompter.say(f"Cannot get the model list, so type the model IDs: {e}")
            return Catalog()

    async def _ask_provider(self, catalogs: Catalogs, model: str) -> str | None:
        try:
            available = await catalogs.providers(model)
        except CatalogError as e:
            self._prompter.say(f"Cannot get the providers of {model}: {e}")
            return None
        if not available:
            return None
        answer = await self._prompter.choose(f"Provider of {model}", [_ANY, *available])
        return None if answer == _ANY else answer

    async def _piper_suggestions(self) -> tuple[str, ...]:
        language = self.draft.language
        if language not in self._piper_voices:
            catalogs, _catalog = await self._catalog()
            try:
                self._piper_voices[language] = await catalogs.piper_voices(language)
            except CatalogError as e:
                self._prompter.say(f"Cannot get the Piper voices: {e}")
                self._piper_voices[language] = ()
        return self._piper_voices[language]


@dataclass(frozen=True)
class _Kind[T]:
    title: str
    singular: str
    field: Literal["llm_models", "stt_models", "voices"]
    label: Callable[[T], str]
    ask: Callable[[_Wizard], Awaitable[T]]

    def entries(self, draft: Draft) -> Sequence[T]:
        return getattr(draft, self.field)

    def with_entries(self, draft: Draft, entries: tuple[T, ...]) -> Draft:
        return replace(draft, **{self.field: entries})


def _voice_label(voice: VoiceConfig) -> str:
    match voice:
        case OpenRouterVoiceConfig():
            return f"{voice.model} {voice.voice}"
        case PiperVoiceConfig():
            return f"piper {voice.voice}"


def _shown(path: str, value: object) -> str:
    if path in _SECRETS:
        return "<set>" if value else "not set"
    return json.dumps(value)


_CHAT = _Kind[LlmModelConfig](
    title="Chat models",
    singular="chat model",
    field="llm_models",
    label=lambda entry: f"{entry.model} @ {', '.join(entry.providers) or _ANY}",
    ask=_Wizard.ask_chat_model,
)
_STT = _Kind[SttModelConfig](
    title="Speech-to-text",
    singular="speech-to-text model",
    field="stt_models",
    label=lambda entry: entry.model,
    ask=_Wizard.ask_stt_model,
)
_VOICES = _Kind[VoiceConfig](
    title="Voices",
    singular="voice",
    field="voices",
    label=_voice_label,
    ask=_Wizard.ask_voice,
)
_KINDS: Mapping[Section, _Kind] = {"llm": _CHAT, "stt": _STT, "tts": _VOICES}
_TITLES: Mapping[Section, str] = {
    "api": "API",
    "language": "Language",
    "llm": _CHAT.title,
    "stt": _STT.title,
    "tts": _VOICES.title,
}
