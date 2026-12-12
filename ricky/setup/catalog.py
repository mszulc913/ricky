from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import quote, urlparse

import aiohttp
from pydantic import BaseModel, ValidationError

from ricky.config.sections import ApiConfig, Language
from ricky.http import api_base

OPENROUTER_URL = "https://openrouter.ai/api/v1"
PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json"

_CHAT_ENDPOINT = "/api/v1/chat/completions"
_TIMEOUT = aiohttp.ClientTimeout(total=30)


class CatalogError(Exception): ...


@dataclass(frozen=True)
class CatalogModel:
    id: str
    voices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Catalog:
    chat: tuple[CatalogModel, ...] = ()
    transcription: tuple[CatalogModel, ...] = ()
    speech: tuple[CatalogModel, ...] = ()


class CatalogClient:
    def __init__(
        self,
        models_url: str | None,
        *,
        zero_data_retention: bool,
        piper_voices_url: str = PIPER_VOICES_URL,
    ) -> None:
        self._models_url = models_url
        self._zero_data_retention = zero_data_retention
        self._piper_voices_url = piper_voices_url
        self._zero_data_retention_endpoints: frozenset[tuple[str, str]] | None = None

    @property
    def lists_models(self) -> bool:
        return self._models_url is not None

    async def models(self) -> Catalog:
        if self._models_url is None:
            return Catalog()
        chat = await self._models("models")
        transcription = await self._models("models?output_modalities=transcription")
        speech = await self._models("models?output_modalities=speech")
        if self._zero_data_retention:
            endpoints = await self._retention_free_endpoints()
            allowed = {model for model, _tag in endpoints}
            chat = [model for model in chat if model.id in allowed]
            transcription = [model for model in transcription if model.id in allowed]
            speech = [model for model in speech if model.id in allowed]
        return Catalog(
            chat=tuple(
                CatalogModel(model.id)
                for model in chat
                if "tools" in model.supported_parameters and _CHAT_ENDPOINT in model.endpoints
            ),
            transcription=tuple(CatalogModel(model.id) for model in transcription),
            speech=tuple(
                CatalogModel(model.id, tuple(model.supported_voices or ())) for model in speech
            ),
        )

    async def providers(self, model: str) -> tuple[str, ...]:
        if self._models_url is None:
            return ()
        try:
            listing = _WireEndpointList.model_validate(
                await self._get(self._at(f"models/{quote(model, safe='/')}/endpoints"))
            )
        except ValidationError as e:
            raise CatalogError(f"the provider list of {model} has an unknown format: {e}") from e
        tags = [endpoint.tag for endpoint in listing.data.endpoints]
        if self._zero_data_retention:
            allowed = await self._retention_free_endpoints()
            tags = [tag for tag in tags if (model, tag) in allowed]
        return tuple(dict.fromkeys(tag.split("/")[0] for tag in tags))

    async def piper_voices(self, language: Language) -> tuple[str, ...]:
        voices = await self._get(self._piper_voices_url)
        if not isinstance(voices, dict):
            raise CatalogError(f"{self._piper_voices_url} is not a voice list")
        try:
            return tuple(
                sorted(
                    key
                    for key, voice in voices.items()
                    if _WirePiperVoice.model_validate(voice).language.family == language
                )
            )
        except ValidationError as e:
            raise CatalogError(f"{self._piper_voices_url} has an unknown voice format: {e}") from e

    async def _models(self, path: str) -> "list[_WireModel]":
        try:
            return _WireModelList.model_validate(await self._get(self._at(path))).data
        except ValidationError as e:
            raise CatalogError(f"the model list has an unknown format: {e}") from e

    async def _retention_free_endpoints(self) -> frozenset[tuple[str, str]]:
        if self._zero_data_retention_endpoints is None:
            try:
                listing = _WireRetentionFreeList.model_validate(
                    await self._get(self._at("endpoints/zdr"))
                )
            except ValidationError as e:
                raise CatalogError(f"the endpoint list has an unknown format: {e}") from e
            self._zero_data_retention_endpoints = frozenset(
                (endpoint.model_id, endpoint.tag) for endpoint in listing.data
            )
        return self._zero_data_retention_endpoints

    def _at(self, path: str) -> str:
        return f"{self._models_url}{path}"

    async def _get(self, url: str) -> object:
        try:
            async with (
                aiohttp.ClientSession(timeout=_TIMEOUT, trust_env=True) as session,
                session.get(url) as response,
            ):
                if response.status != 200:
                    raise CatalogError(f"{url}: status {response.status}")
                return await response.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError, ValueError) as e:
            raise CatalogError(f"{url}: {e}") from e


def catalog_client(api: ApiConfig) -> CatalogClient:
    base_url = api_base(api.url, OPENROUTER_URL)
    openrouter = urlparse(base_url).hostname == urlparse(OPENROUTER_URL).hostname
    return CatalogClient(
        base_url if openrouter else None, zero_data_retention=api.zero_data_retention
    )


class _WireModel(BaseModel):
    id: str
    endpoints: Sequence[str] = ()
    supported_parameters: Sequence[str] = ()
    supported_voices: Sequence[str] | None = None


class _WireModelList(BaseModel):
    data: list[_WireModel]


class _WireEndpoint(BaseModel):
    tag: str


class _WireEndpoints(BaseModel):
    endpoints: list[_WireEndpoint]


class _WireEndpointList(BaseModel):
    data: _WireEndpoints


class _WireRetentionFreeEndpoint(BaseModel):
    model_id: str
    tag: str


class _WireRetentionFreeList(BaseModel):
    data: list[_WireRetentionFreeEndpoint]


class _WirePiperLanguage(BaseModel):
    family: str


class _WirePiperVoice(BaseModel):
    language: _WirePiperLanguage
