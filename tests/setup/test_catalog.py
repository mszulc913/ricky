from collections.abc import AsyncIterator, Mapping

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ricky.config.sections import ApiConfig
from ricky.setup.catalog import Catalog, CatalogClient, CatalogError, CatalogModel, catalog_client

CHAT_ENDPOINTS = ["/api/v1/chat/completions", "/api/v1/responses"]

MODELS: Mapping[str, list[dict[str, object]]] = {
    "": [
        {"id": "acme/tools", "endpoints": CHAT_ENDPOINTS, "supported_parameters": ["tools"]},
        {"id": "acme/kept", "endpoints": CHAT_ENDPOINTS, "supported_parameters": ["tools"]},
        {"id": "acme/no-tools", "endpoints": CHAT_ENDPOINTS, "supported_parameters": []},
        {"id": "acme/batch", "endpoints": ["/api/v1/batches"], "supported_parameters": ["tools"]},
    ],
    "transcription": [{"id": "acme/ears"}, {"id": "acme/kept-ears"}],
    "speech": [
        {"id": "acme/voice", "supported_voices": ["anna", "bob"]},
        {"id": "acme/kept-voice", "supported_voices": None},
    ],
}

RETENTION_FREE = [
    {"model_id": "acme/kept", "tag": "acme/zdr"},
    {"model_id": "acme/kept", "tag": "beta"},
    {"model_id": "acme/kept-ears", "tag": "acme"},
    {"model_id": "acme/kept-voice", "tag": "acme"},
]

ENDPOINTS = [{"tag": "acme/zdr"}, {"tag": "acme/fast"}, {"tag": "beta"}, {"tag": "gamma"}]

PIPER_VOICES = {
    "pl_PL-gosia-medium": {"language": {"family": "pl"}},
    "en_US-lessac-low": {"language": {"family": "en"}},
    "pl_PL-darkman-medium": {"language": {"family": "pl"}},
}


class FakeOpenRouter:
    def __init__(self, server: TestServer) -> None:
        self.server = server
        self.paths: list[str] = []
        self.failing = False

    def client(self, *, zero_data_retention: bool) -> CatalogClient:
        return CatalogClient(
            str(self.server.make_url("/api/v1/")),
            zero_data_retention=zero_data_retention,
            piper_voices_url=str(self.server.make_url("/voices.json")),
        )

    async def models(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path_qs)
        if self.failing:
            return web.Response(status=503)
        return web.json_response({"data": MODELS[request.query.get("output_modalities", "")]})

    async def endpoints(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path_qs)
        return web.json_response({"data": {"endpoints": ENDPOINTS}})

    async def retention_free(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path_qs)
        return web.json_response({"data": RETENTION_FREE})

    async def piper_voices(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path_qs)
        return web.json_response(PIPER_VOICES)


@pytest.fixture
async def openrouter() -> AsyncIterator[FakeOpenRouter]:
    app = web.Application()
    server = TestServer(app)
    fake = FakeOpenRouter(server)
    app.router.add_get("/api/v1/models", fake.models)
    app.router.add_get("/api/v1/models/{author}/{slug}/endpoints", fake.endpoints)
    app.router.add_get("/api/v1/endpoints/zdr", fake.retention_free)
    app.router.add_get("/voices.json", fake.piper_voices)
    async with server:
        yield fake


@pytest.mark.parametrize(
    ("url", "lists_models"),
    [
        ("", True),
        ("https://openrouter.ai/api/v1", True),
        ("https://openrouter.ai/api/v1/", True),
        ("https://api.openai.com/v1", False),
    ],
)
async def test_only_openrouter_lists_its_models(url: str, lists_models: bool) -> None:
    client = catalog_client(ApiConfig(url=url))

    assert client.lists_models is lists_models


async def test_the_catalog_lists_chat_models_with_tools_and_the_speech_models(
    openrouter: FakeOpenRouter,
) -> None:
    client = openrouter.client(zero_data_retention=False)

    catalog = await client.models()

    assert catalog == Catalog(
        chat=(CatalogModel("acme/tools"), CatalogModel("acme/kept")),
        transcription=(CatalogModel("acme/ears"), CatalogModel("acme/kept-ears")),
        speech=(CatalogModel("acme/voice", ("anna", "bob")), CatalogModel("acme/kept-voice")),
    )


async def test_the_catalog_keeps_only_models_with_a_retention_free_endpoint(
    openrouter: FakeOpenRouter,
) -> None:
    client = openrouter.client(zero_data_retention=True)

    catalog = await client.models()

    assert catalog == Catalog(
        chat=(CatalogModel("acme/kept"),),
        transcription=(CatalogModel("acme/kept-ears"),),
        speech=(CatalogModel("acme/kept-voice"),),
    )


@pytest.mark.parametrize(
    ("zero_data_retention", "providers"),
    [
        (False, ("acme", "beta", "gamma")),
        (True, ("acme", "beta")),
    ],
)
async def test_the_providers_of_a_model_are_its_endpoint_providers(
    openrouter: FakeOpenRouter, zero_data_retention: bool, providers: tuple[str, ...]
) -> None:
    client = openrouter.client(zero_data_retention=zero_data_retention)

    listed = await client.providers("acme/kept")

    assert listed == providers


async def test_the_retention_free_endpoints_are_fetched_once(openrouter: FakeOpenRouter) -> None:
    client = openrouter.client(zero_data_retention=True)

    await client.models()
    await client.providers("acme/kept")

    assert openrouter.paths == [
        "/api/v1/models",
        "/api/v1/models?output_modalities=transcription",
        "/api/v1/models?output_modalities=speech",
        "/api/v1/endpoints/zdr",
        "/api/v1/models/acme/kept/endpoints",
    ]


async def test_a_client_without_a_model_list_asks_nothing(openrouter: FakeOpenRouter) -> None:
    client = CatalogClient(None, zero_data_retention=True)

    catalog = await client.models()
    providers = await client.providers("acme/kept")

    assert (catalog, providers, openrouter.paths) == (Catalog(), (), [])


async def test_the_piper_voices_are_those_of_the_language(openrouter: FakeOpenRouter) -> None:
    client = openrouter.client(zero_data_retention=False)

    voices = await client.piper_voices("pl")

    assert voices == ("pl_PL-darkman-medium", "pl_PL-gosia-medium")


async def test_a_failed_request_is_a_catalog_error(openrouter: FakeOpenRouter) -> None:
    openrouter.failing = True
    client = openrouter.client(zero_data_retention=False)

    with pytest.raises(CatalogError, match="status 503"):
        await client.models()
