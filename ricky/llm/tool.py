import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError, create_model
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
from pydantic_core import CoreSchema

from ricky.llm.types import Effect, Image, ToolSpec

MAX_RESULT_CHARACTERS = 4_000


class ToolFunction(Protocol):
    __name__: str

    def __call__(self, *args: Any, **kwargs: Any) -> Awaitable[str]: ...


@dataclass
class ToolResult:
    result: str
    is_error: bool = False
    effects: Sequence[Effect] = ()
    images: Sequence[Image] = ()

    @classmethod
    def error(cls, message: str) -> Self:
        return cls(json.dumps({"error": message}), is_error=True)


class ToolArgs(BaseModel):
    model_config = ConfigDict(frozen=True)


class Tool[ArgsT: ToolArgs](ABC):
    name: str

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    def args_type(self) -> type[ArgsT]:
        return _get_args_type(type(self))

    @property
    def parameters(self) -> dict[str, JsonValue]:
        return self.args_type.model_json_schema(schema_generator=_UntitledSchema)

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    async def run(self, args: Mapping[str, object]) -> ToolResult:
        try:
            args_parsed = self.args_type.model_validate(args)
        except ValidationError as e:
            return ToolResult.error(f"Invalid arguments: {e}")
        return await self._run(args_parsed)

    @abstractmethod
    async def _run(self, args: ArgsT) -> ToolResult: ...


class ToolError(Exception): ...


class FunctionTool(Tool[ToolArgs]):
    def __init__(self, function: ToolFunction) -> None:
        doc = inspect.getdoc(function)
        if not doc:
            raise TypeError(f"the tool {function.__name__} has no docstring")
        self.name = function.__name__
        self._description = "\n\n".join(" ".join(part.split()) for part in doc.split("\n\n"))
        self._args_type = _function_args_type(function)
        self._function = function

    @property
    def description(self) -> str:
        return self._description

    @property
    def args_type(self) -> type[ToolArgs]:
        return self._args_type

    async def _run(self, args: ToolArgs) -> ToolResult:
        try:
            return ToolResult(await self._function(**dict(args)))
        except ToolError as e:
            return ToolResult.error(str(e))


class _UntitledSchema(GenerateJsonSchema):
    def field_title_should_be_set(self, schema: object) -> bool:  # noqa: ARG002
        return False

    def generate(self, schema: CoreSchema, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        json_schema = super().generate(schema, mode)
        json_schema.pop("title", None)
        for definition in json_schema.get("$defs", {}).values():
            definition.pop("title", None)
        return json_schema


def _get_args_type[ArgsT: ToolArgs](tool_cls: type[Tool[ArgsT]]) -> type[ArgsT]:
    for base in tool_cls.__mro__:
        for orig_base in getattr(base, "__orig_bases__", ()):
            if get_origin(orig_base) is Tool:
                (args_type,) = get_args(orig_base)
                return args_type
    raise TypeError(f"no concrete ArgsT on {tool_cls}")


def _function_args_type(function: ToolFunction) -> type[ToolArgs]:
    hints = get_type_hints(function, include_extras=True)
    fields: dict[str, Any] = {
        name: (
            hints[name],
            ... if parameter.default is inspect.Parameter.empty else parameter.default,
        )
        for name, parameter in inspect.signature(function).parameters.items()
    }
    return create_model(f"{function.__name__}_args", __base__=ToolArgs, **fields)
