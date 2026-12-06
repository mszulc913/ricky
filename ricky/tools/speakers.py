import json

from pydantic import Field

from ricky.llm.tool import Tool, ToolArgs, ToolResult
from ricky.speakers.speakers import RECOGNIZE_SPEAKER, Outcome, SpeakerError, Speakers


class RecognizeSpeakerArgs(ToolArgs):
    utterance_id: str = Field(description="The id of the utterance, such as u3.")
    speaker: str = Field(
        description="The id of a known speaker from <speakers>, or the name the person gave."
    )


class RecognizeSpeaker(Tool[RecognizeSpeakerArgs]):
    name = RECOGNIZE_SPEAKER

    def __init__(self, speakers: Speakers) -> None:
        self._speakers = speakers

    @property
    def description(self) -> str:
        return (
            "Tell who spoke an utterance. The result tells you what happened: "
            f'"{Outcome.ADDED}": you know the voice of that speaker better now. '
            f'"{Outcome.NEW_SPEAKER}": you know a new speaker. '
            f'"{Outcome.SAVED}": the name is saved until the voice is heard more or named '
            "again. "
            f'"{Outcome.UNCHANGED}": you knew this already. '
            '"corrected": true means that an earlier wrong name was removed.'
        )

    async def _run(self, args: RecognizeSpeakerArgs) -> ToolResult:
        try:
            result = self._speakers.answer(args.utterance_id, args.speaker)
        except SpeakerError as error:
            return ToolResult.error(str(error))
        return ToolResult(
            json.dumps(
                {
                    "result": result.outcome.value,
                    "speaker": None if result.speaker is None else result.speaker.id,
                    "name": result.name,
                    "utterances": result.utterance_ids,
                    "corrected": result.corrected,
                }
            )
        )
