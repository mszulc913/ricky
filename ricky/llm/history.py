from collections.abc import Sequence

from ricky.llm.types import Message


class History:
    def messages(self) -> Sequence[Message]:
        return ()

    def add_message(self, message: Message) -> None: ...

    def start_session(self) -> None: ...

    def close_session(self) -> None: ...
