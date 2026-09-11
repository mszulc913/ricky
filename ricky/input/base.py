from abc import ABC, abstractmethod


class Input(ABC):
    @abstractmethod
    async def run(self) -> None: ...
