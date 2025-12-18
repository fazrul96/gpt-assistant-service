from collections import deque


class ShortTermMemory:
    def __init__(self, max_items: int = 5):
        self.max_items = max_items
        self.buffer = deque(maxlen=max_items)

    def add(self, text: str):
        self.buffer.append(text)

    def render(self) -> str:
        return "\n".join(self.buffer)

    def recent(self) -> str:
        return self.render()
