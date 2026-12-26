"""Small in-memory conversation object; histories are isolated per instance."""
class Conversation:
    def __init__(self):
        self.messages: list[dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError("Only user and assistant roles are supported.")
        if not content.strip():
            raise ValueError("Message cannot be empty.")
        self.messages.append({"role": role, "content": content})

    def history(self) -> list[dict[str, str]]:
        return [message.copy() for message in self.messages]
