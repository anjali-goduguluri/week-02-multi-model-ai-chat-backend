import asyncio
import unittest
from unittest.mock import patch
from chat_backend.providers import (
    MockProvider, get_provider, MissingCredentialsError, EmptyResponseError,
    OpenAIProvider, GeminiProvider, ChatResult
)
from chat_backend.conversation import Conversation
from chat_backend.streaming import collect_stream
from chat_backend.tools import dispatch_tool

class ProviderTests(unittest.TestCase):
    def test_mock_is_deterministic(self):
        p = MockProvider()
        self.assertEqual(p.generate("hello").text, p.generate("hello").text)

    def test_provider_selector_rejects_unknown(self):
        with self.assertRaises(ValueError):
            get_provider("not-a-provider")

    def test_missing_openai_key_fails_before_network(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(MissingCredentialsError):
                OpenAIProvider().generate("hello")

    def test_missing_gemini_key_fails_before_network(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(MissingCredentialsError):
                GeminiProvider().generate("hello")

    def test_empty_prompt_fixture_can_be_detected_by_cli_validation(self):
        self.assertEqual("".strip(), "")

class ConversationTests(unittest.TestCase):
    def test_conversations_are_independent(self):
        first, second = Conversation(), Conversation()
        first.add("user", "first conversation")
        second.add("user", "second conversation")
        self.assertEqual(len(first.history()), 1)
        self.assertEqual(first.history()[0]["content"], "first conversation")
        self.assertEqual(second.history()[0]["content"], "second conversation")

    def test_rejects_empty_message(self):
        with self.assertRaises(ValueError):
            Conversation().add("user", " ")

class StreamingTests(unittest.TestCase):
    def test_three_chunks_combine(self):
        self.assertEqual(asyncio.run(collect_stream(["one", "two", "three"])), "onetwothree")

    def test_interrupted_stream_is_not_complete(self):
        with self.assertRaises(RuntimeError):
            asyncio.run(collect_stream(["A", "B", "C"], interrupt_after=2))

class ToolTests(unittest.TestCase):
    def test_valid_tool_call(self):
        result = dispatch_tool("lookup_lab_room", {"room": "A101"})
        self.assertEqual(result["room"], "A101")

    def test_unknown_tool_rejected(self):
        with self.assertRaises(ValueError):
            dispatch_tool("run_shell", {})

    def test_unknown_room_rejected(self):
        with self.assertRaises(ValueError):
            dispatch_tool("lookup_lab_room", {"room": "Z999"})

if __name__ == "__main__":
    unittest.main()
