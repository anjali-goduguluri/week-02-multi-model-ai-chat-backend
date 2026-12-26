"""Interactive CLI for the Week 02 multi-model chat backend."""
from chat_backend.providers import get_provider, ProviderError
from chat_backend.conversation import Conversation
from chat_backend.streaming import simulated_stream
import asyncio

def main():
    print("=" * 54)
    print("WEEK 02 - MULTI-MODEL AI CHAT BACKEND")
    print("=" * 54)
    print("Providers: mock | openai | gemini")
    selected = input("Choose provider [mock]: ").strip().lower() or "mock"
    try:
        provider = get_provider(selected)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return

    conversation = Conversation()
    print(f"\nUsing {selected}. Type /exit to quit, /stream to simulate streaming.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if prompt.lower() in ("/exit", "exit", "quit"):
            print("Goodbye!")
            break
        if not prompt:
            print("Please enter a non-empty message.")
            continue
        if prompt == "/stream":
            chunks = ["This is ", "a simulated ", "streaming response."]
            async def show():
                print("Assistant: ", end="", flush=True)
                async for chunk in simulated_stream(chunks):
                    print(chunk, end="", flush=True)
                print()
            try:
                asyncio.run(show())
            except RuntimeError as exc:
                print(f"Stream error: {exc}")
            continue

        try:
            result = provider.generate(prompt, conversation.history())
            conversation.add("user", prompt)
            conversation.add("assistant", result.text)
            print(f"Assistant [{result.provider}/{result.mode}]: {result.text}")
            if result.usage:
                print(f"Usage: {result.usage}")
        except ProviderError as exc:
            print(f"Request error: {exc}")
        except Exception as exc:
            print(f"Unexpected error: {type(exc).__name__}. The chat can continue.")

if __name__ == "__main__":
    main()
