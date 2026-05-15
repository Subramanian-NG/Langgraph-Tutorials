import os
import sys

from dotenv import load_dotenv

from langgraph_router import build_graph


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:]) or "What time is it now?"
    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    graph = build_graph()

    initial_state = {
        "user_message": user_message,
        "model": model,
        "route": "",
        "answer": "",
    }

    print(f"Model: {model}")
    print(f"User: {user_message}\n")
    print("Streaming graph updates:\n")

    for update in graph.stream(initial_state, stream_mode="updates"):
        print(update)


if __name__ == "__main__":
    main()
