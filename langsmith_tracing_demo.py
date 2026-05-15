import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import add_numbers, multiply_numbers


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    tracing_enabled = os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
    has_langsmith_key = bool(os.environ.get("LANGSMITH_API_KEY"))
    project = os.environ.get("LANGSMITH_PROJECT", "default")
    endpoint = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    user_message = (
        " ".join(sys.argv[1:])
        or "What is 12 plus 8, then multiply the result by 3?"
    )

    agent = create_agent(
        model=model,
        tools=[add_numbers, multiply_numbers],
        system_prompt=(
            "You are a math assistant. Use the available tools for arithmetic. "
            "Do not do arithmetic mentally when a tool can do it."
        ),
    )

    print(f"Model: {model}")
    print(f"LangSmith tracing enabled: {tracing_enabled}")
    print(f"LangSmith API key configured: {has_langsmith_key}")
    print(f"LangSmith project: {project}")
    print(f"LangSmith endpoint: {endpoint}")
    print(f"User: {user_message}")
    print()

    if not tracing_enabled:
        print('Tracing is off. Set LANGSMITH_TRACING="true" in .env to upload traces.')
        print()

    if tracing_enabled and not has_langsmith_key:
        print("Tracing is on, but LANGSMITH_API_KEY is empty.")
        print()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config={
            "run_name": "langsmith_tracing_demo",
            "tags": ["tutorial", "langsmith", "tool-calling"],
            "metadata": {
                "lesson": "store_after_langgraph",
                "demo": "langsmith_tracing",
            },
        },
    )

    print("Agent output:")
    print(result["messages"][-1].content)

    if tracing_enabled and has_langsmith_key:
        print()
        print("Open LangSmith and look for the project shown above.")
        print("The trace should show model -> tools -> model.")
        print("If you still cannot find it, check the default project and your selected workspace.")


if __name__ == "__main__":
    main()
