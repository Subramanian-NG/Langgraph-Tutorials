import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import TOOLS


SYSTEM_PROMPTS = {
    "concise": (
        "You are a concise assistant. Use tools when they provide information "
        "you do not know directly. For arithmetic, use the math tools instead "
        "of doing the calculation yourself. Give the shortest useful answer."
    ),
    "tutor": (
        "You are a patient math tutor. Use tools for arithmetic, then explain "
        "the result step by step in beginner-friendly language. Keep the "
        "explanation focused."
    ),
}


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    if len(sys.argv) < 3:
        print("Usage:")
        print(
            ".\\.venv\\Scripts\\python.exe prompted_agent.py "
            '<concise|tutor> "your prompt"'
        )
        sys.exit(1)

    prompt_mode = sys.argv[1].lower()
    if prompt_mode not in SYSTEM_PROMPTS:
        print(f"Unknown prompt mode: {prompt_mode}")
        print(f"Available modes: {', '.join(SYSTEM_PROMPTS)}")
        sys.exit(1)

    user_message = " ".join(sys.argv[2:])
    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")

    agent = create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPTS[prompt_mode],
    )

    print(f"Model: {model}")
    print(f"Prompt mode: {prompt_mode}")
    print(f"User: {user_message}\n")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]}
    )

    final_message = result["messages"][-1]
    print("Agent output:")
    print(final_message.content)


if __name__ == "__main__":
    main()
