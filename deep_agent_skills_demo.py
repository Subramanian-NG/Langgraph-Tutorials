import os
import sys
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from agent_tools import calculate_discount


DEFAULT_TASK = (
    "Use the refund investigation skill. A customer bought a monitor for $320 "
    "with a 15 percent promotional discount. The replacement arrived damaged. "
    "Calculate the refund baseline and recommend what support should do."
)


def load_skill_files() -> dict:
    skill_path = Path("skills/refund-investigation/SKILL.md")
    skill_content = skill_path.read_text(encoding="utf-8")

    return {
        "/skills/refund-investigation/SKILL.md": create_file_data(skill_content)
    }


def print_tool_activity(result: dict) -> None:
    for message in result["messages"]:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            tool_names = [tool_call["name"] for tool_call in tool_calls]
            print(f"Model requested tools: {tool_names}")

        if getattr(message, "type", None) == "tool":
            print(f"Tool result from {message.name}: {message.content}")


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    user_message = " ".join(sys.argv[1:]) or DEFAULT_TASK

    agent = create_deep_agent(
        model=model,
        tools=[calculate_discount],
        skills=["/skills/"],
        checkpointer=InMemorySaver(),
        system_prompt=(
            "You are a support operations analyst. Use relevant skills when "
            "they apply. Use tools for calculations."
        ),
    )

    print(f"Model: {model}")
    print("Deep agent skills demo")
    print("Skill path: /skills/refund-investigation/SKILL.md")
    print(f"User: {user_message}")
    print()

    result = agent.invoke(
        {
            "messages": [{"role": "user", "content": user_message}],
            "files": load_skill_files(),
        },
        config={
            "configurable": {"thread_id": "skills-demo-thread"},
            "run_name": "deep_agent_skills_demo",
            "tags": ["tutorial", "deepagents", "skills"],
        },
    )

    print_tool_activity(result)
    print()
    print("Final answer:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
