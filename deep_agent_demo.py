import os
import sys

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import calculate_discount


DEFAULT_TASK = (
    "Analyze this support refund case. A customer bought a monitor for $320 "
    "with a 15 percent promotional discount. They returned it after receiving "
    "a damaged replacement. Create a short investigation plan, use the discount "
    "tool to calculate the refund baseline, save your working notes in your "
    "filesystem, then give the final recommendation."
)


def print_tool_activity(result: dict) -> None:
    for message in result["messages"]:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            tool_names = [tool_call["name"] for tool_call in tool_calls]
            print(f"Model requested tools: {tool_names}")

        if getattr(message, "type", None) == "tool":
            print(f"Tool result from {message.name}: {message.content}")


def print_final_answer(result: dict) -> None:
    print("Final answer:")
    print(result["messages"][-1].content)


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    user_message = " ".join(sys.argv[1:]) or DEFAULT_TASK

    regular_agent = create_agent(
        model=model,
        tools=[calculate_discount],
        system_prompt=(
            "You are a careful support operations analyst. Use tools for "
            "calculations. For multi-step tasks, make a short plan and provide "
            "a concise final recommendation."
        ),
    )

    deep_agent = create_deep_agent(
        model=model,
        tools=[calculate_discount],
        system_prompt=(
            "You are a careful support operations analyst. For multi-step tasks, "
            "make a short plan, use tools for calculations, use your filesystem "
            "for working notes, and then provide a concise final recommendation. "
            "Do not claim that filesystem notes were saved to the user's local "
            "project files; they are agent working files."
        ),
    )

    input_data = {"messages": [{"role": "user", "content": user_message}]}

    print(f"Model: {model}")
    print(f"Task: {user_message}")
    print()

    print("=== Regular create_agent ===")
    print("Available explicit tool: calculate_discount")
    regular_result = regular_agent.invoke(
        input_data,
        config={
            "run_name": "regular_agent_side_of_deep_agent_demo",
            "tags": ["tutorial", "regular-agent"],
        },
    )
    print_tool_activity(regular_result)
    print_final_answer(regular_result)
    print()

    print("=== Deep create_deep_agent ===")
    print("Available business tool: calculate_discount")
    print("Additional harness: planning behavior and agent filesystem tools")
    deep_result = deep_agent.invoke(
        input_data,
        config={
            "run_name": "deep_agent_side_of_deep_agent_demo",
            "tags": ["tutorial", "deepagents"],
        },
    )
    print_tool_activity(deep_result)
    print_final_answer(deep_result)


if __name__ == "__main__":
    main()
