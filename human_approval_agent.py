import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


@tool
def close_ticket(ticket_id: str, resolution: str) -> str:
    """Close a support ticket with a resolution note.

    Use this only when the user explicitly asks to close or resolve a ticket.
    """
    return f"Ticket {ticket_id} closed with resolution: {resolution}"


def print_interrupts(interrupts) -> None:
    for interrupt in interrupts:
        value = interrupt.value
        for request in value["action_requests"]:
            print("Approval required:")
            print(request["description"])
            print()


def print_final_answer(result) -> None:
    state = result.value
    final_message = state["messages"][-1]
    print("Agent output:")
    print(final_message.content)


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    thread_id = "human-approval-demo"
    config = {"configurable": {"thread_id": thread_id}}

    agent = create_agent(
        model=model,
        tools=[close_ticket],
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "close_ticket": {"allowed_decisions": ["approve", "reject"]},
                },
                description_prefix="Ticket closure requires approval",
            )
        ],
        checkpointer=InMemorySaver(),
        system_prompt=(
            "You are a support workflow assistant. When the user asks to close "
            "a ticket, call close_ticket with the ticket id and resolution. Do "
            "not claim the ticket is closed unless the tool succeeds."
        ),
    )

    user_message = (
        " ".join(sys.argv[1:])
        or "Close ticket ticket_1234 as resolved because the customer confirmed the password reset works."
    )

    print(f"Model: {model}")
    print(f"Thread ID: {thread_id}")
    print(f"User: {user_message}\n")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
        version="v2",
    )

    if not result.interrupts:
        print_final_answer(result)
        return

    print_interrupts(result.interrupts)
    decision = input("Approve tool call? [approve/reject]: ").strip().lower()

    if decision not in {"approve", "reject"}:
        print("Expected approve or reject. Exiting without resuming.")
        return

    resume_result = agent.invoke(
        Command(resume={"decisions": [{"type": decision}]}),
        config=config,
        version="v2",
    )

    print()
    print_final_answer(resume_result)


if __name__ == "__main__":
    main()
