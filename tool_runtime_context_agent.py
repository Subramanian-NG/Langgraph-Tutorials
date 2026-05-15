import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool


@dataclass
class TicketContext:
    ticket_id: str
    user_id: str
    user_role: str


@tool
def close_current_ticket(resolution: str, runtime: ToolRuntime[TicketContext]) -> str:
    """Close the current ticket with a resolution note.

    Use this when the user asks to close or resolve the current ticket. The user
    does not need to provide the ticket id.
    """
    context = runtime.context

    if context.user_role != "support_agent":
        return f"User {context.user_id} is not allowed to close tickets."

    return (
        f"Ticket {context.ticket_id} closed by {context.user_id} "
        f"with resolution: {resolution}"
    )


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    user_message = (
        " ".join(sys.argv[1:])
        or "Close this ticket because the customer confirmed the password reset works."
    )

    agent = create_agent(
        model=model,
        tools=[close_current_ticket],
        context_schema=TicketContext,
        system_prompt=(
            "You are a support workflow assistant. If the user asks to close "
            "this ticket, use the close_current_ticket tool. Do not ask the user "
            "for the ticket id; the tool receives it from runtime context."
        ),
    )

    context = TicketContext(
        ticket_id="ticket_1234",
        user_id="support_user_42",
        user_role="support_agent",
    )

    print(f"Model: {model}")
    print(f"Runtime ticket_id: {context.ticket_id}")
    print(f"Runtime user_id: {context.user_id}")
    print(f"Runtime user_role: {context.user_role}")
    print(f"User: {user_message}\n")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        context=context,
    )

    final_message = result["messages"][-1]
    print("Agent output:")
    print(final_message.content)


if __name__ == "__main__":
    main()
