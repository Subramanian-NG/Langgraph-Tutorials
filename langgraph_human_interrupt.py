import re
import sys
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class TicketState(TypedDict):
    user_message: str
    ticket_id: str
    resolution: str
    approved: bool
    answer: str


def parse_ticket_request(state: TicketState) -> dict:
    user_message = state["user_message"]
    ticket_match = re.search(r"ticket[_ -]?\d+", user_message, re.IGNORECASE)
    ticket_id = ticket_match.group(0).replace(" ", "_").replace("-", "_") if ticket_match else "unknown_ticket"

    resolution = "No resolution provided."
    if "because" in user_message.lower():
        resolution = user_message.split("because", maxsplit=1)[1].strip().rstrip(".")

    return {
        "ticket_id": ticket_id,
        "resolution": resolution,
    }


def approval_node(state: TicketState) -> dict:
    decision = interrupt(
        {
            "action": "close_ticket",
            "ticket_id": state["ticket_id"],
            "resolution": state["resolution"],
            "question": "Approve closing this ticket?",
        }
    )

    return {"approved": bool(decision["approved"])}


def route_after_approval(state: TicketState) -> Literal["close_ticket", "reject_ticket"]:
    if state["approved"]:
        return "close_ticket"
    return "reject_ticket"


def close_ticket_node(state: TicketState) -> dict:
    return {
        "answer": (
            f"Ticket {state['ticket_id']} closed with resolution: "
            f"{state['resolution']}"
        )
    }


def reject_ticket_node(state: TicketState) -> dict:
    return {
        "answer": (
            f"Ticket {state['ticket_id']} was not closed because approval was rejected."
        )
    }


def build_graph():
    builder = StateGraph(TicketState)

    builder.add_node("parse_ticket_request", parse_ticket_request)
    builder.add_node("approval", approval_node)
    builder.add_node("close_ticket", close_ticket_node)
    builder.add_node("reject_ticket", reject_ticket_node)

    builder.add_edge(START, "parse_ticket_request")
    builder.add_edge("parse_ticket_request", "approval")
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        ["close_ticket", "reject_ticket"],
    )
    builder.add_edge("close_ticket", END)
    builder.add_edge("reject_ticket", END)

    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    user_message = (
        " ".join(sys.argv[1:])
        or "Close ticket_1234 because the customer confirmed the password reset works."
    )
    config = {"configurable": {"thread_id": "manual-interrupt-demo"}}
    graph = build_graph()

    result = graph.invoke(
        {
            "user_message": user_message,
            "ticket_id": "",
            "resolution": "",
            "approved": False,
            "answer": "",
        },
        config=config,
        version="v2",
    )

    if not result.interrupts:
        print(result.value["answer"])
        return

    interrupt_payload = result.interrupts[0].value
    print("Graph interrupted for human approval:")
    print(f"Action: {interrupt_payload['action']}")
    print(f"Ticket: {interrupt_payload['ticket_id']}")
    print(f"Resolution: {interrupt_payload['resolution']}")
    print(f"Question: {interrupt_payload['question']}")
    print()

    decision = input("Approve? [approve/reject]: ").strip().lower()
    approved = decision == "approve"

    resumed = graph.invoke(
        Command(resume={"approved": approved}),
        config=config,
        version="v2",
    )

    print()
    print("Graph output:")
    print(resumed.value["answer"])


if __name__ == "__main__":
    main()
