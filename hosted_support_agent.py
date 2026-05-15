import os

from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import calculate_discount


load_dotenv()

model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")

agent = create_agent(
    model=model,
    tools=[calculate_discount],
    system_prompt=(
        "You are a hosted support assistant. Help support agents reason about "
        "refund and discount questions. Use calculate_discount when a refund "
        "or final price depends on a percentage discount."
    ),
)
