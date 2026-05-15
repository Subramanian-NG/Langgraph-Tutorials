# LangChain Tutorials

This workspace contains practical LangChain examples for learning agents by
building them step by step.

## Setup

1. Create a Python virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add your Google API key to `.env`:
   ```bash
   GOOGLE_API_KEY="your_api_key_here"
   LANGCHAIN_MODEL="google_genai:gemini-3.1-flash-lite-preview"
   ```
4. Run the sample agent:
   ```bash
   .\.venv\Scripts\python.exe basic_agent.py
   ```

## Lesson 1: Basic Tool-Calling Agent

`basic_agent.py` demonstrates the core agent loop:

```text
user message -> model -> tool request -> agent runtime -> tool result -> model -> final answer
```

The important pieces are:

- **Model**: the LLM that understands the user message and decides what to do.
- **Tool**: a normal Python function exposed with `@tool`.
- **Agent runtime**: the LangChain system created by `create_agent()` that calls the model, executes valid tool calls, and returns the final answer.
- **Messages**: the structured conversation input passed to `agent.invoke()`.

In this lesson, the model receives one available tool:

```python
@tool
def get_current_time() -> str:
    """Get the current local date and time."""
```

When the user asks `What time is it now?`, the model should request this tool
instead of guessing the answer.

## Lesson 2: Tool Selection

`basic_agent.py` now gives the agent three tools:

```text
get_current_time
add_numbers
multiply_numbers
```

Run different prompts to see which tool the model chooses:

```bash
.\.venv\Scripts\python.exe basic_agent.py "What time is it now?"
.\.venv\Scripts\python.exe basic_agent.py "What is 25 plus 17?"
.\.venv\Scripts\python.exe basic_agent.py "What is 9 multiplied by 8?"
.\.venv\Scripts\python.exe basic_agent.py "What is 10 plus 5, then multiply the result by 3?"
```

With multiple tools, the model chooses based on the tool name, description, and
input schema. The agent runtime executes only the registered tools.

## Lesson 3: Short-Term Memory

`memory_agent.py` keeps the message history in a Python list during one terminal
session:

```python
messages.append({"role": "user", "content": user_message})
result = agent.invoke({"messages": messages})
messages = result["messages"]
```

Run it:

```bash
.\.venv\Scripts\python.exe memory_agent.py
```

Try a follow-up sequence:

```text
You: Add 10 and 5
Agent: 15

You: Multiply that by 3
Agent: 45
```

This is short-term memory. The state exists while the script is running, but it
is not saved after the program exits.

## Lesson 4: Streaming Agent Steps

`basic_agent.py` and `memory_agent.py` use `invoke()`, which waits for the final
result.

`streaming_agent.py` uses `stream()`, which lets you inspect the agent while it
is running:

```python
for update in agent.stream(
    {"messages": [{"role": "user", "content": user_message}]},
    stream_mode="updates",
):
    ...
```

Run it:

```bash
.\.venv\Scripts\python.exe streaming_agent.py "What is 10 plus 5, then multiply the result by 3?"
```

You should see updates from nodes such as:

```text
model
tools
model
```

This makes the agent loop visible: the model requests a tool, the agent runtime
executes it, and the model continues until it can produce a final answer.

## Lesson 5: Structured Tool Inputs

Tool function signatures become schemas the model uses for tool calls.

Example:

```python
@tool
def calculate_discount(price: float, discount_percent: float) -> str:
    """Calculate the final price after a percentage discount."""
```

From this, the model sees that the tool needs:

```text
price: float
discount_percent: float
```

Run:

```bash
.\.venv\Scripts\python.exe streaming_agent.py "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

In the stream output, look for a tool call like:

```text
calculate_discount({'price': 120, 'discount_percent': 25})
```

This shows the model converting natural language into structured tool
arguments.

## Lesson 6: Tool Error Handling

Tools should return model-readable errors when input is invalid.

`calculate_discount` validates:

```text
price >= 0
0 <= discount_percent <= 100
```

Run:

```bash
.\.venv\Scripts\python.exe streaming_agent.py "A jacket costs 120 dollars and has a 150 percent discount. What is the final price?"
```

The tool should return:

```text
Invalid input: discount_percent must be between 0 and 100.
```

That error becomes an observation in the agent loop. The model can then explain
the problem instead of the Python program crashing.

## Lesson 7: System Prompts

Tools define what the agent can do. The system prompt defines how the agent
should behave.

`prompted_agent.py` uses the same tools with two prompt modes:

```text
concise
tutor
```

Run the same user request with both modes:

```bash
.\.venv\Scripts\python.exe prompted_agent.py concise "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

```bash
.\.venv\Scripts\python.exe prompted_agent.py tutor "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

The tools and model are the same. The difference is the system prompt, which
changes response style and behavior.

## Lesson 8: Structured Outputs

Structured tool input controls what arguments the model sends to tools.
Structured model output controls what shape the final answer has.

`structured_output_agent.py` defines a Pydantic schema:

```python
class DiscountAnswer(BaseModel):
    original_price: float
    discount_percent: float
    savings: float
    final_price: float
    explanation: str
```

The agent is created with:

```python
response_format=ToolStrategy(DiscountAnswer)
```

Run:

```bash
.\.venv\Scripts\python.exe structured_output_agent.py "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

The result is available as:

```python
result["structured_response"]
```

This is useful when another part of your application needs reliable fields
instead of free-form text.

## Lesson 9: Rule-Based Routing

`routing_agent.py` chooses a route before running an agent:

```text
time
math
discount
general
```

Run a time request:

```bash
.\.venv\Scripts\python.exe routing_agent.py "What time is it now?"
```

Run a discount request:

```bash
.\.venv\Scripts\python.exe routing_agent.py "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

Run an ambiguous request:

```bash
.\.venv\Scripts\python.exe routing_agent.py "What time is it, and what is 120 with 25 percent off?"
```

The router refuses ambiguous multi-route input instead of guessing. This matters
because each route can use different tools, prompts, and response schemas.

## Lesson 10: LangGraph Router

`langgraph_router.py` rebuilds the same router as an explicit graph.

Graph shape:

```text
START
  -> router
      -> time_agent
      -> math_agent
      -> discount_agent
      -> general_agent
      -> clarification
  -> END
```

The graph has:

```text
State: user_message, model, route, answer
Nodes: router, route-specific agent nodes, clarification
Edges: START -> router, then conditional edges based on route
```

Run:

```bash
.\.venv\Scripts\python.exe langgraph_router.py "What time is it now?"
```

Run a discount request:

```bash
.\.venv\Scripts\python.exe langgraph_router.py "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
```

Run an ambiguous request:

```bash
.\.venv\Scripts\python.exe langgraph_router.py "What time is it, and what is 120 with 25 percent off?"
```

This shows the same routing idea as `routing_agent.py`, but represented as a
workflow graph with explicit state transitions.

## Lesson 11: LangGraph Streaming

`graph.invoke(...)` returns the final graph state.

`graph.stream(...)` shows the updates as each node finishes.

`langgraph_stream.py` runs the same graph with:

```python
for update in graph.stream(initial_state, stream_mode="updates"):
    print(update)
```

Run:

```bash
.\.venv\Scripts\python.exe langgraph_stream.py "What time is it now?"
```

You should see updates like:

```text
{'router': {'route': 'time'}}
{'time_agent': {'answer': '...'}}
```

This is useful for debugging graph workflows because you can see which node ran
and what part of the state it updated.

## Lesson 12: Checkpointed Agent Memory

`memory_agent.py` keeps memory manually with a Python list.

`checkpointed_agent_memory.py` uses LangGraph's `InMemorySaver` through
LangChain's `create_agent()`:

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    tools=TOOLS,
    checkpointer=InMemorySaver(),
)
```

Each call uses the same thread config:

```python
config = {"configurable": {"thread_id": "local-learning-thread"}}
```

Run:

```bash
.\.venv\Scripts\python.exe checkpointed_agent_memory.py
```

Try:

```text
You: My name is Subra
Agent: ...

You: What is my name?
Agent: ...
```

`InMemorySaver` remembers while the script is running. When the process exits,
the memory is gone. For durable local memory, use a persistent checkpointer such
as SQLite later.

## Lesson 13: Shared Checkpointer Across Agents

Memory belongs to the checkpointer and `thread_id`, not to one Python agent
object.

`shared_checkpointer_demo.py` creates two separate agents:

```python
checkpointer = InMemorySaver()

agent1 = create_agent(..., checkpointer=checkpointer)
agent2 = create_agent(..., checkpointer=checkpointer)

config = {"configurable": {"thread_id": "shared-thread-1"}}
```

Agent 1 receives:

```text
My name is Subra.
```

Agent 2 then receives:

```text
What is my name?
```

Run:

```bash
.\.venv\Scripts\python.exe shared_checkpointer_demo.py
```

If Agent 2 answers with the name, that proves the memory was loaded from the
shared checkpointer using the same `thread_id`.

## Lesson 14: Isolated Checkpointers

`thread_id` is only meaningful inside a particular checkpointer store.

`isolated_checkpointer_demo.py` creates two separate agents with the same
`thread_id`, but different `InMemorySaver` instances:

```python
agent1 = create_agent(..., checkpointer=InMemorySaver())
agent2 = create_agent(..., checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "ticket_1234"}}
```

Agent 1 receives ticket facts. Agent 2 asks about those facts.

Run:

```bash
.\.venv\Scripts\python.exe isolated_checkpointer_demo.py
```

Agent 2 should not know the answer because it uses a different checkpointer
store. The full memory key is:

```text
checkpointer storage + thread_id
```

## Lesson 15: Human-In-The-Loop Approval

Human-in-the-loop interrupts pause execution before sensitive tools run.

`human_approval_agent.py` defines a fake sensitive tool:

```python
@tool
def close_ticket(ticket_id: str, resolution: str) -> str:
    ...
```

The agent uses:

```python
HumanInTheLoopMiddleware(
    interrupt_on={
        "close_ticket": {"allowed_decisions": ["approve", "reject"]},
    }
)
```

It also uses `InMemorySaver` because interrupt/resume needs checkpointed state.

Run:

```bash
.\.venv\Scripts\python.exe human_approval_agent.py
```

The agent should request the `close_ticket` tool, pause for approval, and ask:

```text
Approve tool call? [approve/reject]:
```

If you enter `approve`, the tool executes and the agent resumes. If you enter
`reject`, the tool is not executed and the agent resumes with the rejection.

Resume uses:

```python
Command(resume={"decisions": [{"type": decision}]})
```

There are two layers here:

```text
Command(resume=...)       LangGraph's general resume envelope
"decisions"               required by HumanInTheLoopMiddleware
"approve" / "reject"      built-in HITL decision types
```

`resume` can carry different shapes for different interrupt patterns, but for
`HumanInTheLoopMiddleware`, the payload must use `decisions`.

Built-in decision types are:

```text
approve  run the pending tool call as-is
reject   do not run the tool; add rejection feedback
edit     modify tool args, then run
respond  skip the tool and use human response as tool result
```

This lesson allows only:

```python
{"allowed_decisions": ["approve", "reject"]}
```

This is different from chat memory: checkpointing is preserving an interrupted
workflow so it can continue after a human decision.

## Lesson 16: Manual LangGraph Interrupts

`human_approval_agent.py` uses `HumanInTheLoopMiddleware`, which is the practical
default for approving tool calls.

`langgraph_human_interrupt.py` shows the lower-level LangGraph pattern: a graph
node calls `interrupt()` directly.

```python
decision = interrupt(
    {
        "action": "close_ticket",
        "ticket_id": state["ticket_id"],
        "resolution": state["resolution"],
        "question": "Approve closing this ticket?",
    }
)
```

Resume uses:

```python
Command(resume={"approved": True})
```

Here, `{"approved": True}` is our custom payload. It is not the
`HumanInTheLoopMiddleware` `decisions` format.

Run:

```bash
.\.venv\Scripts\python.exe langgraph_human_interrupt.py
```

This example proves the lower-level rule:

```text
interrupt(payload) pauses the graph
Command(resume=value) resumes it
value becomes the return value of interrupt()
```

Use this pattern when approval is part of a custom workflow node, not just a
tool-call approval policy.

## Lesson 17: Tool Runtime Context

Some values should come from the application, not from the user message.

For example, in production the app often knows:

```text
ticket_id
user_id
user_role
```

`tool_runtime_context_agent.py` defines runtime context:

```python
@dataclass
class TicketContext:
    ticket_id: str
    user_id: str
    user_role: str
```

The tool only asks the model for the resolution:

```python
@tool
def close_current_ticket(
    resolution: str,
    runtime: ToolRuntime[TicketContext],
) -> str:
    ticket_id = runtime.context.ticket_id
```

The app passes context at invoke time:

```python
agent.invoke(
    {"messages": [{"role": "user", "content": user_message}]},
    context=TicketContext(
        ticket_id="ticket_1234",
        user_id="support_user_42",
        user_role="support_agent",
    ),
)
```

Run:

```bash
.\.venv\Scripts\python.exe tool_runtime_context_agent.py
```

The user can say:

```text
Close this ticket because the customer confirmed the password reset works.
```

The model supplies the `resolution`. The tool gets `ticket_id`, `user_id`, and
`user_role` from runtime context.

This avoids asking the model to infer stable business IDs from text.

## Lesson 18: Store vs State

Checkpoint state and store data solve different problems.

Checkpoint state is thread-level workflow memory:

```text
messages
route
pending approval
graph progress
```

It is selected by:

```text
checkpointer storage + thread_id
```

Store data is long-term application memory:

```text
user preferences
user profile
ticket facts
shared business records
```

It is selected by:

```text
store namespace + key
```

`store_vs_state_demo.py` uses a real agent, real tools, a real `InMemorySaver`,
and a real `InMemoryStore`.

The agent has two tools:

```python
save_user_preference
get_user_preference
```

The same agent is invoked with two different thread IDs:

```python
ticket_1234_config = {"configurable": {"thread_id": "ticket_1234"}}
ticket_5678_config = {"configurable": {"thread_id": "ticket_5678"}}
```

Both runs use the same runtime user context:

```python
context = SupportContext(user_id="support_user_42")
```

Inside the tool, store writes look like this:

```python
runtime.store.put(
    namespace,
    "ticket_summary_style",
    {"value": "concise"},
)
```

The arguments are:

```text
namespace  where this kind of data lives: ("support_user_42", "preferences")
key        the specific record name:      "ticket_summary_style"
value      the data being saved:          {"value": "concise"}
```

`ticket_1234` saves the preference. `ticket_5678` can read it because both
threads use the same store and the same user key. The model decides when to call
the save/read tools.

Then each thread asks for its previous question. The answers are different
because checkpoint state is still separate per `thread_id`.

Run:

```bash
.\.venv\Scripts\python.exe store_vs_state_demo.py
```

The practical rule:

```text
Use checkpoint state for one conversation or workflow.
Use store for durable facts that may be useful across conversations.
```

## Lesson 19: LangSmith Tracing

LangSmith is for observability.

It does not make the agent smarter and it does not replace memory, tools, or
LangGraph. It records what happened during a run:

```text
user input
model calls
tool calls
tool arguments
tool results
final output
latency
errors
```

Enable tracing in `.env`:

```bash
LANGSMITH_TRACING="true"
LANGSMITH_API_KEY="your_langsmith_api_key_here"
LANGSMITH_PROJECT="langchain-tutorials-local"
```

Run:

```bash
.\.venv\Scripts\python.exe langsmith_tracing_demo.py
```

The demo asks:

```text
What is 12 plus 8, then multiply the result by 3?
```

The agent has math tools, so in LangSmith you should look for this shape:

```text
model -> tool call add_numbers -> tool call multiply_numbers -> model
```

The script also passes trace metadata:

```python
config={
    "run_name": "langsmith_tracing_demo",
    "tags": ["tutorial", "langsmith", "tool-calling"],
    "metadata": {
        "lesson": "store_after_langgraph",
        "demo": "langsmith_tracing",
    },
}
```

That metadata helps you search and filter runs later.

## Lesson 20: Deep Agents

Deep Agents are still agents, but with a richer harness for longer tasks.

The core loop is familiar:

```text
user -> model -> tools -> model -> final answer
```

Deep Agents add built-in structure around that loop:

```text
planning
filesystem working notes
subagents
longer task management
LangGraph runtime features
```

`deep_agent_demo.py` compares both APIs on the same task:

```python
create_agent
create_deep_agent
```

Both receive the same business tool:

```python
calculate_discount
```

The regular agent only has the tool you explicitly pass:

```text
calculate_discount
```

The deep agent has the same business tool plus the Deep Agents harness:

```python
planning-oriented behavior
agent filesystem tools
longer task management
```

Deep Agents expose filesystem tools through their backend. In this first demo,
the default backend is ephemeral state. That means the agent can use files as
working notes during the run, but it is not writing files into this project
folder.

The task intentionally asks both agents to:

```text
analyze a support refund case
make a short plan
calculate a refund baseline with calculate_discount
save working notes in a filesystem
give a final recommendation
```

The regular agent should only be able to calculate and answer. The deep agent
should be able to use its working filesystem as part of the task.

Install the new dependency:

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run:

```bash
.\.venv\Scripts\python.exe deep_agent_demo.py
```

The script prints tool activity for each run. For the regular agent, expect
business tool calls such as `calculate_discount`. For the deep agent, look for
additional filesystem-related tool calls in addition to the business tool.

The important distinction:

```text
create_agent       good for direct tool-calling agents
create_deep_agent  better harness for longer, multi-step work
```

## Lesson 21: Deep Agents Skills

A tool is executable code. A skill is reusable task knowledge.

In this lesson:

```text
calculate_discount        tool
refund-investigation      skill
```

The skill lives here:

```text
skills/refund-investigation/SKILL.md
```

The file has two parts:

```text
frontmatter     name + description
body            workflow instructions and output format
```

Deep Agents use progressive disclosure for skills:

```text
startup        agent sees skill metadata
when relevant  agent loads the full SKILL.md content
```

Because this demo uses the default Deep Agents state backend, the script seeds
the skill into the agent's virtual filesystem:

```python
{
    "/skills/refund-investigation/SKILL.md": create_file_data(skill_content)
}
```

Then the agent is created with:

```python
agent = create_deep_agent(
    model=model,
    tools=[calculate_discount],
    skills=["/skills/"],
    checkpointer=InMemorySaver(),
)
```

Run:

```bash
.\.venv\Scripts\python.exe deep_agent_skills_demo.py
```

What to inspect:

```text
The skill tells the agent how to investigate a refund case.
The tool performs the actual discount calculation.
```

The clean mental model:

```text
tool   = action
skill  = playbook
```

## Lesson 22: Hosting An Agent As A Service

Local scripts are good for learning, but production users usually call an agent
through an API.

The hosting shape is:

```text
frontend/backend app
  -> deployed agent API
      -> LangGraph runtime
          -> LangChain agent/tools/model calls
```

LangSmith Deployment can host LangGraph-compatible agents. The deployment needs:

```text
agent graph object
dependencies
environment variables
langgraph.json
```

This repo now has a minimal hosted agent:

```text
hosted_support_agent.py
```

It exports:

```python
agent = create_agent(...)
```

The deployment config is:

```text
langgraph.json
```

Important part:

```json
{
  "graphs": {
    "support_agent": "./hosted_support_agent.py:agent"
  }
}
```

That means:

```text
support_agent                  public graph/assistant name
./hosted_support_agent.py       Python module to import
agent                           variable exported from that module
```

For local deployment-style testing, install the LangGraph CLI:

```bash
.\.venv\Scripts\python.exe -m pip install "langgraph-cli[inmem]"
```

Then run:

```bash
.\.venv\Scripts\langgraph.exe dev
```

That starts a local LangGraph API server, usually on:

```text
http://127.0.0.1:2024
```

In managed hosting, LangSmith Deployment runs the same graph behind an API URL.
Clients can call the graph by using the graph ID:

```text
support_agent
```

The important shift:

```text
script        you run Python directly
service       a server imports your graph and exposes it over HTTP
deployment    LangSmith manages that server, state, runs, and scaling
```

## Lesson 23: RAG / Retrieval

RAG means retrieval-augmented generation.

The agent does not answer only from model memory. It first retrieves relevant
external context, then uses that context to answer.

The shape is:

```text
user question
  -> retrieve relevant documents
  -> pass retrieved text to model
  -> model answers using that text
```

`support_policies.py` contains a tiny local policy knowledge base.

`rag_agent.py` gives the agent two tools:

```text
search_support_policies
calculate_discount
```

The retrieval tool is:

```python
@tool
def search_support_policies(query: str) -> str:
    ...
```

For this first RAG demo, retrieval is keyword-based instead of vector-based.
That keeps the mechanics visible:

```text
query terms -> matching policy documents -> retrieved context
```

Run:

```bash
.\.venv\Scripts\python.exe rag_agent.py
```

Expected flow:

```text
model calls search_support_policies
model calls calculate_discount
model answers using retrieved policy ids and calculated refund baseline
```

The important distinction:

```text
Tool calling lets the model take actions.
Retrieval gives the model relevant knowledge it did not already have in context.
```

In production, retrieval usually uses:

```text
document loaders
chunking
embeddings
vector database
metadata filters
reranking
citations
```

But the core idea is the same as this demo:

```text
find relevant context before answering
```

## Lesson 24: RAG With pgvector

The keyword RAG demo is useful for learning the retrieval loop. Real systems
often use embeddings and vector search.

This lesson uses:

```text
Postgres
pgvector extension
Google embedding model
SQL similarity search
```

Start a local pgvector database:

```bash
docker compose -f docker-compose.pgvector.yml up -d
```

Install the Python dependency:

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Confirm `.env` has:

```bash
PGVECTOR_DATABASE_URL="postgresql://postgres:postgres@localhost:5433/langchain_tutorials"
```

Index the policy documents:

```bash
.\.venv\Scripts\python.exe pgvector_rag_agent.py --index
```

Then query through the agent:

```bash
.\.venv\Scripts\python.exe pgvector_rag_agent.py
```

What the script does during indexing:

```text
1. CREATE EXTENSION IF NOT EXISTS vector
2. CREATE TABLE support_policy_embeddings (... embedding vector(768))
3. embed each policy document
4. INSERT id, title, content, embedding
5. create an HNSW vector index
```

What the retrieval tool does:

```sql
SELECT id, title, content, embedding <=> query_embedding AS cosine_distance
FROM support_policy_embeddings
ORDER BY embedding <=> query_embedding
LIMIT 3
```

The important production idea:

```text
documents are stored in normal database rows
embeddings are stored beside them in a vector column
retrieval is nearest-neighbor search over vectors
the model receives the retrieved text, not the whole database
```

## Lesson 25: Testing And Evals

For agents, normal unit tests are not enough, but they are still necessary.

Start by testing deterministic pieces:

```text
tools
retrievers
routers
schemas
validation logic
```

Then evaluate model behavior separately.

`eval_tools_and_retrieval.py` runs local evals without calling the model.

It checks:

```text
search_support_policies returns expected policy ids
calculate_discount returns expected results/errors
```

Run:

```bash
.\.venv\Scripts\python.exe eval_tools_and_retrieval.py
```

The eval cases look like:

```python
{
    "query": "customer refund after damaged replacement",
    "expected_policy_id": "refund-damaged-replacement",
}
```

This is an eval because it checks behavior against an expected outcome, not just
whether the code runs.

The testing ladder:

```text
unit tests          deterministic functions
retrieval evals     did we retrieve the right documents?
agent evals         did the final answer satisfy the task?
regression evals    did a change break previous behavior?
production evals    are real traces performing well?
```

For production agents, eval datasets usually include:

```text
input question
expected tool usage
expected retrieved docs
expected final facts
rubric for answer quality
```

LangSmith can help run and track those evals, but the core idea is visible in
this local script: define examples, run the system, compare results.

## Lesson 26: Production Wrap-Up And Hosting

Production is not just "the model works locally."

A production agent needs:

```text
deployment endpoint
authentication
environment variables and secrets
persistent checkpointer
persistent store
tool safety controls
human approval for sensitive actions
tracing and monitoring
evals before release
cost and rate limits
fallback/error handling
```

### Hosting Shape

Locally, we usually run:

```bash
.\.venv\Scripts\python.exe basic_agent.py
```

In production, another application calls an API:

```text
frontend/backend
  -> hosted agent endpoint
      -> LangGraph runtime
          -> agent
              -> model/tools/checkpointer/store
```

This repo has a minimal hosted agent:

```text
hosted_support_agent.py
```

It exports:

```python
agent = create_agent(...)
```

`langgraph.json` tells the LangGraph server how to load it:

```json
{
  "graphs": {
    "support_agent": "./hosted_support_agent.py:agent"
  }
}
```

Meaning:

```text
support_agent                 API-facing assistant/graph id
./hosted_support_agent.py      Python file
agent                          exported graph object
```

### Local Endpoint Demo

Install the local server CLI:

```bash
.\.venv\Scripts\python.exe -m pip install "langgraph-cli[inmem]"
```

Start the local LangGraph API server:

```bash
.\.venv\Scripts\langgraph.exe dev
```

Keep that terminal running. In a second terminal, call the hosted agent:

```bash
.\.venv\Scripts\python.exe hosted_agent_client.py
```

The client does this:

```text
1. connects to http://127.0.0.1:2024
2. creates a thread
3. calls assistant id support_agent
4. waits for the final output
```

The important client call is:

```python
result = client.runs.wait(
    thread_id,
    "support_agent",
    input={"messages": [{"role": "user", "content": user_message}]},
)
```

That is the service version of:

```python
agent.invoke(...)
```

### Managed Hosting

For managed deployment, LangSmith Deployment can run the same graph from your
repository. The hosted service gives you:

```text
API URL
thread management
run management
streaming
persistence
observability
deployment management
```

The mental shift:

```text
local script     direct Python process
local server     local HTTP API around the graph
managed hosting  cloud HTTP API around the graph
```

## Lesson 27: Multi-Agent LangGraph

Multi-agent systems let you split work across specialist agents.

`langgraph_multiagent.py` uses this shape:

```text
START
  -> policy_agent
  -> refund_math_agent
  -> coordinator_agent
  -> END
```

Each specialist is a normal LangChain agent:

```text
policy_agent       has search_support_policies
refund_math_agent  has calculate_discount
coordinator_agent  has no tools; it synthesizes the final answer
```

LangGraph is the supervisor here. It decides the workflow:

```text
first retrieve policy
then calculate refund math
then synthesize final recommendation
```

Run:

```bash
.\.venv\Scripts\python.exe langgraph_multiagent.py
```

The graph state is:

```python
class MultiAgentState(TypedDict):
    user_message: str
    policy_findings: str
    refund_math: str
    final_answer: str
```

Each node returns a partial state update:

```text
policy_agent node       -> {"policy_findings": "..."}
refund_math_agent node  -> {"refund_math": "..."}
coordinator node        -> {"final_answer": "..."}
```

This is the controlled production-style pattern:

```text
You define the available agents.
You define the graph edges.
Each specialist handles one responsibility.
The coordinator combines the outputs.
```

This is different from higher-autonomy Deep Agents subagents, where the main
agent can decide when to delegate inside the configured harness.
