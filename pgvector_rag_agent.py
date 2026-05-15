import os
import sys
from typing import Iterable

import psycopg
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_tools import calculate_discount
from support_policies import POLICY_DOCUMENTS


DEFAULT_DATABASE_URL = (
    "postgresql://postgres:postgres@localhost:5433/langchain_tutorials"
)
EMBEDDING_MODEL = os.environ.get("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBEDDING_DIMENSIONS = 768
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "120"))


def vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


def get_database_url() -> str:
    return os.environ.get("PGVECTOR_DATABASE_URL", DEFAULT_DATABASE_URL)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def setup_database(connection: psycopg.Connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS support_policy_embeddings (
                id text PRIMARY KEY,
                policy_id text NOT NULL,
                chunk_index integer NOT NULL,
                title text NOT NULL,
                content text NOT NULL,
                embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL
            )
            """
        )
        cursor.execute(
            """
            ALTER TABLE support_policy_embeddings
            ADD COLUMN IF NOT EXISTS policy_id text
            """
        )
        cursor.execute(
            """
            ALTER TABLE support_policy_embeddings
            ADD COLUMN IF NOT EXISTS chunk_index integer
            """
        )
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS support_policy_embeddings_embedding_idx
            ON support_policy_embeddings
            USING hnsw (embedding vector_cosine_ops)
            """
        )
    connection.commit()


def index_documents() -> None:
    embeddings = get_embeddings()
    text_splitter = get_text_splitter()
    database_url = get_database_url()

    with psycopg.connect(database_url) as connection:
        setup_database(connection)

        with connection.cursor() as cursor:
            cursor.execute("TRUNCATE TABLE support_policy_embeddings")

        indexed_chunks = 0
        for document in POLICY_DOCUMENTS:
            chunks = text_splitter.split_text(document["content"])

            for chunk_index, chunk in enumerate(chunks):
                text_to_embed = f"{document['title']}\n{chunk}"
                embedding = embeddings.embed_query(text_to_embed)
                chunk_id = f"{document['id']}#chunk-{chunk_index}"

                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO support_policy_embeddings
                            (id, policy_id, chunk_index, title, content, embedding)
                        VALUES
                            (%s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                            policy_id = EXCLUDED.policy_id,
                            chunk_index = EXCLUDED.chunk_index,
                            title = EXCLUDED.title,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            chunk_id,
                            document["id"],
                            chunk_index,
                            document["title"],
                            chunk,
                            vector_literal(embedding),
                        ),
                    )
                indexed_chunks += 1

        connection.commit()

    print(
        f"Indexed {indexed_chunks} chunks from "
        f"{len(POLICY_DOCUMENTS)} policy documents into pgvector."
    )


@tool
def search_support_policies_pgvector(query: str) -> str:
    """Search support policies with pgvector semantic similarity."""
    embeddings = get_embeddings()
    query_embedding = embeddings.embed_query(query)

    with psycopg.connect(get_database_url()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    id,
                    policy_id,
                    chunk_index,
                    title,
                    content,
                    embedding <=> %s::vector AS cosine_distance
                FROM support_policy_embeddings
                ORDER BY embedding <=> %s::vector
                LIMIT 3
                """,
                (
                    vector_literal(query_embedding),
                    vector_literal(query_embedding),
                ),
            )
            rows = cursor.fetchall()

    if not rows:
        return "No support policy documents found. Run: python pgvector_rag_agent.py --index"

    results = []
    for chunk_id, policy_id, chunk_index, title, content, cosine_distance in rows:
        results.append(
            f"[{policy_id} chunk {chunk_index}] {title}\n"
            f"Chunk id: {chunk_id}\n"
            f"Cosine distance: {cosine_distance:.4f}\n"
            f"{content}"
        )

    return "\n\n".join(results)


def run_agent(user_message: str) -> None:
    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    agent = create_agent(
        model=model,
        tools=[search_support_policies_pgvector, calculate_discount],
        system_prompt=(
            "You are a support policy assistant. First retrieve relevant policy "
            "documents with search_support_policies_pgvector. Use calculate_discount "
            "when a discounted refund baseline is needed. Base the final answer "
            "on retrieved policy text and tool results. Mention policy ids."
        ),
    )

    print(f"Model: {model}")
    print(f"Database: {get_database_url()}")
    print(f"User: {user_message}")
    print()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config={
            "run_name": "pgvector_rag_agent_demo",
            "tags": ["tutorial", "rag", "pgvector"],
        },
    )

    for message in result["messages"]:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            print(f"Model requested tools: {[tool_call['name'] for tool_call in tool_calls]}")

        if getattr(message, "type", None) == "tool":
            print(f"\nTool result from {message.name}:")
            print(message.content)

    print("\nAgent output:")
    print(result["messages"][-1].content)


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    if len(sys.argv) > 1 and sys.argv[1] == "--index":
        index_documents()
        return

    user_message = (
        " ".join(sys.argv[1:])
        or (
            "A customer bought a monitor for $320 with a 15 percent discount. "
            "The replacement arrived damaged. What refund should support "
            "recommend according to policy?"
        )
    )
    run_agent(user_message)


if __name__ == "__main__":
    main()
