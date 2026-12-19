from uuid import uuid4

from psycopg.types.json import Jsonb

from backend.app.core.database import get_connection


# --------------------------------------------------
# Initialize database schema
# --------------------------------------------------

def initialize_schema():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id UUID PRIMARY KEY,
                document_id TEXT NOT NULL UNIQUE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                message_id BIGINT GENERATED ALWAYS AS IDENTITY
                    PRIMARY KEY,

                conversation_id UUID NOT NULL,

                role TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant')),

                content TEXT NOT NULL,

                sources JSONB NOT NULL DEFAULT '[]'::jsonb,

                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE
            );
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, message_id);
        """)


# --------------------------------------------------
# Save a conversation turn
# --------------------------------------------------

def save_turn(
    document_id: str,
    query: str,
    answer: str,
    sources: list[dict],
) -> str:

    with get_connection() as connection:

        conversation = connection.execute(
            """
            INSERT INTO conversations (
                conversation_id,
                document_id
            )
            VALUES (%s, %s)

            ON CONFLICT (document_id)
            DO UPDATE SET updated_at = NOW()

            RETURNING conversation_id
            """,
            (
                uuid4(),
                document_id,
            ),
        ).fetchone()

        conversation_id = conversation[
            "conversation_id"
        ]

        with connection.cursor() as cursor:

            cursor.executemany(
                """
                INSERT INTO messages (
                    conversation_id,
                    role,
                    content,
                    sources
                )
                VALUES (%s, %s, %s, %s)
                """,
                [
                    (
                        conversation_id,
                        "user",
                        query,
                        Jsonb([]),
                    ),
                    (
                        conversation_id,
                        "assistant",
                        answer,
                        Jsonb(sources),
                    ),
                ],
            )

    return str(conversation_id)


# --------------------------------------------------
# Load conversation history
# --------------------------------------------------

def load_history(
    document_id: str,
) -> list[dict]:

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                messages.role,
                messages.content,
                messages.sources,
                messages.created_at

            FROM messages

            JOIN conversations
                ON messages.conversation_id =
                   conversations.conversation_id

            WHERE conversations.document_id = %s

            ORDER BY messages.message_id ASC
            """,
            (document_id,),
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": row["sources"],
            "created_at": row["created_at"].isoformat(),
        }
        for row in rows
    ]


# --------------------------------------------------
# Clear conversation history
# --------------------------------------------------

def clear_history(
    document_id: str,
) -> bool:

    with get_connection() as connection:

        cursor = connection.execute(
            """
            DELETE FROM conversations
            WHERE document_id = %s
            """,
            (document_id,),
        )

        deleted = cursor.rowcount > 0

    return deleted