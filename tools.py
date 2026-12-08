import json
import os
import hashlib
import re
import time
import mysql.connector
from mysql.connector import IntegrityError
from collections import Counter
from datetime import datetime
from pathlib import Path
import secrets
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool


load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
DB_RETRIES = max(1, int(os.getenv("HELPDESK_DB_RETRIES", "3")))

CATEGORIES = ["IT", "HR", "Payroll", "Security", "General"]
PRIORITIES = ["low", "medium", "high", "critical"]
STATUSES = ["open", "in_progress", "resolved", "closed"]
SENTIMENTS = ["positive", "neutral", "negative", "frustrated"]
AGENT_TYPES = ["IT", "HR", "Security", "Finance", "General"]
PASSWORD_HASH_ITERATIONS = 240_000
KNOWLEDGE_SEARCH_STOP_WORDS = {
    "and",
    "are",
    "ask",
    "basic",
    "cannot",
    "check",
    "collect",
    "critical",
    "employee",
    "error",
    "errors",
    "escalation",
    "general",
    "high",
    "identity",
    "issue",
    "medium",
    "not",
    "process",
    "support",
    "the",
    "try",
    "user",
    "verify",
    "working",
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MySQLConnection:
    """Small compatibility layer for the existing qmark-based query helpers."""

    def __init__(self, raw):
        self.raw = raw

    @staticmethod
    def _sql(query: str) -> str:
        return query.replace("?", "%s").replace(" COLLATE NOCASE", "")

    def cursor(self):
        return MySQLCursor(self.raw.cursor(dictionary=True))

    def execute(self, query, params=()):
        cursor = self.cursor()
        cursor.execute(self._sql(query), params)
        return cursor

    def commit(self):
        self.raw.commit()

    def close(self):
        self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type:
                self.raw.rollback()
            else:
                self.raw.commit()
        finally:
            self.close()


class MySQLCursor:
    def __init__(self, cursor):
        self.raw = cursor

    def execute(self, query, params=()):
        return self.raw.execute(MySQLConnection._sql(query), params)

    def fetchone(self):
        return self.raw.fetchone()

    def fetchall(self):
        return self.raw.fetchall()

    @property
    def lastrowid(self):
        return self.raw.lastrowid


def connect() -> MySQLConnection:
    config = {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "helpdesk"),
        "connection_timeout": int(os.getenv("MYSQL_CONNECT_TIMEOUT", "5")),
        "autocommit": False,
    }
    last_error = None
    for attempt in range(DB_RETRIES):
        try:
            return MySQLConnection(mysql.connector.connect(**config))
        except mysql.connector.Error as exc:
            last_error = exc
            if attempt + 1 < DB_RETRIES:
                time.sleep(min(0.25 * (2 ** attempt), 2))
    raise RuntimeError(
        "Could not connect to MySQL. Check MYSQL_HOST, MYSQL_PORT, MYSQL_USER, "
        "MYSQL_PASSWORD, MYSQL_DATABASE and ensure the database exists."
    ) from last_error


def row_to_dict(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None

    data = dict(row)
    if "tags_json" in data:
        try:
            data["tags"] = json.loads(data.pop("tags_json") or "[]")
        except json.JSONDecodeError:
            data["tags"] = []
    return data


def normalize_username(username: str) -> str:
    return username.strip()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PASSWORD_HASH_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash:
        return False

    try:
        algorithm, iterations, salt, expected_digest = stored_hash.split("$", 3)
    except ValueError:
        return False

    if algorithm != "pbkdf2_sha256":
        return False

    try:
        iteration_count = int(iterations)
    except ValueError:
        return False

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iteration_count,
    ).hex()
    return secrets.compare_digest(digest, expected_digest)


def ensure_column(
    cursor,
    table_name: str,
    column_name: str,
    column_definition: str,
) -> None:
    cursor.execute(
        "SELECT COLUMN_NAME AS name FROM information_schema.columns "
        "WHERE table_schema = DATABASE() AND table_name = %s",
        (table_name,),
    )
    existing_columns = {row["name"] for row in cursor.fetchall()}
    if column_name not in existing_columns:
        mysql_definition = {"INTEGER": "INT NULL"}.get(column_definition, column_definition)
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {mysql_definition}")


def init_database() -> None:
    with connect() as connection:
        cursor = connection.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INT PRIMARY KEY AUTO_INCREMENT,
                username VARCHAR(191) NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                display_name VARCHAR(255),
                role VARCHAR(32) NOT NULL DEFAULT 'agent',
                created_at VARCHAR(32) NOT NULL,
                updated_at VARCHAR(32) NOT NULL,
                last_login_at VARCHAR(32),
                UNIQUE KEY idx_users_username_unique (username)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INT PRIMARY KEY AUTO_INCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                category VARCHAR(64) NOT NULL DEFAULT 'IT',
                priority VARCHAR(32) NOT NULL DEFAULT 'medium',
                status VARCHAR(32) NOT NULL DEFAULT 'open',
                sentiment VARCHAR(32) NOT NULL DEFAULT 'neutral',
                employee_id VARCHAR(191), employee_name VARCHAR(255),
                created_by_user_id INT, conversation_id INT,
                ai_confidence FLOAT, resolved_at VARCHAR(32),
                created_at VARCHAR(32) NOT NULL, updated_at VARCHAR(32) NOT NULL,
                INDEX idx_tickets_owner (created_by_user_id),
                INDEX idx_tickets_status (status)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_documents (
                id INT PRIMARY KEY AUTO_INCREMENT,
                title VARCHAR(255) NOT NULL, content TEXT NOT NULL,
                category VARCHAR(64) NOT NULL DEFAULT 'IT', tags_json TEXT NOT NULL,
                created_at VARCHAR(32) NOT NULL, updated_at VARCHAR(32) NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INT PRIMARY KEY AUTO_INCREMENT,
                title VARCHAR(255) NOT NULL, agent_type VARCHAR(64) NOT NULL DEFAULT 'IT',
                user_id INT, created_at VARCHAR(32) NOT NULL,
                INDEX idx_conversations_user (user_id)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INT PRIMARY KEY AUTO_INCREMENT,
                conversation_id INT NOT NULL, role VARCHAR(32) NOT NULL,
                content TEXT NOT NULL, created_at VARCHAR(32) NOT NULL,
                INDEX idx_messages_conversation (conversation_id)
            )
            """
        )

        ensure_column(cursor, "tickets", "created_by_user_id", "INTEGER")
        ensure_column(cursor, "conversations", "user_id", "INTEGER")

        connection.commit()


def create_user(
    username: str,
    password: str,
    display_name: str | None = None,
    role: str = "agent",
) -> dict[str, Any]:
    username = normalize_username(username)
    display_name = (display_name or username).strip() or username
    role = role if role in {"admin", "agent"} else "agent"

    if len(username) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    timestamp = now_iso()

    with connect() as connection:
        cursor = connection.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO users (
                    username, password_hash, display_name, role,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    username,
                    hash_password(password),
                    display_name,
                    role,
                    timestamp,
                    timestamp,
                ),
            )
        except IntegrityError as exc:
            raise ValueError("That username is already registered.") from exc

        connection.commit()
        cursor.execute("SELECT * FROM users WHERE id = ?", (cursor.lastrowid,))
        return row_to_dict(cursor.fetchone()) or {}


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    username = normalize_username(username)
    if not username or not password:
        return None

    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        )
        user = row_to_dict(cursor.fetchone())
        if not user or not verify_password(password, user.get("password_hash")):
            return None

        cursor.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?",
            (now_iso(), user["id"]),
        )
        connection.commit()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user["id"],))
        return row_to_dict(cursor.fetchone())


def seed_default_user() -> None:
    username = normalize_username(os.getenv("HELPDESK_LOGIN_USERNAME", "admin"))
    password = os.getenv("HELPDESK_LOGIN_PASSWORD", "admin123")
    if not username or not password:
        return

    default_user_id: int | None = None

    with connect() as connection:
        existing = connection.execute(
            "SELECT id FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
        if existing:
            default_user_id = int(existing["id"])

    if default_user_id is None:
        user = create_user(username=username, password=password, display_name="Admin", role="admin")
        default_user_id = int(user["id"])

    with connect() as connection:
        connection.execute(
            "UPDATE tickets SET created_by_user_id = ? WHERE created_by_user_id IS NULL",
            (default_user_id,),
        )
        connection.execute(
            "UPDATE conversations SET user_id = ? WHERE user_id IS NULL",
            (default_user_id,),
        )
        connection.commit()


def seed_knowledge_base() -> None:
    samples = [
        {
            "title": "VPN connection checklist",
            "category": "IT",
            "tags": ["vpn", "network", "remote"],
            "content": (
                "Confirm internet access, restart the VPN client, verify MFA, "
                "check whether the employee is using the latest VPN profile, "
                "then ask for the error code before escalating."
            ),
        },
        {
            "title": "Password reset process",
            "category": "IT",
            "tags": ["password", "account", "login"],
            "content": (
                "Verify the employee identity, confirm the username, send the "
                "approved reset link, and ask the employee to update recovery "
                "methods after login."
            ),
        },
        {
            "title": "Phishing report procedure",
            "category": "Security",
            "tags": ["phishing", "security", "email"],
            "content": (
                "Ask the employee not to click links, forward the email headers "
                "to security, isolate the device if attachments were opened, "
                "and create a high priority security ticket."
            ),
        },
        {
            "title": "Leave balance and approval",
            "category": "HR",
            "tags": ["leave", "hr", "policy"],
            "content": (
                "Employees can check balances in the HR portal. Approval depends "
                "on manager confirmation and policy rules for the leave type."
            ),
        },
        {
            "title": "Payroll discrepancy triage",
            "category": "Payroll",
            "tags": ["payroll", "salary", "finance"],
            "content": (
                "Verify employee identity, collect pay period details, compare "
                "expected and received amounts, and route sensitive cases to "
                "Finance or Payroll."
            ),
        },
    ]

    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT COUNT(*) AS count FROM kb_documents")
        if cursor.fetchone()["count"] > 0:
            return

        for sample in samples:
            create_kb_document(
                title=sample["title"],
                content=sample["content"],
                category=sample["category"],
                tags=sample["tags"],
                connection=connection,
            )

        connection.commit()


def ensure_ready() -> None:
    init_database()
    seed_default_user()
    seed_knowledge_base()


def create_conversation(
    title: str,
    agent_type: str = "IT",
    user_id: int | None = None,
) -> dict[str, Any]:
    agent_type = agent_type if agent_type in AGENT_TYPES else "General"
    created_at = now_iso()

    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO conversations (title, agent_type, user_id, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (title, agent_type, user_id, created_at),
        )
        connection.commit()
        cursor.execute("SELECT * FROM conversations WHERE id = ?", (cursor.lastrowid,))
        return row_to_dict(cursor.fetchone()) or {}


def get_messages(conversation_id: int, limit: int | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC"
    params: list[Any] = [conversation_id]

    if limit:
        query = (
            "SELECT * FROM ("
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?"
            ") AS recent_messages ORDER BY id ASC"
        )
        params.append(limit)

    with connect() as connection:
        rows = connection.execute(query, params).fetchall()
        return [row_to_dict(row) or {} for row in rows]


def save_message(conversation_id: int, role: str, content: str) -> dict[str, Any]:
    created_at = now_iso()
    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, role, content, created_at),
        )
        connection.commit()
        cursor.execute("SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,))
        return row_to_dict(cursor.fetchone()) or {}


def create_ticket(
    title: str,
    description: str,
    category: str = "General",
    priority: str = "medium",
    status: str = "open",
    sentiment: str = "neutral",
    employee_id: str | None = None,
    employee_name: str | None = None,
    created_by_user_id: int | None = None,
    conversation_id: int | None = None,
    ai_confidence: float | None = None,
) -> dict[str, Any]:
    category = category if category in CATEGORIES else "General"
    priority = priority if priority in PRIORITIES else "medium"
    status = status if status in STATUSES else "open"
    sentiment = sentiment if sentiment in SENTIMENTS else "neutral"
    created_at = now_iso()

    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO tickets (
                title, description, category, priority, status, sentiment,
                employee_id, employee_name, created_by_user_id, conversation_id, ai_confidence,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                description,
                category,
                priority,
                status,
                sentiment,
                employee_id,
                employee_name,
                created_by_user_id,
                conversation_id,
                ai_confidence,
                created_at,
                created_at,
            ),
        )
        connection.commit()
        cursor.execute("SELECT * FROM tickets WHERE id = ?", (cursor.lastrowid,))
        return row_to_dict(cursor.fetchone()) or {}


def list_tickets(
    status: str | None = None,
    priority: str | None = None,
    category: str | None = None,
    search: str | None = None,
    user_id: int | None = None,
    include_all: bool = False,
) -> list[dict[str, Any]]:
    clauses = []
    params: list[Any] = []

    if status and status != "all":
        clauses.append("tickets.status = ?")
        params.append(status)
    if priority and priority != "all":
        clauses.append("tickets.priority = ?")
        params.append(priority)
    if category and category != "all":
        clauses.append("tickets.category = ?")
        params.append(category)
    if search:
        clauses.append(
            "("
            "tickets.title LIKE ? OR tickets.description LIKE ? OR "
            "tickets.employee_name LIKE ? OR users.username LIKE ? OR "
            "users.display_name LIKE ?"
            ")"
        )
        term = f"%{search}%"
        params.extend([term, term, term, term, term])

    if not include_all:
        if user_id is None:
            clauses.append("1 = 0")
        else:
            clauses.append("tickets.created_by_user_id = ?")
            params.append(user_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        "SELECT tickets.*, users.username AS owner_username, "
        "users.display_name AS owner_display_name "
        "FROM tickets "
        "LEFT JOIN users ON users.id = tickets.created_by_user_id "
        f"{where_sql} "
        "ORDER BY tickets.id DESC"
    )

    with connect() as connection:
        rows = connection.execute(query, params).fetchall()
        return [row_to_dict(row) or {} for row in rows]


def get_ticket(
    ticket_id: int,
    user_id: int | None = None,
    include_all: bool = False,
) -> dict[str, Any] | None:
    clauses = ["tickets.id = ?"]
    params: list[Any] = [ticket_id]
    if not include_all:
        if user_id is None:
            clauses.append("1 = 0")
        else:
            clauses.append("tickets.created_by_user_id = ?")
            params.append(user_id)

    where_sql = " AND ".join(clauses)
    with connect() as connection:
        row = connection.execute(
            "SELECT tickets.*, users.username AS owner_username, "
            "users.display_name AS owner_display_name "
            "FROM tickets "
            "LEFT JOIN users ON users.id = tickets.created_by_user_id "
            f"WHERE {where_sql}",
            params,
        ).fetchone()
        return row_to_dict(row)


def update_ticket_status(
    ticket_id: int,
    status: str,
    user_id: int | None = None,
    include_all: bool = False,
) -> dict[str, Any] | None:
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")

    resolved_at = now_iso() if status in {"resolved", "closed"} else None
    updated_at = now_iso()
    clauses = ["id = ?"]
    params: list[Any] = [ticket_id]
    if not include_all:
        if user_id is None:
            clauses.append("1 = 0")
        else:
            clauses.append("created_by_user_id = ?")
            params.append(user_id)

    with connect() as connection:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE tickets
            SET status = ?, resolved_at = ?, updated_at = ?
            WHERE {' AND '.join(clauses)}
            """,
            [status, resolved_at, updated_at, *params],
        )
        connection.commit()
        return get_ticket(ticket_id, user_id=user_id, include_all=include_all)


def create_kb_document(
    title: str,
    content: str,
    category: str = "IT",
    tags: list[str] | None = None,
    connection: MySQLConnection | None = None,
) -> dict[str, Any]:
    category = category if category in CATEGORIES else "General"
    tags = tags or []
    timestamp = now_iso()

    owns_connection = connection is None
    connection = connection or connect()
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO kb_documents (title, content, category, tags_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (title, content, category, json.dumps(tags), timestamp, timestamp),
    )

    if owns_connection:
        connection.commit()

    cursor.execute("SELECT * FROM kb_documents WHERE id = ?", (cursor.lastrowid,))
    document = row_to_dict(cursor.fetchone()) or {}

    if owns_connection:
        connection.close()

    return document


def list_kb_documents() -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute("SELECT * FROM kb_documents ORDER BY id DESC").fetchall()
        return [row_to_dict(row) or {} for row in rows]


def search_helpdesk_knowledge(query: str, limit: int = 5) -> list[dict[str, Any]]:
    from rag.retriever import search_rag_documents

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for document in search_rag_documents(query, top_k=limit):
        metadata = document.get("metadata") or {}
        result = {
            "id": metadata.get("article_id"),
            "title": document.get("title", "Knowledge document"),
            "content": document.get("content", ""),
            "category": document.get("category", "General"),
            "tags": document.get("tags", []),
            "source": document.get("source", "Helpdesk documentation"),
            "source_type": "document",
            "score": document.get("score", 0.0),
            "retrieval_method": document.get("retrieval_method", "keyword"),
            "metadata": metadata,
        }
        identity = (
            str(result["title"]).strip().lower(),
            " ".join(str(result["content"]).split()).strip().lower(),
        )
        if identity not in seen:
            seen.add(identity)
            results.append(result)

    for document in search_knowledge_base(query, limit=limit):
        result = {
            **document,
            "source": "Helpdesk knowledge base",
            "source_type": "knowledge_base",
            "retrieval_method": "keyword",
        }
        identity = (
            str(result.get("title") or "").strip().lower(),
            " ".join(str(result.get("content") or "").split()).strip().lower(),
        )
        if identity not in seen:
            seen.add(identity)
            results.append(result)

    return results[:limit]


def search_knowledge_base(query: str, limit: int = 5) -> list[dict[str, Any]]:
    if not query.strip():
        return list_kb_documents()[:limit]

    words = [
        word.lower()
        for word in re.findall(r"[A-Za-z0-9_]+", query)
        if len(word) > 2 and word.lower() not in KNOWLEDGE_SEARCH_STOP_WORDS
    ]
    if not words:
        return []
    docs = list_kb_documents()

    def score(doc: dict[str, Any]) -> int:
        title = doc.get("title", "").lower()
        category = doc.get("category", "").lower()
        tags = " ".join(doc.get("tags", [])).lower()
        content = doc.get("content", "").lower()
        haystack = " ".join(
            [
                title,
                content,
                category,
                tags,
            ]
        )
        return sum(
            (4 if word in title else 0)
            + (3 if word in tags else 0)
            + (2 if word in category else 0)
            + haystack.count(word)
            for word in words
        )

    scored_docs = [(score(doc), doc) for doc in docs]
    ranked = [doc for doc_score, doc in sorted(scored_docs, key=lambda item: item[0], reverse=True) if doc_score > 0]
    return ranked[:limit]


def delete_kb_document(document_id: int) -> None:
    with connect() as connection:
        connection.execute("DELETE FROM kb_documents WHERE id = ?", (document_id,))
        connection.commit()


def dashboard_stats(
    user_id: int | None = None,
    include_all: bool = False,
) -> dict[str, Any]:
    tickets = list_tickets(user_id=user_id, include_all=include_all)
    total = len(tickets)
    open_count = sum(1 for ticket in tickets if ticket["status"] in {"open", "in_progress"})
    resolved_count = sum(1 for ticket in tickets if ticket["status"] in {"resolved", "closed"})
    critical_count = sum(1 for ticket in tickets if ticket["priority"] == "critical")
    frustrated_count = sum(1 for ticket in tickets if ticket["sentiment"] == "frustrated")

    resolution_hours = []
    for ticket in tickets:
        if not ticket.get("resolved_at"):
            continue
        try:
            created = datetime.fromisoformat(ticket["created_at"])
            resolved = datetime.fromisoformat(ticket["resolved_at"])
            resolution_hours.append((resolved - created).total_seconds() / 3600)
        except ValueError:
            continue

    return {
        "totalTickets": total,
        "openTickets": open_count,
        "resolvedTickets": resolved_count,
        "criticalTickets": critical_count,
        "frustratedEmployees": frustrated_count,
        "avgResolutionHours": round(sum(resolution_hours) / len(resolution_hours), 1)
        if resolution_hours
        else 0,
        "ticketsByCategory": dict(Counter(ticket["category"] for ticket in tickets)),
        "ticketsByPriority": dict(Counter(ticket["priority"] for ticket in tickets)),
        "sentimentBreakdown": dict(Counter(ticket["sentiment"] for ticket in tickets)),
    }


def format_kb_context(documents: list[dict[str, Any]], max_chars: int = 2400) -> str:
    blocks = []
    for document in documents:
        tags_value = document.get("tags", [])
        tags = ", ".join(str(tag) for tag in tags_value) if isinstance(tags_value, list) else str(tags_value)
        metadata = document.get("metadata") or {}
        source = str(document.get("source", "Helpdesk knowledge base"))
        page = metadata.get("page") if isinstance(metadata, dict) else None
        if isinstance(page, int):
            source = f"{source}, page {page + 1}"
        blocks.append(
            f"Title: {document.get('title', 'Knowledge document')}\n"
            f"Category: {document.get('category')}\n"
            f"Source: {source}\n"
            f"Tags: {tags}\n"
            f"Content: {document.get('content')}"
        )

    selected_blocks: list[str] = []
    used_chars = 0
    for block in blocks:
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        selected_blocks.append(block[:remaining])
        if len(block) > remaining:
            break
        used_chars += len(block)
    return "\n\n---\n\n".join(selected_blocks)


@tool
def knowledge_base_search(query: str) -> str:
    """Search local KB articles and PDF documentation for evidence relevant to a support issue."""
    return format_kb_context(search_helpdesk_knowledge(query, limit=5))


@tool
def create_helpdesk_ticket(description: str) -> str:
    """Create a basic helpdesk ticket from a support issue description."""
    ticket = create_ticket(
        title=description[:80] or "Support request",
        description=description,
        category="General",
        priority="medium",
    )
    return f"Created ticket #{ticket['id']}: {ticket['title']}"
