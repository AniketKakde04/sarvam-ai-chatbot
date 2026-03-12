import sqlite3
import os

# Create database connection
db_path = os.path.join(os.path.dirname(__file__), "chat.db")
conn = sqlite3.connect(db_path, check_same_thread=False)
cursor = conn.cursor()

# Create table if not exists
cursor.execute("""
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT,
    content TEXT
)
""")

conn.commit()


# Function to save message
def save_message(role, content):
    cursor.execute(
        "INSERT INTO messages (role, content) VALUES (?, ?)",
        (role, content)
    )
    conn.commit()


# Function to fetch all messages
def get_messages():
    cursor.execute("SELECT role, content FROM messages")
    rows = cursor.fetchall()

    messages = []
    for role, content in rows:
        messages.append({
            "role": role,
            "content": content
        })

    return messages

