import sqlite3
from config import DATABASE


class ChatDatabase:

    def __init__(self):
        self.conn = sqlite3.connect(DATABASE)
        self.cursor = self.conn.cursor()

        self.create_table()

    def create_table(self):

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id TEXT,

            sender TEXT,

            message TEXT,

            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP

        )
        """)

        self.conn.commit()

    def save_message(self, session_id, sender, message):

        self.cursor.execute("""

        INSERT INTO conversations
        (session_id,sender,message)

        VALUES(?,?,?)

        """, (session_id, sender, message))

        self.conn.commit()

    def get_history(self, session_id):

        self.cursor.execute("""

        SELECT sender,message

        FROM conversations

        WHERE session_id=?

        ORDER BY id

        """, (session_id,))

        return self.cursor.fetchall()

    def close(self):

        self.conn.close()