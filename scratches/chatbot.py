from ollama import chat
from config import MODEL


SYSTEM_PROMPT = """
You are a helpful AI assistant.

Keep responses concise.

Remember previous conversation supplied to you.
"""


class ChatBot:

    def __init__(self):
        pass

    def reply(self, history, user_message):

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        # Add conversation history
        for sender, message in history:

            role = "user"

            if sender == "assistant":
                role = "assistant"

            messages.append(
                {
                    "role": role,
                    "content": message
                }
            )

        messages.append(
            {
                "role": "user",
                "content": user_message
            }
        )

        response = chat(
            model=MODEL,
            messages=messages
        )

        return response["message"]["content"]