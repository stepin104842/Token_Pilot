import uuid

from chatbot import ChatBot
from database import ChatDatabase


db = ChatDatabase()

bot = ChatBot()

session_id = str(uuid.uuid4())

print("\nLocal ChatBot")
print("Type 'exit' to quit.\n")


while True:

    user = input("You : ")

    if user.lower() == "exit":
        break

    db.save_message(session_id, "user", user)

    history = db.get_history(session_id)

    reply = bot.reply(history, user)

    print("\nBot :", reply)
    print()

    db.save_message(session_id, "assistant", reply)

db.close()