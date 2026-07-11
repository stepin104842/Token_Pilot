from ollama import chat

response = chat(
    model="qwen3:8b",
    messages=[
        {"role": "user", "content": "Say hello!"}
    ]
)

print(response["message"]["content"])