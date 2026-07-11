# from lang import llm
# print(llm.invoke("Hi"))
import os
prompt_tokens = 178
folder_path = "outputs"

# Get all txt files
files = os.path.join(folder_path, "token_count.txt")
with open(files, "w", encoding="utf-8") as f:
    f.write(str(prompt_tokens))
