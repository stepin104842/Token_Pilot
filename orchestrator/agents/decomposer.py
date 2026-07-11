"""
decomposer.py
Uses existing llm.invoke() instead of Ollama
"""

import json
from orchestrator.agents.ai_models import llm   # ✅ your existing LLM wrapper

from orchestrator.models.schemas import TaskMsg, TaskRequirement


SYSTEM_PROMPT = """You are a task decomposition engine for a website-building \
pipeline. Given a user's request and their overall cost/tone/media_richness \
scores (0-5 scale), break the work into 3 concrete build tasks.

For EACH task, estimate ALL 16 of these requirement scores on a 0-5 scale \
(0 = not needed at all for this task, 5 = critical for this task) based on \
what that SPECIFIC task actually needs — do not copy the same values across \
every task. Use 0 freely for anything genuinely irrelevant to a task — e.g. \
a pure-copy task should score image_generation=0 and coding_capability=0. A \
code task should score high on coding_capability and structured_output, and \
0-1 on tone and creativity. An image task should score high on \
image_generation and media_richness, and 0 on coding_capability.

Respond with ONLY a JSON array, no explanation, no markdown code fences, \
no preamble. Match this exact shape:

[
  {
    "task_id": "T1",
    "task_name": "short_snake_case_name",
    "description": "one sentence describing the task",
    "requirements": {
      "cost": 0, "tone": 0, "media_richness": 0, "speed": 0, "accuracy": 0,
      "privacy": 0, "creativity": 0, "coding_capability": 0, "reliability": 0,
      "structured_output": 0, "domain_versatility": 0, "safety_compliance": 0,
      "context_handling": 0, "text_generation": 0, "image_generation": 0,
      "real_time_info_access": 0
    }
  }
]
"""


def _build_user_prompt(raw_input: str, cost: int, tone: int, media_richness: int) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"User request:\n{raw_input}\n\n"
        f"Overall scores — cost: {cost}, tone: {tone}, media_richness: {media_richness}\n\n"
        f"Break this into tasks now."
    )


def _clean_json(raw_output: str) -> str:
    """Strip markdown fences if model adds them."""
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        cleaned = cleaned.removeprefix("json").strip()
    cleaned = cleaned.replace("```", "").strip()
    return cleaned


def decompose(raw_input: str, cost: int, tone: int, media_richness: int,
              max_retries: int = 2) -> list[TaskMsg]:

    user_prompt = _build_user_prompt(raw_input, cost, tone, media_richness)

    last_error = None

    for attempt in range(max_retries + 1):
        # ✅ USING YOUR EXISTING LLM
        response = llm.invoke(user_prompt)
        print('***************')
        r = (response.response_metadata)
        completion_tokens = r['token_usage']['completion_tokens']

        print(completion_tokens)
        prompt_tokens = r['token_usage']['prompt_tokens']
        with open("orchestrator/outputs/token_usage.txt", "a", encoding="utf-8") as f:
            f.write("\n--- NEW RUN ---\n")
            f.write("\n"+"Model: "+llm.deployment_name+"\n")
            f.write("\n"+"Input token: "+str(prompt_tokens)+"\n")
            f.write("\n"+"Output token: "+str(completion_tokens)+"\n")
        print('***************')
        raw_output = response.content

        try:
            cleaned = _clean_json(raw_output)
            data = json.loads(cleaned)

            tasks = [TaskMsg(**item) for item in data]
            return tasks

        except (json.JSONDecodeError, TypeError) as e:
            last_error = e
            print(f"[decomposer] attempt {attempt + 1} failed, retrying...")
            continue

    raise ValueError(
        f"[decomposer] failed after {max_retries + 1} attempts. Last error: {last_error}"
    )


# if __name__ == "__main__":
#     sample_input = (
#         "Build me a landing page for my bakery. Keep it cheap since I'm just "
#         "testing the idea — no fancy paid stuff. I want it to sound warm and "
#         "friendly, like you're talking to a neighbor, not corporate. Also I "
#         "want it visually rich — lots of photos of the bread, maybe a little "
#         "animation when you scroll, not just plain text on a white page."
#     )

#     tasks = decompose(sample_input, cost=2, tone=3, media_richness=4)

#     for t in tasks:
#         print(t.model_dump_json(indent=2))