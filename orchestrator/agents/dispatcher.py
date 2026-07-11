"""
dispatcher.py

Dispatches routed TaskMsg objects to the correct LLM instance
and generates HTML snippets for building a real website.
"""

from orchestrator.models.schemas import TaskMsg

# ✅ Import your LLM instances
from orchestrator.agents.ai_models import (
    # codex_llm,
    mini_llm,
    gpt52_llm,
    gpt54_text_llm,
    gpt54_vision_web_llm,
    gpt54_vision_local_llm,
    gpt54_translation_llm,
    gpt54_ocr_llm,
    # embeddings_llm,
)


# =========================
# 🔹 Core LLM Call Utility
# =========================
def _invoke(llm, task: TaskMsg, role_instruction: str = "") -> str:
    """
    Calls the given LLM and forces HTML output.
    """

    prompt = f"""
You are building a real website.

Return ONLY valid HTML snippet.
Do NOT include markdown, explanations, or ``` blocks.

Section: {task.task_name}

Requirements:
{task.description}

Additional Instructions:
{role_instruction}
"""

    print("Model object:", llm)

    if hasattr(llm, "model_name"):
        print("model_name =", llm.model_name)

    if hasattr(llm, "deployment_name"):
        print("deployment_name =", llm.deployment_name)

    response = llm.invoke(prompt)
    r = (response.response_metadata)
    completion_tokens = r['token_usage']['completion_tokens']
    prompt_tokens = r['token_usage']['prompt_tokens']
    with open("orchestrator/outputs/token_usage.txt", "a", encoding="utf-8") as f:
            f.write("\n"+"Model: "+llm.deployment_name+"\n")
            f.write("\n"+"Input token: "+str(prompt_tokens)+"\n")
            f.write("\n"+"Output token: "+str(completion_tokens)+"\n")
    print('***************')
    print(response.response_metadata)
    print('***************')

    # ✅ Handle AIMessage safely
    output = getattr(response, "content", str(response))

    return output.strip()


# =========================
# 🔹 Model Handlers
# =========================

# def _handle_codex(task: TaskMsg) -> str:
#     return _invoke(
#         codex_llm,
#         task,
#         "Focus on clean HTML, semantic structure, and any required JS for interactivity.",
#     )


def _handle_mini(task: TaskMsg) -> str:
    return _invoke(
        mini_llm,
        task,
        "Keep it simple, fast, and minimal HTML.",
    )


def _handle_gpt52(task: TaskMsg) -> str:
    return _invoke(
        gpt52_llm,
        task,
        "Balanced HTML with decent structure and readability.",
    )


def _handle_gpt54_text(task: TaskMsg) -> str:
    return _invoke(
        gpt54_text_llm,
        task,
        "Generate high-quality, polished HTML with good layout.",
    )


def _handle_vision_web(task: TaskMsg) -> str:
    return _invoke(
        gpt54_vision_web_llm,
        task,
        "Include <img> tags using realistic public image URLs (Unsplash style).",
    )


def _handle_vision_local(task: TaskMsg) -> str:
    return _invoke(
        gpt54_vision_local_llm,
        task,
        "Include <img> tags referencing local-style placeholders.",
    )


def _handle_translation(task: TaskMsg) -> str:
    return _invoke(
        gpt54_translation_llm,
        task,
        "Ensure translated text is properly embedded inside HTML.",
    )


def _handle_ocr(task: TaskMsg) -> str:
    return _invoke(
        gpt54_ocr_llm,
        task,
        "Extract text and format it cleanly inside HTML.",
    )


# def _handle_embeddings(task: TaskMsg) -> str:
#     return "<!-- Embeddings model does not generate HTML output -->"


def _unsupported_model(task: TaskMsg) -> str:
    return f"<!-- No handler for model: {task.assigned_model} -->"


# =========================
# 🔹 Model Mapping
# =========================

MODEL_HANDLERS = {
    # "Codex (gpt-5.3-codex)": _handle_codex,
    "GPT-5 Mini": _handle_mini,
    "GPT-5.2": _handle_gpt52,
    "GPT-5.4 - Text": _handle_gpt54_text,
    "GPT-5.4 - Vision (Web URL)": _handle_vision_web,
    "GPT-5.4 - Vision (Local Image)": _handle_vision_local,
    "GPT-5.4 - Translation": _handle_translation,
    "GPT-5.4 - OCR": _handle_ocr,
    # "Embeddings Large": _handle_embeddings,
}


# =========================
# 🔹 Dispatch Functions
# =========================

def dispatch_task(task: TaskMsg) -> TaskMsg:
    handler = MODEL_HANDLERS.get(task.assigned_model, _unsupported_model)
    task.output = handler(task)
    return task


def dispatch_all(tasks: list[TaskMsg]) -> list[TaskMsg]:
    return [dispatch_task(t) for t in tasks]