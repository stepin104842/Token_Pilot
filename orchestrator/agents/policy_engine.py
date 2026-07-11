"""
policy_engine.py
Loads the model capability matrix (Excel) and routes each TaskMsg to the
best-fit model using weighted distance scoring across ALL 16 capability
columns. Every column now has a real per-task target (from TaskRequirement),
not a blanket "ideal" default.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from orchestrator.models.schemas import TaskMsg, TaskRequirement

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "model_capabilities.xlsx"

# Maps each TaskRequirement field -> the exact Excel column name.
FIELD_TO_COLUMN = {
    "cost": "Cost",
    "tone": "Tone",
    "media_richness": "Media Richness",
    "speed": "Speed",
    "accuracy": "Accuracy",
    "privacy": "Privacy",
    "creativity": "Creativity",
    "coding_capability": "Coding Capability",
    "reliability": "Reliability",
    "structured_output": "Structured Output",
    "domain_versatility": "Domain Versatility",
    "safety_compliance": "Safety/Compliance",
    "context_handling": "Context Handling",
    "text_generation": "Text Generation",
    "image_generation": "Image Generation",
    "real_time_info_access": "Real-Time Info Access",
}

# Priority weight per field (higher = matters more when routing).
PRIORITY_WEIGHTS = {
    "cost": 1.0,
    "coding_capability": 0.92,
    "structured_output": 0.88,
    "reliability": 0.86,
    "accuracy": 0.82,
    "speed": 0.76,
    "tone": 0.68,
    "context_handling": 0.6,
    "domain_versatility": 0.48,
    "privacy": 0.42,
    "creativity": 0.42,
    "safety_compliance": 0.4,
    "media_richness": 0.3,
    "real_time_info_access": 0.26,
    "text_generation": 0.92,
    "image_generation": 0.92,
}

IMAGE_TASK_KEYWORDS = ["image", "photo", "gallery", "graphic", "illustration"]


def load_model_matrix(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.set_index("Model AI")
    return df


def _is_image_task(task: TaskMsg) -> bool:
    text = f"{task.task_name} {task.description}".lower()
    return any(keyword in text for keyword in IMAGE_TASK_KEYWORDS)


def score_model(task: TaskMsg, model_row: pd.Series) -> float:
    """Lower score = better fit. Compares the task's own target for every
    one of the 16 parameters against the model's capability on that column."""
    req = task.requirements
    image_task = _is_image_task(task)

    task_vector = []
    model_vector = []
    weight_vector = []

    for field, column in FIELD_TO_COLUMN.items():
        weight = PRIORITY_WEIGHTS[field]

        # Special case: coding capability is irrelevant for image tasks
        if image_task and field == "coding_capability":
            weight = 0

        task_vector.append(getattr(req, field))
        model_vector.append(model_row[column])
        weight_vector.append(weight)

    task_vector = np.array(task_vector)
    model_vector = np.array(model_vector)
    weight_vector = np.array(weight_vector)

    distance = np.linalg.norm((task_vector - model_vector) * weight_vector)
    return float(distance)


def route_task(task: TaskMsg, model_matrix: pd.DataFrame,
                confidence_threshold: float = 6.0) -> TaskMsg:
    scores = {
        model_name: score_model(task, row)
        for model_name, row in model_matrix.iterrows()
    }

    best_model = min(scores, key=scores.get)
    best_score = scores[best_model]

    task.assigned_model = best_model
    task.match_score = round(best_score, 3)

    if best_score > confidence_threshold:
        print(f"[policy_engine] WARNING: low-confidence match for "
              f"'{task.task_name}' -> {best_model} (distance={best_score:.2f})")

    return task


def route_all(tasks: list[TaskMsg], model_matrix: pd.DataFrame) -> list[TaskMsg]:
    return [route_task(t, model_matrix) for t in tasks]


if __name__ == "__main__":
    matrix = load_model_matrix()

    test_tasks = [
        TaskMsg(
            task_id="T1", task_name="hero_section",
            description="Warm, friendly hero copy for a bakery landing page",
            requirements=TaskRequirement(
                cost=1, tone=5, media_richness=2, speed=3, accuracy=3,
                privacy=1, creativity=4, coding_capability=1, reliability=3,
                structured_output=1, domain_versatility=2, safety_compliance=2,
                context_handling=2, text_generation=5, image_generation=1,
                real_time_info_access=1,
            ),
        ),
        TaskMsg(
            task_id="T2", task_name="image_gallery",
            description="Generate bread photos for a scrollable image gallery",
            requirements=TaskRequirement(
                cost=1, tone=1, media_richness=5, speed=2, accuracy=3,
                privacy=1, creativity=4, coding_capability=1, reliability=3,
                structured_output=1, domain_versatility=1, safety_compliance=2,
                context_handling=1, text_generation=1, image_generation=5,
                real_time_info_access=1,
            ),
        ),
    ]

    routed = route_all(test_tasks, matrix)
    for t in routed:
        print(f"{t.task_name:25s} -> {t.assigned_model:20s} (score={t.match_score})")