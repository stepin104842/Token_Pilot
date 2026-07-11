"""
main.py
Full pipeline: raw user input -> decomposer -> policy engine -> dispatcher.
Run with: python main.py
"""

from orchestrator.agents.decomposer import decompose
from orchestrator.agents.policy_engine import load_model_matrix, route_all
from orchestrator.agents.dispatcher import dispatch_all
from orchestrator.agents.aggregator import build_website
from orchestrator.input_process import get_info


def run_pipeline(raw_input: str, cost: int, tone: int, media_richness: int):
    print("=== STEP 1: Decomposing into tasks ===")
    tasks = decompose(raw_input, cost, tone, media_richness)
    for t in tasks:
        print(f"  {t.task_id}: {t.task_name} -> {t.requirements}")

    print("\n=== STEP 2: Routing tasks via policy engine ===")
    model_matrix = load_model_matrix()
    routed_tasks = route_all(tasks, model_matrix)
    for t in routed_tasks:
        print(f"  {t.task_name:25s} -> {t.assigned_model:20s} (score={t.match_score})")

    print("\n=== STEP 3: Dispatching to models ===")
    completed_tasks = dispatch_all(routed_tasks)
    for t in completed_tasks:
        print(f"\n--- {t.task_name} ({t.assigned_model}) ---")
        print(t.output)

    # return completed_tasks
    print("\n=== STEP 4: Building website ===")

    file_path = build_website(completed_tasks)

    print(f"\n✅ Website generated: {file_path}")

    # return file_path


# if __name__ == "__main__":
#     # sample_input = (
#     #     "Build me a landing page for my bakery. Keep it cheap since I'm just "
#     #     "testing the idea — no fancy paid stuff. I want it to sound warm and "
#     #     "friendly, like you're talking to a neighbor, not corporate. Also I "
#     #     "want it visually rich — lots of photos of the bread, maybe a little "
#     #     "animation when you scroll, not just plain text on a white page."
#     # )
#     sample_input, cost, tone, media_richness = get_info()
#     run_pipeline(sample_input, cost=2, tone=3, media_richness=4)
