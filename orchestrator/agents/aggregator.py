"""
aggregator.py
Builds a complete website and saves it as index.html
"""

from orchestrator.models.schemas import TaskMsg
import webbrowser
import os


def build_website(tasks: list[TaskMsg]) -> str:
    sections_html = []

    for task in tasks:
        sections_html.append(task.output)

    full_html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>AI Generated Website</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 0;
            line-height: 1.6;
        }}
        section {{
            padding: 40px;
            border-bottom: 1px solid #eee;
        }}
        img {{
            max-width: 100%;
            border-radius: 10px;
        }}
        h1, h2 {{
            color: #333;
        }}
    </style>
</head>
<body>
{''.join(sections_html)}
</body>
</html>
"""

    file_path = os.path.abspath("index.html")

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    # ✅ Auto open in browser
    webbrowser.open(f"file://{file_path}")

    return file_path