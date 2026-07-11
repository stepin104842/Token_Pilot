import re
import os
from pathlib import Path
import glob

def get_info():

    # Folder path
    folder_path = "outputs"

    # Get all txt files
    files = glob.glob(os.path.join(folder_path, "token_pilot_output_*.txt"))

    # Check if files exist
    if not files:
        raise FileNotFoundError("No .txt files found in outputs folder")

    # Get latest file based on modification time
    latest_file = max(files, key=os.path.getmtime)

    print(f"Using latest file: {latest_file}")

    # Read the latest file
    with open(latest_file, "r", encoding="utf-8") as file:
        text = file.read()

    # ----------------------------
    # Extract slider values
    # ----------------------------
    cost = int(re.search(r"Cost\s*\(0-5\):\s*(\d+)", text).group(1))
    tone = int(re.search(r"Tone\s*\(0-5\):\s*(\d+)", text).group(1))
    media_richness = int(re.search(r"Media Richness\s*\(0-5\):\s*(\d+)", text).group(1))

    # ----------------------------
    # Extract FINAL SUMMARY
    # ----------------------------
    match = re.search(
        r"FINAL SUMMARY\s*-+\s*(.*?)\nIf you want,",
        text,
        re.DOTALL
    )

    final_summary = match.group(1).strip() if match else ""

    # ----------------------------
    # Print results
    # ----------------------------
    print(f"Cost: {cost}")
    print(f"Tone: {tone}")
    print(f"Media Richness: {media_richness}")

    print("\nFINAL SUMMARY:\n")
    print(final_summary)

    return (final_summary, cost, tone, media_richness)