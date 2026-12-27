"""Compare final B/C clips using Gemini, sending only the target prompt and video bytes."""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
from collections import Counter
from pathlib import Path

import httpx

from .ablation_runner import ISSUE18_SCENES


def compare(client: httpx.Client, model: str, target: str, videos: list[Path]) -> dict:
    prompt = (
        "Blind video comparison. Judge only what you see. Target: " + target
        + " Compare action accuracy, physical motion, identity continuity and visual flicker. "
        "Prefer a coherent moving shot over a frozen or distorted shot. "
        'Return JSON {"winner":"1" or "2" or "tie","reason":"one concise sentence citing visible differences"}. '
        "Use tie for indistinguishable clips."
    )
    parts = [{"text": prompt}]
    for i, path in enumerate(videos, 1):
        parts.append({"text": f"Clip {i}"})
        parts.append({"inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(path.read_bytes()).decode()}})
    response = client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        json={"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}},
    )
    response.raise_for_status()
    payload = response.json()
    verdict = json.loads(payload["candidates"][0]["content"]["parts"][-1]["text"])
    if str(verdict["winner"]) not in ("1", "2", "tie"):
        raise ValueError("Expected clip 1, clip 2 or tie")
    return verdict


def review(report: Path, client: httpx.Client, model: str) -> dict:
    rows = json.loads(report.read_text(encoding="utf-8"))["runs"]
    pairs = {}
    groups = {"B_fixed_rule": "B", "C_llm_autonomous": "C"}
    for row in rows:
        if row["group"] not in groups:
            continue
        key = (row["scene_id"], row["seed"])
        pair = pairs.setdefault(key, {})
        group = groups[row["group"]]
        path = Path(row["attempts"][-1]["clip_path"]).resolve()
        if not path.is_relative_to(report.resolve().parent) or path.suffix != ".mp4" or not path.is_file():
            raise ValueError(f"Missing or external clip for {key}")
        if group in pair:
            raise ValueError(f"Duplicate group for {key}")
        pair[group] = path
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Expected paired B and C videos")

    rng = random.Random(18)
    items = []
    for (scene, seed), pair in pairs.items():
        orders = ["BC", "CB"]
        rng.shuffle(orders)
        votes = {}
        for order in orders:
            result = compare(client, model, ISSUE18_SCENES[scene]["base_prompt"], [pair[g] for g in order])
            choice = str(result["winner"])
            winner = "tie" if choice == "tie" else order[int(choice) - 1]
            votes[order] = {"vote": winner, "reason": result["reason"]}
        verdict = votes["BC"]["vote"] if votes["BC"]["vote"] == votes["CB"]["vote"] else "inconsistent"
        items.append({"scene": scene, "seed": seed, "votes": votes, "verdict": verdict})
    return {"reviewer": model, "counts": dict(Counter(i["verdict"] for i in items)), "pairs": items}


def main() -> None:
    parser = argparse.ArgumentParser(description="Send paired experimental videos to Gemini for anonymous comparison")
    parser.add_argument("report", type=Path)
    parser.add_argument("--model", default="gemini-4-neon")
    args = parser.parse_args()
    with httpx.Client(headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=180) as client:
        result = review(args.report, client, args.model)
    path = args.report.with_name("model_review.json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result["counts"])


if __name__ == "__main__":
    main()
