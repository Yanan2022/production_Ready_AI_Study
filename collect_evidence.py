"""Call the running server and record proof that /chat streams and /quiz is valid.

Usage: python collect_evidence.py [server_url] [output_folder]
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from schemas import Quiz

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
folder = Path(sys.argv[2] if len(sys.argv) > 2 else "evidence")

with httpx.Client(base_url=url, timeout=120) as client:
    provider = client.get("/health").raise_for_status().json()["provider"]
    lines = [f"Provider: {provider}", f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}", "", "== GET /chat =="]

    start = time.perf_counter()
    times = []
    with client.stream("GET", "/chat", params={"question": "Give me 3 study tips."}) as response:
        response.raise_for_status()
        for piece in response.iter_text():
            if piece:
                times.append(time.perf_counter() - start)
                lines.append(f"+{times[-1]:.3f}s {piece!r}")
    streamed = len(times) > 1 and times[-1] > times[0]
    lines.append(f"{len(times)} pieces received. Streaming: {'YES' if streamed else 'NO'}")

    lines += ["", "== POST /quiz =="]
    response = client.post("/quiz", json={"topic": "the water cycle", "num_questions": 2})
    response.raise_for_status()
    quiz = Quiz.model_validate(response.json())  # raises if the shape is wrong
    lines += [quiz.model_dump_json(indent=2), "Schema-valid: YES"]

folder.mkdir(exist_ok=True)
output = folder / f"{provider}.txt"
output.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\nSaved to {output}")
sys.exit(0 if streamed else 1)
