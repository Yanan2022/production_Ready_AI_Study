"""A fake AI provider speaking the HTTP format shared by Mistral and OpenAI."""

import asyncio
import json
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
state: dict = {}


@app.post("/control")
async def control(request: Request):
    """Reset, then set: rate_limits (how many 429s to send), bad_quizzes, status, code."""
    state.clear()
    state.update({"rate_limits": 0, "bad_quizzes": 0, "calls": []}, **await request.json())


@app.get("/calls")
async def calls():
    return state["calls"]


def failure():
    if state.get("status"):
        return JSONResponse({"error": {"message": "boom"}}, state["status"])
    if state["rate_limits"] > 0:
        state["rate_limits"] -= 1
        return JSONResponse({"error": {"message": "slow down", "code": state.get("code")}}, 429)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    state["calls"].append(body)
    if error := failure():
        return error
    base = {"id": "x", "created": 0, "model": body["model"]}

    if body.get("stream"):

        async def events():
            for word in ["Sleep ", "well, ", "practise ", "and ", "révise."]:
                choice = {"index": 0, "delta": {"role": "assistant", "content": word}, "finish_reason": None}
                yield "data: " + json.dumps(
                    base | {"object": "chat.completion.chunk", "choices": [choice]}
                ) + "\n\n"
                await asyncio.sleep(0.15)
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    prompt = body["messages"][-1]["content"]
    text = "Answer based on: " + prompt
    if (body.get("response_format") or {}).get("type") == "json_object":
        if state["bad_quizzes"] > 0:
            state["bad_quizzes"] -= 1
            text = json.dumps({"wrong": "shape"})
        else:
            question = {"question": "Q?", "options": ["a", "b", "c", "d"], "answer": "b", "explanation": "Because."}
            n = int(re.search(r"\d+", prompt).group())
            text = json.dumps({"topic": "test", "questions": [question] * n})
    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    return base | {"object": "chat.completion", "choices": [choice], "usage": usage}


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    state["calls"].append(body)
    if error := failure():
        return error
    vocabulary = ["mitochondria", "cell", "river", "revolution"]
    data = [
        {"object": "embedding", "index": i, "embedding": [float(w in text.lower()) for w in vocabulary]}
        for i, text in enumerate(body["input"])
    ]
    usage = {"prompt_tokens": 1, "total_tokens": 1, "completion_tokens": 0}
    return {"id": "x", "object": "list", "model": body["model"], "data": data, "usage": usage}
