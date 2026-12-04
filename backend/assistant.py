"""Ask ARGUS: answers questions about the videos, people and eyes by letting the model call tools.

One question runs a short loop: the model reads the question, calls tools, reads their results and
answers. The answer comes back with the steps it took and the cards (faces, eyes, comparisons) its
tools found, so the app can show them.
"""

import json
import time

from backend.ai import OllamaClient
from backend.assistant_tools import SPECS, Tools, pid
from backend.jobs import Engine
from backend.store import DemoStore

MAX_STEPS = 6
MAX_HISTORY = 12
MAX_RESULT_CHARS = 6000

SYSTEM = """You are ARGUS, the assistant inside an iris and eye recognition app for video.
Videos have IDs like V040. People tracked in a video are P01, P02 and so on. Saved people have IDs like ARG-7K2M-4QX9TB.
Use the tools to answer; never guess IDs, scores, sizes or verdicts. If a tool returns an error, fix the call or say what is missing.
Scores go from 0 to 1; the match line is the score needed to call two people the same.
If the eyes are not big enough to decide, say there is not enough eye detail and give no same or different call, even when the score is high.
You can run matching, searching and comparing. You cannot save, delete or rename anything; tell the user to use the app's buttons for that.
Answer in short, plain sentences. Name videos, people and IDs exactly as the tools give them."""


class Assistant:
    def __init__(self, client: OllamaClient, engine: Engine, store: DemoStore):
        self.client, self.engine, self.store = client, engine, store

    def _context_note(self, context: dict | None) -> str:
        """Tells the model which video and person are open in the app, so "this person" works."""
        job = self.engine.jobs.get((context or {}).get("job") or "")
        if job is None:
            return "No video is open in the app."
        note = f"Open in the app: video {job.code} ({job.title or job.filename}, location {job.location or 'none'})."
        person = (context or {}).get("person")
        if isinstance(person, int):
            note += f" Selected person: {pid(person)}."
        return note

    def ask(self, history: list[dict], context: dict | None = None) -> dict:
        started = time.monotonic()
        tools = Tools(self.engine, self.store, self.client)
        messages = [{"role": "system", "content": f"{SYSTEM}\n{self._context_note(context)}"}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]]
        steps = []
        for _ in range(MAX_STEPS):
            reply = self.client.chat(messages, SPECS)["message"]
            calls = reply.get("tool_calls") or []
            if not calls:
                return {"answer": (reply.get("content") or "").strip(), "steps": steps, "cards": tools.cards,
                        "seconds": round(time.monotonic() - started, 2)}
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                result = tools.run(name, args)
                steps.append({"tool": name, "args": args, "error": result.get("error", "")})
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(result, default=str)[:MAX_RESULT_CHARS]})
        return {"answer": "That took too many steps. Try asking about one video or one person at a time.",
                "steps": steps, "cards": tools.cards, "seconds": round(time.monotonic() - started, 2)}