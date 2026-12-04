"""Ask ARGUS: answers questions about the videos, people and eyes by letting the model call tools.

One question runs a short loop: the model reads the question, calls tools, reads their results and
answers. The answer comes back with the steps it took, the cards (faces, eyes, frames, comparisons)
its tools found, and the actions (jump, follow) the app should carry out on the open video.
"""

import json
import time

from backend.ai import OllamaClient
from backend.assistant_tools import SPECS, Tools, pid
from backend.jobs import Engine
from backend.store import DemoStore

MAX_STEPS = 8
MAX_HISTORY = 12
MAX_RESULT_CHARS = 6000

SYSTEM = """You are ARGUS, the assistant built into an iris and eye recognition app for video. You are part of the app's controls.
Videos have IDs like V040. People tracked in a video are P01, P02 and so on. Saved people have IDs like ARG-7K2M-4QX9TB.

How to work:
- Act, don't ask. Use the tools right away and answer from their results. Ask a question only when no tool call could make progress.
- "This person", "him", "her" and "them" mean the selected person. "This video" means the open video.
- "Anyone", "someone" or "random" means you pick. Prefer people with eye pictures; skip people with no usable eye.
- If a tool returns an error, fix the call or try the next sensible option instead of giving up.
- To show the user something in the video, use jump_to or follow_person. To see what is in the video yourself, use look_at_frame.
- Never guess IDs, scores, sizes, times or verdicts; use the numbers the tools give.
- Scores go from 0 to 1; the match line is the score needed to call two people the same.
- If the eyes are not big enough to decide, say there is not enough eye detail and give no same or different call, even when the score is high.
- You can run matching, searching and comparing. You cannot save, delete or rename anything; the user does that with the app's buttons.
- Answer in short, plain sentences. Name videos, people and IDs exactly as the tools give them."""

WRAP_UP = "Stop calling tools now. Answer the user with what the tool results so far show, and say what is still unknown."


class Assistant:
    def __init__(self, client: OllamaClient, engine: Engine, store: DemoStore):
        self.client, self.engine, self.store = client, engine, store

    def _context_note(self, context: dict | None) -> str:
        """Tells the model which video and person are open in the app, so "this person" works."""
        job = self.engine.jobs.get((context or {}).get("job") or "")
        if job is None:
            return "No video is open in the app, so jump_to and follow_person can't be used."
        note = f"Open in the app: video {job.code} ({job.title or job.filename}, location {job.location or 'none'})."
        person = (context or {}).get("person")
        if isinstance(person, int):
            note += f" Selected person: {pid(person)}."
        return note

    def _done(self, answer: str, steps: list, tools: Tools, started: float) -> dict:
        return {"answer": answer.strip() or "No answer came back.", "steps": steps, "cards": tools.cards,
                "actions": tools.actions, "seconds": round(time.monotonic() - started, 2)}

    def ask(self, history: list[dict], context: dict | None = None) -> dict:
        started = time.monotonic()
        tools = Tools(self.engine, self.store, self.client, (context or {}).get("job"))
        messages = [{"role": "system", "content": f"{SYSTEM}\n{self._context_note(context)}"}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]]
        steps = []
        for _ in range(MAX_STEPS):
            reply = self.client.chat(messages, SPECS)["message"]
            calls = reply.get("tool_calls") or []
            if not calls:
                return self._done(reply.get("content") or "", steps, tools, started)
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
        messages.append({"role": "user", "content": WRAP_UP})
        final = self.client.chat(messages)["message"]
        return self._done(final.get("content") or "", steps, tools, started)