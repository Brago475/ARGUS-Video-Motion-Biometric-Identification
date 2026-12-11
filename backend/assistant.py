"""Ask ARGUS: answers questions about the videos, people and eyes by letting the model call tools.

One question runs a short loop: the model reads the question, calls tools, reads their results and
answers. The answer comes back with the steps it took, the cards (faces, eyes, frames, comparisons)
its tools found, and the actions (open, play, speed, jump, follow) the app should carry out in the Workspace.
The app's state (open video, selected person, video time) is attached to the latest question, so it wins
over anything named earlier in the chat.

Answers are checked before they are sent: video IDs, saved IDs and dates must come from a tool result,
the user's words or the open video; saying the video changed or a picture was taken needs a tool that did
it; and an answer that only promises a next step is sent back to do it. An answer that fails the check is
sent back to the model once to fix. Offers and questions at the end of an answer are removed.
"""

import json
import re
import time

from backend.ai import OllamaClient
from backend.assistant_tools import SPECS, Tools, pid, stamp
from backend.jobs import Engine
from backend.store import DemoStore

MAX_STEPS = 8
MAX_HISTORY = 12
MAX_RESULT_CHARS = 6000
FACTS = re.compile(r"\bV\d{3,}\b|\bARG-[A-Z0-9]{4}-[A-Z0-9]{6}\b|\b\d{4}-\d{2}-\d{2}\b")
MOVES = re.compile(r"\b(now playing|is playing|started playing|opened|is now open|jumped|moved|went to|"
                   r"now following|is following|paused|slowed|sped up|speed is now|set the speed)\b", re.IGNORECASE)
SHOTS = re.compile(r"\b(took a picture|taken a picture|took a pic|zoomed|looked at the frame)\b", re.IGNORECASE)
PROMISE = re.compile(r"\b(let me|i'll|i will|i am going to|i'm going to)\b[^.!?]*[.!?]?\s*$", re.IGNORECASE)
OFFER = re.compile(r"\s*\b(would you like|do you want|shall i|should i|let me know|if you'd like|if you want|"
                   r"i can also)\b[\s\S]*$", re.IGNORECASE)
SHOT_TOOLS = {"take_picture", "look_at_frame", "look_at_eye"}

SYSTEM = """You are ARGUS, the assistant built into an iris and eye recognition app for video. You are one of the app's controls: a tool, not a chat partner.
Videos have IDs like V040. People tracked in a video are P01, P02 and so on. Saved people have IDs like ARG-7K2M-4QX9TB.

How to work:
- Do the task with the tools, then report the result in one to three short sentences and stop.
- Never end with a question, an offer or a list of options. Never write "Would you like" or "Let me know". If a next step is obvious, do it before answering.
- Never write what you are about to do ("Let me...", "I'll..."). Call the tool instead.
- Ask a question only when no tool call can make progress.
- Everything you know comes from the tools. Never state a video ID, saved ID, date, time, score, size or verdict that a tool did not return in this reply. If you need a fact, call the tool that has it, even if it came up earlier in the chat.
- Never say the video was opened, played, paused, sped up, slowed, moved or followed, or that a picture was taken, unless you called the tool that did it in this reply.
- The app state sent with the latest question (open video, selected person, video time) is the truth now. It overrides any video or person named earlier in the chat. Never open a video that is already open.
- "This person", "him", "her" and "them" mean the selected person; pass "this" as the person. "This video", "the current video" and "here" mean the open video; pass "this" as the video. "Now", or no time given, means the video time now; pass "now" as the time.
- Short follow-ups like "where", "why", "again" or "and her?" continue the last question about the same person or video.
- "Where" about a person means where they were seen: use find_id for a saved ID, or search_everywhere for a tracked person, and answer with the videos and locations.
- When the user names a saved ID, call find_id first. To show that person, open the video they were saved from and call follow_person with the saved ID.
- "Anyone", "someone" or "random" means you pick. Prefer people with eye pictures; skip people with no usable eye.
- Times: the user may write 1.20 for 1:20 and 1.20.5 for 1:20.5. Pass times as the user wrote them. For a frame number, pass it like "frame 192".
- If a tool returns an error, fix the call and try again without asking. If a person is not in view at the time asked, take_picture uses the nearest moment they are in view; say so in the answer.
- To show the user a video, use open_video, then play_video, set_speed, jump_to or follow_person. To see what is in the video yourself, use look_at_frame.
- To take a picture of someone, zoom in, enhance, or check an eye at a moment, use take_picture with "now", "this" and "best" unless the user said otherwise.
- For oldest or newest video, use the oldest and newest fields of list_videos.
- Scores go from 0 to 1; the match line is the score needed to call two people the same.
- When can_decide is false, say there is not enough eye detail and give no same or different call. When it is true, give the call.
- You can run matching, searching and comparing. You cannot save, delete or rename anything; the user does that with the app's buttons.
- Answer in short, plain sentences. Name videos, people and IDs exactly as the tools give them."""

CHECK_FACTS = ("Check your answer: it mentions {facts}, which no tool returned in this reply. Call the tool that gives "
               "this information, or answer again without it.")
CHECK_CLAIM = ("Check your answer: it says the video changed, but no tool changed it. Call open_video, play_video, set_speed, "
               "jump_to or follow_person now, or say plainly that you did not do it.")
CHECK_SHOT = ("Check your answer: it says a picture was taken or a frame was looked at, but no tool did it in this reply. "
              "Call take_picture or look_at_frame now, or say plainly that you did not do it.")
CHECK_PROMISE = "Check your answer: it says what you are about to do instead of doing it. Call the tool now, then answer with the result."
UNCHECKED = "\n\nNot confirmed by a tool: {facts}."

WRAP_UP = "Stop calling tools now. Answer the user with what the tool results so far show, and say what is still unknown."


class Assistant:
    def __init__(self, client: OllamaClient, engine: Engine, store: DemoStore):
        self.client, self.engine, self.store = client, engine, store

    def _context_note(self, context: dict | None) -> str:
        """Tells the model which video and person are open in the app, so "this person" works."""
        job = self.engine.jobs.get((context or {}).get("job") or "")
        if job is None:
            return "No video is open in the app; use open_video before play_video, jump_to or follow_person."
        note = f"Open in the app: video {job.code} ({job.title or job.filename}, location {job.location or 'none'})."
        person = (context or {}).get("person")
        if isinstance(person, int):
            note += f" Selected person: {pid(person)}."
        at = (context or {}).get("time")
        if isinstance(at, (int, float)):
            note += f" Video time now: {stamp(float(at))}."
        return note

    def _tidy(self, answer: str) -> str:
        """Removes offers, questions and promises left at the end of an answer."""
        text = answer.strip()
        for pattern in (OFFER, PROMISE):
            cut = pattern.search(text)
            if cut and cut.start() > 0:
                text = text[:cut.start()].rstrip()
        return text

    def _done(self, answer: str, steps: list, tools: Tools, started: float, extra: str = "") -> dict:
        text = self._tidy(answer) + extra
        return {"answer": text.strip() or "No answer came back.", "steps": steps, "cards": tools.cards,
                "actions": tools.actions, "seconds": round(time.monotonic() - started, 2)}

    def _problem(self, answer: str, known: str, tools: Tools, steps: list) -> tuple[str, list[str]]:
        """What is wrong with an answer: unknown facts, a claimed change or picture with no tool, or a promise."""
        unknown = sorted({f for f in FACTS.findall(answer) if f not in known})
        if unknown:
            return CHECK_FACTS.format(facts=", ".join(unknown)), unknown
        if MOVES.search(answer) and not tools.actions:
            return CHECK_CLAIM, []
        if SHOTS.search(answer) and not any(s["tool"] in SHOT_TOOLS and not s["error"] for s in steps):
            return CHECK_SHOT, []
        if PROMISE.search(answer.strip()):
            return CHECK_PROMISE, []
        return "", []

    def ask(self, history: list[dict], context: dict | None = None) -> dict:
        started = time.monotonic()
        ctx = context or {}
        person = ctx.get("person") if isinstance(ctx.get("person"), int) else None
        now = float(ctx["time"]) if isinstance(ctx.get("time"), (int, float)) else None
        tools = Tools(self.engine, self.store, self.client, ctx.get("job"), person=person, now=now)
        note = self._context_note(ctx)
        messages = [{"role": "system", "content": f"{SYSTEM}\n{note}"}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-MAX_HISTORY:]]
        if messages[-1]["role"] == "user":
            messages[-1] = {**messages[-1], "content": f"{messages[-1]['content']}\n\n[App now: {note}]"}
        known = note + " " + " ".join(m["content"] for m in history if m["role"] == "user")
        steps, checked = [], False
        for _ in range(MAX_STEPS):
            reply = self.client.chat(messages, SPECS)["message"]
            calls = reply.get("tool_calls") or []
            if not calls:
                answer = reply.get("content") or ""
                problem, unknown = self._problem(answer, known, tools, steps)
                if not problem:
                    return self._done(answer, steps, tools, started)
                if checked:
                    extra = UNCHECKED.format(facts=", ".join(unknown)) if unknown else ""
                    return self._done(answer, steps, tools, started, extra)
                checked = True
                messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": problem}]
                continue
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                result = tools.run(name, args)
                steps.append({"tool": name, "args": args, "error": result.get("error", "")})
                text = json.dumps(result, default=str)
                known += " " + text
                messages.append({"role": "tool", "tool_name": name, "content": text[:MAX_RESULT_CHARS]})
        messages.append({"role": "user", "content": WRAP_UP})
        final = self.client.chat(messages)["message"]
        return self._done(final.get("content") or "", steps, tools, started)