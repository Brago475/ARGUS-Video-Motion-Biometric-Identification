"""Talks to the Ollama server that runs the ARGUS assistant model on the GPU PC.

Uses only the standard library. The address and model come from the "ai" section of app.yaml.
Every call has a timeout, so a PC that is off or asleep shows as offline instead of hanging the app.

Check the connection: python -m backend.ai
"""

import json
import urllib.error
import urllib.request

STATUS_TIMEOUT_S = 3
DEFAULT_CONTEXT = 16384
DEFAULT_TIMEOUT_S = 120


class AIOffline(RuntimeError):
    """The assistant model can't be reached or returned an error."""


class OllamaClient:
    def __init__(self, cfg: dict):
        self.url = (cfg.get("url") or "").rstrip("/")
        self.model = cfg.get("model") or ""
        self.context = int(cfg.get("context") or DEFAULT_CONTEXT)
        self.timeout = float(cfg.get("timeout_s") or DEFAULT_TIMEOUT_S)

    @property
    def configured(self) -> bool:
        return bool(self.url and self.model)

    def _request(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{self.url}{path}", data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as res:
                return json.loads(res.read().decode())
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:300]
            raise AIOffline(f"Assistant error {err.code}: {detail}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise AIOffline(f"Can't reach the assistant at {self.url}: {getattr(err, 'reason', err)}") from err

    def status(self) -> dict:
        """Whether the assistant PC answers, and whether the model is installed and already loaded."""
        out = {"configured": self.configured, "online": False, "model": self.model, "installed": False,
               "loaded": False, "version": "", "error": ""}
        if not self.configured:
            out["error"] = "The assistant is not set up in app.yaml"
            return out
        try:
            out["version"] = self._request("/api/version", timeout=STATUS_TIMEOUT_S).get("version", "")
            installed = {m.get("name") for m in self._request("/api/tags", timeout=STATUS_TIMEOUT_S).get("models", [])}
            loaded = {m.get("name") for m in self._request("/api/ps", timeout=STATUS_TIMEOUT_S).get("models", [])}
        except AIOffline as err:
            out["error"] = str(err)
            return out
        out.update(online=True, installed=self.model in installed, loaded=self.model in loaded)
        if not out["installed"]:
            out["error"] = f"Model {self.model} is not installed on the assistant PC"
        return out

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """One reply from the model; thinking is off so answers come back quickly."""
        body = {"model": self.model, "messages": messages, "stream": False, "think": False,
                "options": {"num_ctx": self.context}}
        if tools:
            body["tools"] = tools
        return self._request("/api/chat", body)


if __name__ == "__main__":
    from pipeline.config import load_config

    client = OllamaClient(load_config("app").get("ai") or {})
    print(json.dumps(client.status(), indent=2))
    reply = client.chat([{"role": "user", "content": "Reply with exactly: ARGUS assistant connected."}])
    seconds = reply.get("total_duration", 0) / 1e9
    print(f"{reply['message']['content']}  ({seconds:.2f} s)")