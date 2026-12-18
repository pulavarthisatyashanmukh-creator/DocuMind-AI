"""Optional local Ollama client for generative RAG mode.

This module only talks to a local Ollama server that the user already has
installed and running (default http://127.0.0.1:11434). It does not install
Ollama and does not download models. It uses the existing `requests`
dependency. Document text and prompts are never logged here.
"""

import logging

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_READ_TIMEOUT = 60.0
DEFAULT_GENERATE_TIMEOUT = 120.0

# Lightweight CPU-friendly instruction models, in order of preference.
# These are only preferences. If none is installed, the client does not
# download anything. It reports which local models are available.
PREFERRED_MODELS = (
    "llama3.2:1b",
    "llama3.2:3b",
    "qwen2.5:1.5b",
    "qwen2.5:0.5b",
    "qwen2.5:3b",
    "phi3:mini",
    "gemma2:2b",
    "phi3",
    "llama3.2",
    "qwen2.5",
    "mistral",
    "llama3",
)


class OllamaError(Exception):
    """Error for Ollama connection, model or response problems."""


class OllamaClient:
    """Small HTTP client for a local Ollama server."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        generate_timeout: float = DEFAULT_GENERATE_TIMEOUT,
    ):
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.strip().rstrip("/")
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.generate_timeout = float(generate_timeout)

    def list_models(self) -> list[str]:
        """Return the names of locally installed models.

        Raises OllamaError when the server is not reachable or returns bad data.
        """
        url = f"{self.base_url}/api/tags"
        try:
            response = requests.get(
                url, timeout=(self.connect_timeout, self.read_timeout)
            )
        except requests.RequestException as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code} for /api/tags"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaError("Ollama returned invalid JSON for /api/tags") from exc
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names: list[str] = []
        for item in models:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())
        return names

    def is_available(self) -> bool:
        """Return True if a local Ollama server answers with a model list."""
        try:
            self.list_models()
        except OllamaError:
            return False
        return True

    def status(self) -> dict:
        """Return a small status dictionary. Never raises."""
        try:
            models = self.list_models()
        except OllamaError as exc:
            return {
                "available": False,
                "base_url": self.base_url,
                "models": [],
                "error": str(exc),
            }
        return {
            "available": True,
            "base_url": self.base_url,
            "models": models,
            "error": None,
        }

    def select_model(self, preferred: tuple[str, ...] | None = None) -> str | None:
        """Pick a local model name. Returns None when no local model exists.

        Does not download models. An explicitly requested preferred model is
        used when installed. Otherwise the first preferred model that exists
        locally is used, and finally any installed model.
        """
        models = self.list_models()
        if not models:
            return None
        preferences = tuple(preferred) if preferred else PREFERRED_MODELS
        lowered = {name.lower(): name for name in models}
        for wanted in preferences:
            if wanted.lower() in lowered:
                return lowered[wanted.lower()]
        for wanted in preferences:
            base = wanted.lower().split(":")[0]
            for installed in models:
                if installed.lower().split(":")[0] == base:
                    return installed
        return models[0]

    def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.1,
        num_predict: int = 256,
    ) -> str:
        """Generate one non-streaming answer from a local model."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=(self.connect_timeout, self.generate_timeout),
            )
        except requests.Timeout as exc:
            raise OllamaError(
                f"Ollama did not answer within {self.generate_timeout:.0f} seconds."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code} for /api/generate"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaError("Ollama returned invalid JSON for /api/generate") from exc
        text = data.get("response") if isinstance(data, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise OllamaError("Ollama returned an empty answer.")
        return text.strip()


__all__ = [
    "DEFAULT_BASE_URL",
    "PREFERRED_MODELS",
    "OllamaClient",
    "OllamaError",
]
