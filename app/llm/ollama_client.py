from __future__ import annotations

import requests


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        """
        Uses Ollama /api/chat. Returns assistant 'content' string.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": temperature},
            "stream": False,
        }

        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()

        # Expected: data["message"]["content"]
        return data["message"]["content"]
