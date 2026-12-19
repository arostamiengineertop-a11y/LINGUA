from __future__ import annotations

import json
from typing import Any, Iterator
from urllib.parse import urlparse

import requests


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama service cannot be reached."""


class OllamaModelError(RuntimeError):
    """Raised when the requested model is not available in Ollama."""


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 180) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout = timeout
        # Ollama is a local service by default. Do not route localhost API traffic
        # through desktop HTTP proxies configured in the user's environment.
        self.session = requests.Session()
        self.session.trust_env = False
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise OllamaConnectionError("آدرس Ollama معتبر نیست. نمونه صحیح: http://localhost:11434")

    def list_models(self) -> list[str]:
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=8)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"امکان اتصال به {self.base_url} وجود ندارد. بررسی کن Ollama در حال اجرا باشد. ({exc})"
            ) from exc
        except ValueError as exc:
            raise OllamaConnectionError("پاسخ Ollama قابل خواندن نیست.") from exc
        return [item.get("name", "") for item in payload.get("models", []) if item.get("name")]

    def _check_model(self, model: str) -> None:
        available = self.list_models()
        if model not in available:
            raise OllamaModelError(f"مدل {model} در Ollama پیدا نشد.")

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.55,
        num_predict: int = 420,
    ) -> Iterator[str]:
        self._check_model(model)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "5m",
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "repeat_penalty": 1.08,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
        }
        try:
            with self.session.post(
                f"{self.base_url}/api/chat",
                json=body,
                stream=True,
                timeout=(10, self.timeout),
            ) as response:
                if response.status_code == 404:
                    raise OllamaModelError(f"مدل {model} در Ollama نصب نیست.")
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        packet = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if packet.get("error"):
                        message = str(packet["error"])
                        if "model" in message.lower() and "not found" in message.lower():
                            raise OllamaModelError(message)
                        raise OllamaConnectionError(message)
                    chunk = packet.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
        except requests.Timeout as exc:
            raise OllamaConnectionError("پاسخ مدل بیش از زمان مجاز طول کشید. مدل کوچک‌تر یا پاسخ کوتاه‌تری را امتحان کن.") from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError("ارتباط با سرویس Ollama قطع شد.") from exc
        except requests.HTTPError as exc:
            raise OllamaConnectionError(f"خطای HTTP از Ollama: {exc}") from exc
        except requests.RequestException as exc:
            raise OllamaConnectionError(f"خطا در ارتباط با Ollama: {exc}") from exc

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        num_predict: int = 750,
    ) -> str:
        self._check_model(model)
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "repeat_penalty": 1.08,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
        }
        try:
            response = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=(10, self.timeout))
            response.raise_for_status()
            data = response.json()
            return str(data.get("message", {}).get("content", "")).strip()
        except requests.Timeout as exc:
            raise OllamaConnectionError("ساخت گزارش بیشتر از زمان مجاز طول کشید.") from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError("ارتباط با سرویس Ollama قطع شد.") from exc
        except requests.HTTPError as exc:
            raise OllamaConnectionError(f"خطای HTTP از Ollama: {exc}") from exc
        except (requests.RequestException, ValueError) as exc:
            raise OllamaConnectionError(f"پاسخ Ollama قابل پردازش نیست: {exc}") from exc
