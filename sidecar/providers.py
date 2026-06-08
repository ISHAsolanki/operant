"""Pluggable LLM provider backends (Module 5)."""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Callable

MODEL_LIMITS: dict[str, int] = {
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    "gpt-4o": 128_000,
    "llama3.1:8b": 128_000,
    "qwen2.5-coder:7b": 128_000,
}


class LLMProvider(ABC):
    """Abstract base for Anthropic, OpenAI, and Ollama backends."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    async def complete(self, messages: list[dict], system: str = "") -> str:
        ...

    @abstractmethod
    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        ...

    def estimate_tokens(self, text: str) -> int:
        return len(text) // 4

    @property
    @abstractmethod
    def model_context_limit(self) -> int:
        ...


def get_provider(config: dict) -> LLMProvider:
    """Factory: instantiate the right provider from config."""
    provider = config.get("provider", "anthropic")
    model = config.get("model", "")

    if provider == "anthropic":
        return AnthropicProvider(
            api_key=config["api_key"],
            model=model or "claude-sonnet-4-6",
        )
    if provider == "ollama":
        return OllamaProvider(
            model=model or "qwen2.5-coder:7b",
            base_url=config.get("base_url", "http://localhost:11434"),
        )
    if provider == "openai":
        return OpenAIProvider(
            api_key=config["api_key"],
            model=model or "gpt-4o",
            base_url=config.get("base_url", "https://api.openai.com/v1"),
        )
    raise ValueError(f"Unknown provider: {provider}")


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6"):
        self.api_key = api_key
        self.model = model
        self._client = None

    @property
    def model_name(self) -> str:
        return self.model

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=self.api_key)
        return self._client

    def _format_messages(self, messages: list[dict]) -> list[dict]:
        formatted = []
        for msg in messages:
            role = msg.get("role", "user")
            if role not in ("user", "assistant"):
                role = "user"
            formatted.append({"role": role, "content": msg.get("content", "")})
        return formatted

    async def _with_retry(self, coro_factory):
        import anthropic

        retries = 3
        delay = 1.0
        for attempt in range(retries):
            try:
                return await coro_factory()
            except anthropic.AuthenticationError as exc:
                raise ValueError("Invalid Anthropic API key") from exc
            except anthropic.RateLimitError:
                if attempt == retries - 1:
                    raise
                await asyncio.sleep(delay)
                delay *= 2
        return ""

    async def complete(self, messages: list[dict], system: str = "") -> str:
        import anthropic

        client = self._get_client()

        async def _call():
            response = await client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system or anthropic.NOT_GIVEN,
                messages=self._format_messages(messages),
            )
            return response.content[0].text

        return await self._with_retry(_call)

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        import anthropic

        client = self._get_client()
        accumulated = ""

        async def _call():
            nonlocal accumulated
            async with client.messages.stream(
                model=self.model,
                max_tokens=4096,
                system=system or anthropic.NOT_GIVEN,
                messages=self._format_messages(messages),
            ) as stream:
                async for text in stream.text_stream:
                    accumulated += text
                    if on_token:
                        on_token(text)
            return accumulated

        return await self._with_retry(_call)

    async def count_tokens(self, messages: list[dict], system: str = "") -> int:
        """Use Anthropic token counting API when available."""
        import anthropic

        client = self._get_client()
        try:
            result = await client.messages.count_tokens(
                model=self.model,
                system=system or anthropic.NOT_GIVEN,
                messages=self._format_messages(messages),
            )
            return int(result.input_tokens)
        except Exception:
            total = len(system) // 4
            for msg in messages:
                total += len(str(msg.get("content", ""))) // 4
            return total

    @property
    def model_context_limit(self) -> int:
        return MODEL_LIMITS.get(self.model, 200_000)


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "qwen2.5-coder:7b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    @property
    def model_name(self) -> str:
        return self.model

    def _build_messages(self, messages: list[dict], system: str) -> list[dict]:
        built: list[dict] = []
        if system:
            built.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role", "user")
            if role not in ("user", "assistant", "system"):
                role = "user"
            built.append({"role": role, "content": msg.get("content", "")})
        return built

    async def _ensure_available(self) -> None:
        if not await self.check_available():
            raise RuntimeError(
                "Ollama is not running or model is not installed.\n"
                "1. Install Ollama: https://ollama.com\n"
                "2. Run: ollama serve\n"
                f"3. Pull model: ollama pull {self.model}"
            )

    async def complete(self, messages: list[dict], system: str = "") -> str:
        import httpx

        await self._ensure_available()
        payload = {
            "model": self.model,
            "messages": self._build_messages(messages, system),
            "stream": False,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        import httpx

        await self._ensure_available()
        payload = {
            "model": self.model,
            "messages": self._build_messages(messages, system),
            "stream": True,
        }
        accumulated = ""

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    token = data.get("message", {}).get("content", "")
                    if token:
                        accumulated += token
                        if on_token:
                            on_token(token)

        return accumulated

    async def check_available(self) -> bool:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                return any(
                    m == self.model
                    or m.startswith(f"{self.model}:")
                    or self.model in m
                    for m in models
                )
        except Exception:
            return False

    @property
    def model_context_limit(self) -> int:
        return MODEL_LIMITS.get(self.model, 128_000)


class OpenAIProvider(LLMProvider):
    """OpenAI-compatible provider (OpenAI, LM Studio, etc.)."""

    def __init__(self, api_key: str, model: str = "gpt-4o", base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = None

    @property
    def model_name(self) -> str:
        return self.model

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def complete(self, messages: list[dict], system: str = "") -> str:
        client = self._get_client()
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        response = await client.chat.completions.create(
            model=self.model,
            messages=msgs,
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        client = self._get_client()
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        accumulated = ""
        stream = await client.chat.completions.create(
            model=self.model,
            messages=msgs,
            max_tokens=4096,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                accumulated += delta
                if on_token:
                    on_token(delta)
        return accumulated

    @property
    def model_context_limit(self) -> int:
        return MODEL_LIMITS.get(self.model, 128_000)
