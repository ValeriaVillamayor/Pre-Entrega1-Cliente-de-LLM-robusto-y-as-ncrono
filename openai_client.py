"""
openai_client.py

Implementacion concreta para OpenAI usando el SDK asincrono oficial
(AsyncOpenAI). Traduce nuestros schemas (ChatMessage/ModelConfig) al
formato que espera la API, y normaliza la respuesta a ModelResponse.
"""

from __future__ import annotations

from typing import AsyncGenerator, List, Union

from openai import AsyncOpenAI, APIError, APITimeoutError, RateLimitError

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig, ModelResponse, ErrorResponse


class OpenAIClient(BaseLLMClient):
    def __init__(self, config: ModelConfig, api_key: str):
        super().__init__(config)
        # AsyncOpenAI es la version no bloqueante del SDK: cada metodo
        # devuelve una corrutina que hay que await-ear.
        self._client = AsyncOpenAI(api_key=api_key)

    def _to_openai_format(self, messages: List[ChatMessage]) -> list[dict]:
        return [{"role": m.role.value, "content": m.content} for m in messages]

    async def generate(self, messages: List[ChatMessage]) -> Union[ModelResponse, ErrorResponse]:
        try:
            # OJO: siempre `await`. Usar la version sincrona del SDK aca
            # (client.chat.completions.create sin await, con OpenAI() en
            # vez de AsyncOpenAI()) bloquearia todo el event loop mientras
            # el modelo "piensa" -- el error clasico de nivel intermedio.
            response = await self._client.chat.completions.create(
                model=self.config.model,
                messages=self._to_openai_format(messages),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            choice = response.choices[0]
            return ModelResponse(
                provider="openai",
                model=self.config.model,
                content=choice.message.content or "",
                finish_reason=choice.finish_reason,
                input_tokens=response.usage.prompt_tokens if response.usage else None,
                output_tokens=response.usage.completion_tokens if response.usage else None,
            )
        except RateLimitError as e:
            return ErrorResponse(
                provider="openai", error_type="rate_limit", message=str(e), retryable=True
            )
        except APITimeoutError as e:
            return ErrorResponse(
                provider="openai", error_type="timeout", message=str(e), retryable=True
            )
        except APIError as e:
            # Cubre API key invalida, errores 4xx/5xx genericos, etc.
            return ErrorResponse(
                provider="openai", error_type="api_error", message=str(e), retryable=False
            )

    async def stream(self, messages: List[ChatMessage]) -> AsyncGenerator[str, None]:
        try:
            stream = await self._client.chat.completions.create(
                model=self.config.model,
                messages=self._to_openai_format(messages),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=True,
            )
            # async for recorre el stream sin bloquear el loop: cada chunk
            # llega apenas el servidor lo emite (Server-Sent Events por debajo).
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except (RateLimitError, APITimeoutError, APIError) as e:
            yield f"[ERROR openai: {e}]"
