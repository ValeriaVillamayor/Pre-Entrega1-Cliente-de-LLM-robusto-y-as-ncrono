"""
anthropic_client.py

Implementacion concreta para Anthropic usando el SDK asincrono oficial
(AsyncAnthropic). La API de mensajes de Anthropic separa el "system
prompt" de la lista de mensajes user/assistant, asi que aca hacemos esa
traduccion antes de llamar.
"""

from __future__ import annotations

from typing import AsyncGenerator, List, Union

from anthropic import AsyncAnthropic, APIError, APITimeoutError, RateLimitError

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig, ModelResponse, ErrorResponse, Role


class AnthropicClient(BaseLLMClient):
    def __init__(self, config: ModelConfig, api_key: str):
        super().__init__(config)
        self._client = AsyncAnthropic(api_key=api_key)

    def _split_system_and_messages(self, messages: List[ChatMessage]) -> tuple[str, list[dict]]:
        system_parts = [m.content for m in messages if m.role == Role.SYSTEM]
        chat_messages = [
            {"role": m.role.value, "content": m.content}
            for m in messages
            if m.role != Role.SYSTEM
        ]
        return "\n".join(system_parts), chat_messages

    async def generate(self, messages: List[ChatMessage]) -> Union[ModelResponse, ErrorResponse]:
        system, chat_messages = self._split_system_and_messages(messages)
        try:
            response = await self._client.messages.create(
                model=self.config.model,
                system=system or None,
                messages=chat_messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            text = "".join(block.text for block in response.content if block.type == "text")
            return ModelResponse(
                provider="anthropic",
                model=self.config.model,
                content=text,
                finish_reason=response.stop_reason,
                input_tokens=response.usage.input_tokens if response.usage else None,
                output_tokens=response.usage.output_tokens if response.usage else None,
            )
        except RateLimitError as e:
            return ErrorResponse(
                provider="anthropic", error_type="rate_limit", message=str(e), retryable=True
            )
        except APITimeoutError as e:
            return ErrorResponse(
                provider="anthropic", error_type="timeout", message=str(e), retryable=True
            )
        except APIError as e:
            return ErrorResponse(
                provider="anthropic", error_type="api_error", message=str(e), retryable=False
            )

    async def stream(self, messages: List[ChatMessage]) -> AsyncGenerator[str, None]:
        system, chat_messages = self._split_system_and_messages(messages)
        try:
            async with self._client.messages.stream(
                model=self.config.model,
                system=system or None,
                messages=chat_messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            ) as stream:
                # text_stream ya viene "aplanado" a texto puro por el SDK
                async for text in stream.text_stream:
                    yield text
        except (RateLimitError, APITimeoutError, APIError) as e:
            yield f"[ERROR anthropic: {e}]"
