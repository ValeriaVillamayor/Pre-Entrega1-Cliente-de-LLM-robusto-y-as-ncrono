"""
manager.py

AsyncLLMManager es la fachada unica que usa el resto de la aplicacion.
Decide, segun ModelConfig.provider, que cliente concreto instanciar,
sin que quien lo use tenga que importar OpenAIClient o AnthropicClient
directamente. Esto es lo que hace que cambiar de proveedor sea
literalmente cambiar una variable de entorno.
"""

from __future__ import annotations

import os
from typing import AsyncGenerator, List, Union

from base_client import BaseLLMClient
from openai_client import OpenAIClient
from anthropic_client import AnthropicClient
from schemas import ChatMessage, ModelConfig, ModelResponse, ErrorResponse


class AsyncLLMManager:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._client: BaseLLMClient = self._build_client(config)

    def _build_client(self, config: ModelConfig) -> BaseLLMClient:
        if config.provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Falta OPENAI_API_KEY en las variables de entorno")
            return OpenAIClient(config, api_key=api_key)

        elif config.provider == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("Falta ANTHROPIC_API_KEY en las variables de entorno")
            return AnthropicClient(config, api_key=api_key)

        raise ValueError(f"Proveedor no soportado: {config.provider}")

    async def generate(self, messages: List[ChatMessage]) -> Union[ModelResponse, ErrorResponse]:
        return await self._client.generate(messages)

    def stream(self, messages: List[ChatMessage]) -> AsyncGenerator[str, None]:
        return self._client.stream(messages)
