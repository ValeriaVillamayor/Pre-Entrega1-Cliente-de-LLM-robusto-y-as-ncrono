"""
base_client.py

Define la interfaz comun (BaseLLMClient) que deben implementar todos los
proveedores concretos. Esto garantiza la "intercambiabilidad": el codigo
que consume un cliente no necesita saber si por debajo hay un OpenAIClient
o un AnthropicClient, solo que ambos exponen los mismos metodos async.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncGenerator, List, Union

from schemas import ChatMessage, ModelConfig, ModelResponse, ErrorResponse


class BaseLLMClient(ABC):
    """
    Contrato que deben cumplir todos los clientes de proveedores.

    Cualquier subclase DEBE implementar:
      - generate(): una llamada normal (no streaming), async.
      - stream():   un generador asincrono que va emitiendo fragmentos
                    de texto a medida que llegan de la API.
    """

    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    async def generate(self, messages: List[ChatMessage]) -> Union[ModelResponse, ErrorResponse]:
        """Ejecuta una llamada completa (no streaming) y devuelve la respuesta normalizada."""
        raise NotImplementedError

    @abstractmethod
    def stream(self, messages: List[ChatMessage]) -> AsyncGenerator[str, None]:
        """
        Devuelve un generador asincrono que va entregando fragmentos de texto
        (tokens/chunks) conforme llegan del proveedor. Se consume con:

            async for chunk in client.stream(messages):
                print(chunk, end="", flush=True)
        """
        raise NotImplementedError
