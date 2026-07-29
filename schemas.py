"""
schemas.py

Define las estructuras de datos validadas con Pydantic que usan todos los
clientes del proyecto. Definir esto primero evita el clasico "error de
diccionarios anidados" (pasar dicts sueltos entre funciones sin saber
que claves tienen) y da validacion automatica de tipos y rangos.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Role(str, Enum):
    """Roles validos dentro de una conversacion de chat."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """Un unico mensaje dentro de una conversacion."""

    role: Role
    content: str = Field(..., min_length=1, description="Contenido del mensaje, no puede estar vacio")

    @field_validator("content")
    @classmethod
    def content_no_vacio(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("El contenido del mensaje no puede ser solo espacios en blanco")
        return v


class ModelConfig(BaseModel):
    """
    Configuracion de la llamada al modelo. Pydantic valida aca los rangos
    tipicos que, si se pasan mal, generan errores confusos del lado de la API
    (por ejemplo, mandar temperature=5.0 a OpenAI tira un 400 poco claro).
    """

    provider: Literal["openai", "anthropic"]
    model: str = Field(..., description='Ej: "gpt-4o-mini" o "claude-sonnet-4-5"')
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0, le=8192)
    stream: bool = False


class ModelResponse(BaseModel):
    """Respuesta normalizada, independiente del proveedor que la genero."""

    provider: str
    model: str
    content: str
    finish_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class ErrorResponse(BaseModel):
    """
    Estructura devuelta cuando algo falla (rate limit, red, API key invalida).
    En vez de dejar que la excepcion original suba y rompa el loop principal,
    la normalizamos aca para que quien consuma el cliente siempre reciba
    un objeto predecible.
    """

    provider: str
    error_type: str
    message: str
    retryable: bool = False
