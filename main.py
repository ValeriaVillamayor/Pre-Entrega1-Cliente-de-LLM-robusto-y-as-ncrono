"""
main.py

Script de prueba: carga variables de entorno, arma un AsyncLLMManager
segun PROVIDER (openai o anthropic) y hace una pregunta corta primero
en modo normal, despues en modo streaming.

Uso:
    PROVIDER=openai python3 main.py
    PROVIDER=anthropic python3 main.py
"""

import asyncio
import os

from dotenv import load_dotenv

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig, ModelResponse, ErrorResponse, Role

load_dotenv()  # lee el archivo .env


async def main():
    provider = os.environ.get("PROVIDER", "openai")

    if provider == "openai":
        model_name = "gpt-4o-mini"
    else:
        model_name = "claude-sonnet-4-5"

    config = ModelConfig(provider=provider, model=model_name, temperature=0.7, max_tokens=300)
    manager = AsyncLLMManager(config)

    pregunta = [ChatMessage(role=Role.USER, content="Que es la entropia?")]

    # --- Modo normal ---
    print(f"\n=== Modo normal ({provider}) ===")
    resultado = await manager.generate(pregunta)
    if isinstance(resultado, ModelResponse):
        print(resultado.content)
    elif isinstance(resultado, ErrorResponse):
        print(f"[Error controlado] {resultado.error_type}: {resultado.message}")

    # --- Modo streaming ---
    print(f"\n=== Modo streaming ({provider}) ===")
    async for fragmento in manager.stream(pregunta):
        print(fragmento, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
