# Unified Async LLM Client

Cliente asincrono unificado para OpenAI y Anthropic, con interfaz
intercambiable, streaming y validacion de datos con Pydantic.

## Estructura del proyecto

- `schemas.py` — Modelos Pydantic: `ChatMessage`, `ModelConfig`, `ModelResponse`, `ErrorResponse`.
- `base_client.py` — Clase abstracta `BaseLLMClient` (contrato comun).
- `openai_client.py` — Implementacion para OpenAI (`AsyncOpenAI`).
- `anthropic_client.py` — Implementacion para Anthropic (`AsyncAnthropic`).
- `manager.py` — `AsyncLLMManager`: elige el proveedor segun configuracion.
- `main.py` — Script de prueba (modo normal + streaming).

## Instalacion

```bash
python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Variables de entorno

Copia `.env.example` a `.env` y completa tus API keys:

```bash
cp .env.example .env
```

| Variable | Descripcion |
|---|---|
| `PROVIDER` | `openai` o `anthropic` — que cliente usa `main.py` |
| `OPENAI_API_KEY` | Tu API key de OpenAI |
| `ANTHROPIC_API_KEY` | Tu API key de Anthropic |

## Como correr la prueba

```bash
PROVIDER=openai python3 main.py
PROVIDER=anthropic python3 main.py
```

Esto va a:
1. Preguntar "Que es la entropia?" en modo normal (espera la respuesta completa).
2. Repetir la misma pregunta en modo streaming (imprime token a token a medida que llegan).

## Manejo de errores

Si falla la API key, se agota la cuota, o hay un problema de red, el
cliente **no rompe el programa**: devuelve un `ErrorResponse` con
`error_type` y `message`, y un flag `retryable` que indica si tiene
sentido reintentar la llamada.
