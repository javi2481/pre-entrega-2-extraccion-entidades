"""LCEL pipeline: prompt | model.with_structured_output(Schema), with retries.
Pipeline LCEL: prompt | model.with_structured_output(Schema), con reintentos.

Flujo:
    texto -> ChatPromptTemplate -> modelo con salida estructurada
          -> check_output (finish_reason + validación) -> TechnicalExtraction
Si el JSON viene mal formado, incompleto o cortado, check_output lanza
InvalidOutputError y .with_retry() vuelve a llamar al modelo.
"""

import logging
import os

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI

from schemas import TechnicalExtraction

logger = logging.getLogger("pipeline")

PROVIDERS = ("openai", "anthropic")

# Values that mean "the model ran out of tokens and the answer was cut".
# Valores que indican "el modelo se quedó sin tokens y la respuesta se cortó".
TRUNCATED_REASONS = {"length", "max_tokens"}  # OpenAI: finish_reason, Anthropic: stop_reason


# Raised when the model answer is truncated, malformed or does not match the schema.
# Se lanza cuando la respuesta del modelo está cortada, mal formada o no cumple el esquema.
class InvalidOutputError(Exception):
    pass


# Raised by process_text() when every attempt failed.
# La lanza process_text() cuando fallaron todos los intentos.
class ExtractionError(Exception):
    pass


# Errors worth retrying: bad output from the model, rate limits and network problems.
# Un 401 (API key inválida) no se reintenta: volver a probar no lo soluciona.
RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    InvalidOutputError,
    openai.RateLimitError,
    openai.APIConnectionError,  # incluye los timeouts
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
)

# --- Prompt ---------------------------------------------------------------
# Template modular: {format_instructions} se completa una sola vez con .partial()
# y {text} en cada llamada. Nada de f-strings: LangChain maneja las variables.

FORMAT_INSTRUCTIONS = """\
- tecnologias: list every technology, framework, language, database, cloud service \
or tool mentioned. Use their official names (e.g. "PostgreSQL", not "postgres"). \
Never return an empty list; if the text is vague, infer the most likely technology.
- nivel_de_criticidad: "alta" if there is an outage, data loss, security issue or \
production errors; "media" if there is degraded performance or a risk that needs \
attention soon; "baja" for descriptions, questions or minor issues.
- resumen_tecnico: one or two sentences in Spanish describing the technical situation."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior software engineer who extracts technical entities "
            "from raw text such as error logs or architecture descriptions.\n\n"
            "Follow these rules for each field:\n{format_instructions}",
        ),
        ("human", "Analyze this text:\n\n{text}"),
    ]
).partial(format_instructions=FORMAT_INSTRUCTIONS)


# --- Model ----------------------------------------------------------------


# Build the chat model from the environment (.env), same idea as from_env() in Module 1.
# Arma el modelo de chat a partir del .env, misma idea que from_env() del Módulo 1.
def build_model(provider: str | None = None) -> BaseChatModel:
    provider = provider or os.getenv("LLM_PROVIDER", "openai")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Use: {', '.join(PROVIDERS)}")

    prefix = provider.upper()  # OPENAI_... o ANTHROPIC_...
    api_key = os.getenv(f"{prefix}_API_KEY")
    model = os.getenv(f"{prefix}_MODEL")
    if not api_key or not model:
        raise ValueError(f"Set {prefix}_API_KEY and {prefix}_MODEL in the .env file")

    params = {
        "model": model,
        "api_key": api_key,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", 1024)),
        "max_retries": 0,  # los reintentos los hace .with_retry(), no el SDK
    }
    base_url = os.getenv(f"{prefix}_BASE_URL")
    if base_url:
        params["base_url"] = base_url
        if provider == "openai":
            # ChatOpenAI envía "max_completion_tokens" (nombre nuevo de OpenAI), pero
            # varios proveedores compatibles (ej. DeepSeek) solo entienden "max_tokens"
            # y sin esto ignoran el límite en silencio.
            params["extra_body"] = {"max_tokens": params["max_tokens"]}
    temperature = os.getenv("LLM_TEMPERATURE")
    if temperature:  # sin definir = no se envía (los modelos actuales no la usan)
        params["temperature"] = float(temperature)

    if provider == "anthropic":
        return ChatAnthropic(**params)
    return ChatOpenAI(**params)


# --- Validation step ------------------------------------------------------


# Check the raw answer before using it: detect truncation and parsing errors.
# Revisa la respuesta cruda antes de usarla: detecta cortes y errores de parseo.
#
# Con include_raw=True, with_structured_output() NO lanza excepción si el parseo
# falla: la deja en "parsing_error". Por eso la lanzamos acá; si no, .with_retry()
# nunca se enteraría del error.
def check_output(result: dict) -> TechnicalExtraction:
    metadata = result["raw"].response_metadata
    reason = metadata.get("finish_reason") or metadata.get("stop_reason")

    # 1) ¿La respuesta se cortó por falta de tokens? Entonces el objeto está incompleto.
    if reason in TRUNCATED_REASONS:
        logger.warning("Validation failed: response truncated (finish_reason=%s)", reason)
        raise InvalidOutputError(f"Response truncated (finish_reason={reason})")

    # 2) ¿El JSON estaba mal formado o no cumplía el esquema de Pydantic?
    if result["parsing_error"] is not None:
        logger.warning("Validation failed: %s", result["parsing_error"])
        raise InvalidOutputError(f"Invalid output: {result['parsing_error']}")

    # 3) ¿El modelo no devolvió nada estructurado?
    if result["parsed"] is None:
        logger.warning("Validation failed: model returned no structured output")
        raise InvalidOutputError("Model returned no structured output")

    logger.info("Validation OK (finish_reason=%s)", reason)
    return result["parsed"]


# Log every call to the model, so retries are visible in the output.
# Registra cada llamada al modelo, así los reintentos se ven en la salida.
def log_attempt(prompt_value):
    logger.info("Calling model...")
    return prompt_value


# --- Chain ----------------------------------------------------------------


# Compose the LCEL chain: prompt | (log | structured model | check).with_retry().
# Arma la cadena LCEL: prompt | (log | modelo estructurado | check).with_retry().
def build_chain(
    model: BaseChatModel,
    max_attempts: int = 3,
    backoff: bool = True,
    method: str | None = None,
) -> Runnable:
    # method=None usa el default del proveedor. Algunos compatibles con OpenAI
    # (ej. DeepSeek) no soportan "json_schema" y necesitan "function_calling".
    extra = {"method": method} if method else {}
    structured_model = model.with_structured_output(
        TechnicalExtraction, include_raw=True, **extra
    )

    # El retry envuelve al modelo Y a la validación: así reintenta tanto errores
    # de red como JSON mal formado. Si solo envolviera al modelo, un JSON roto
    # no se reintentaría nunca.
    validated = (
        RunnableLambda(log_attempt) | structured_model | RunnableLambda(check_output)
    ).with_retry(
        retry_if_exception_type=RETRYABLE_ERRORS,
        stop_after_attempt=max_attempts,
        wait_exponential_jitter=backoff,  # espera creciente entre intentos
    )
    return PROMPT | validated


# Build the chain from the .env (provider, model and number of retries).
# Arma la cadena a partir del .env (proveedor, modelo y cantidad de reintentos).
def build_chain_from_env(provider: str | None = None) -> Runnable:
    max_retries = int(os.getenv("LLM_MAX_RETRIES", 2))
    method = os.getenv("LLM_STRUCTURED_METHOD") or None
    return build_chain(build_model(provider), max_attempts=max_retries + 1, method=method)


# Run the pipeline on one text and return the validated object.
# Ejecuta el pipeline sobre un texto y devuelve el objeto validado.
async def process_text(text: str, chain: Runnable | None = None) -> TechnicalExtraction:
    if not text or not text.strip():
        raise ValueError("text must not be empty")

    chain = chain or build_chain_from_env()
    logger.info("Processing text (%d chars)", len(text))
    try:
        result = await chain.ainvoke({"text": text})
    except Exception as e:
        logger.error("Extraction failed after retries: %s: %s", type(e).__name__, e)
        raise ExtractionError(str(e)) from e

    logger.info(
        "Extraction OK: %d technologies, criticality=%s",
        len(result.tecnologias),
        result.nivel_de_criticidad.value,
    )
    return result
