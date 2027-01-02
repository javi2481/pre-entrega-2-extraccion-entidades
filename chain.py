"""Pipeline LCEL que convierte texto crudo en un TechnicalExtraction validado.

    texto -> prompt -> modelo estructurado -> check_output -> TechnicalExtraction

Hay dos tipos de reintento:
- Errores transitorios (red, rate limit, 5xx): se reintenta la misma llamada
  con espera exponencial, porque la respuesta no tuvo nada de malo.
- Salida inválida (cortada, JSON roto, no cumple el esquema): se vuelve a
  preguntar incluyendo el error, para que el modelo sepa qué corregir.
"""

import logging
import os
import time

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI

from schemas import TechnicalExtraction

logger = logging.getLogger("pipeline")

PROVIDERS = ("openai", "anthropic")

# OpenAI indica el corte con finish_reason="length"; Anthropic, con stop_reason="max_tokens".
TRUNCATED_REASONS = {"length", "max_tokens"}


class InvalidOutputError(Exception):
    """La respuesta del modelo está cortada, mal formada o no cumple el esquema."""


class ExtractionError(Exception):
    """Fallaron todos los intentos de extracción."""


# Solo errores temporales. Un 401 (API key inválida) o un 400 no se arreglan reintentando.
# Los timeouts heredan de APIConnectionError, y el OverloadedError (529) de Anthropic
# hereda de InternalServerError.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
)

# Errores esperables que process_text() convierte en ExtractionError. Cualquier otro
# (un bug en el código, por ejemplo) se propaga tal cual para no ocultarlo.
EXTRACTION_ERRORS: tuple[type[BaseException], ...] = (
    InvalidOutputError,
    openai.APIError,
    anthropic.APIError,
)

FIELD_RULES = """\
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
            "Follow these rules for each field:\n{field_rules}",
        ),
        ("human", "Analyze this text:\n\n{text}"),
        # Vacío en el primer intento; después lleva el error del intento anterior.
        MessagesPlaceholder("feedback", optional=True),
    ]
).partial(field_rules=FIELD_RULES)


def build_model(provider: str | None = None) -> BaseChatModel:
    """Crea el modelo de chat de `provider` a partir de las variables <PROVIDER>_*."""
    provider = provider or os.getenv("LLM_PROVIDER", "openai")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Use: {', '.join(PROVIDERS)}")

    prefix = provider.upper()
    api_key = os.getenv(f"{prefix}_API_KEY")
    model = os.getenv(f"{prefix}_MODEL")
    if not api_key or not model:
        raise ValueError(f"Set {prefix}_API_KEY and {prefix}_MODEL in the .env file")

    params = {
        "model": model,
        "api_key": api_key,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", 1024)),
        # Sin timeout, el SDK espera hasta 10 minutos por una llamada colgada.
        "timeout": float(os.getenv("LLM_TIMEOUT", 60)),
        "max_retries": 0,  # los reintentos los maneja la cadena, no el SDK
    }

    if temperature := os.getenv("LLM_TEMPERATURE"):
        params["temperature"] = float(temperature)

    if base_url := os.getenv(f"{prefix}_BASE_URL"):
        params["base_url"] = base_url
        if provider == "openai":
            # ChatOpenAI envía "max_completion_tokens"; las APIs compatibles como
            # DeepSeek solo leen "max_tokens" y, si no lo reciben, ignoran el límite.
            params["extra_body"] = {"max_tokens": params["max_tokens"]}

    model_class = ChatAnthropic if provider == "anthropic" else ChatOpenAI
    return model_class(**params)


def truncated_error(reason: str) -> InvalidOutputError:
    """Registra que la respuesta se cortó y devuelve el error que activa el reintento."""
    error = f"Response truncated (finish_reason={reason}). Keep the answer shorter."
    logger.warning("Validation failed: %s", error)
    return InvalidOutputError(error)


def check_output(result: dict) -> TechnicalExtraction:
    """Devuelve el objeto parseado o lanza InvalidOutputError.

    Con include_raw=True, los errores de parseo se devuelven en vez de lanzarse,
    así que hay que lanzarlos acá para que la cadena se entere.
    """
    metadata = result["raw"].response_metadata
    reason = metadata.get("finish_reason") or metadata.get("stop_reason")

    if reason in TRUNCATED_REASONS:
        raise truncated_error(reason)
    if result["parsing_error"] is not None:
        error = f"Invalid output: {result['parsing_error']}"
    elif result["parsed"] is None:
        error = "Model returned no structured output"
    else:
        logger.info("Validation OK (finish_reason=%s)", reason)
        return result["parsed"]

    logger.warning("Validation failed: %s", error)
    raise InvalidOutputError(error)


def feedback_for(error: InvalidOutputError) -> list[tuple[str, str]]:
    """Mensaje que se agrega al prompt para que el modelo corrija su respuesta."""
    return [
        (
            "human",
            f"Your previous answer was rejected: {error}\n"
            "Answer again, following the rules for each field.",
        )
    ]


def build_chain(
    model: BaseChatModel,
    max_attempts: int = 3,
    backoff: bool = True,
    method: str | None = None,
) -> Runnable:
    """Arma la cadena: hasta `max_attempts` intentos por cada tipo de error.

    `method` cambia la estrategia de salida estructurada; algunas APIs compatibles
    con OpenAI (ej. DeepSeek) necesitan "function_calling" en vez de "json_schema".
    """
    extra = {"method": method} if method else {}
    structured_model = model.with_structured_output(
        TechnicalExtraction, include_raw=True, **extra
    )

    async def timed_call(prompt_value) -> dict:
        """Llama al modelo y registra cuánto tardó el intento, aunque falle."""
        logger.info("Calling model...")
        start = time.perf_counter()
        try:
            return await structured_model.ainvoke(prompt_value)
        except openai.LengthFinishReasonError as e:
            # Con json_schema, el SDK de OpenAI lanza este error antes de check_output.
            raise truncated_error("length") from e
        finally:
            logger.info("Model call took %.2fs", time.perf_counter() - start)

    call_model = RunnableLambda(timed_call).with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS,
        stop_after_attempt=max_attempts,
        wait_exponential_jitter=backoff,
    )
    attempt = PROMPT | call_model | RunnableLambda(check_output)

    async def extract(inputs: dict) -> TechnicalExtraction:
        feedback = []
        for attempt_number in range(1, max_attempts + 1):
            try:
                return await attempt.ainvoke({**inputs, "feedback": feedback})
            except InvalidOutputError as error:
                if attempt_number == max_attempts:
                    raise
                feedback = feedback_for(error)

    return RunnableLambda(extract)


def build_chain_from_env(provider: str | None = None) -> Runnable:
    """Arma la cadena con el proveedor, los reintentos y el método definidos en el .env."""
    max_retries = int(os.getenv("LLM_MAX_RETRIES", 2))
    method = os.getenv("LLM_STRUCTURED_METHOD") or None
    return build_chain(build_model(provider), max_attempts=max_retries + 1, method=method)


async def process_text(text: str, chain: Runnable | None = None) -> TechnicalExtraction:
    """Ejecuta el pipeline sobre `text`; lanza ExtractionError si fallan todos los intentos."""
    if not text or not text.strip():
        raise ValueError("text must not be empty")

    chain = chain or build_chain_from_env()
    logger.info("Processing text (%d chars)", len(text))
    try:
        result = await chain.ainvoke({"text": text})
    except EXTRACTION_ERRORS as e:
        logger.error("Extraction failed: %s: %s", type(e).__name__, e)
        raise ExtractionError(str(e)) from e

    logger.info(
        "Extraction OK: %d technologies, criticality=%s",
        len(result.tecnologias),
        result.nivel_de_criticidad.value,
    )
    return result
