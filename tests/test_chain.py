"""Tests de la cadena con un modelo falso: sin API keys y sin red."""

import re

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from chain import (
    ExtractionError,
    InvalidOutputError,
    build_chain,
    build_model,
    check_output,
    process_text,
)
from schemas import TechnicalExtraction

VALID = TechnicalExtraction(
    tecnologias=["FastAPI", "Redis", "PostgreSQL"],
    nivel_de_criticidad="alta",
    resumen_tecnico="API con caché en Redis y persistencia en PostgreSQL.",
)


def answer(parsed=None, parsing_error=None, finish_reason="stop") -> dict:
    """Imita lo que devuelve with_structured_output(include_raw=True)."""
    raw = AIMessage(content="", response_metadata={"finish_reason": finish_reason})
    return {"raw": raw, "parsed": parsed, "parsing_error": parsing_error}


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "https://example.test"))


def length_error() -> openai.LengthFinishReasonError:
    """Lo que lanza el SDK de OpenAI con json_schema si la respuesta se corta."""
    completion = ChatCompletion(
        id="x", choices=[], created=0, model="gpt-test", object="chat.completion"
    )
    return openai.LengthFinishReasonError(completion=completion)


class FakeModel:
    """Modelo falso: cada llamada devuelve la siguiente respuesta preparada."""

    def __init__(self, answers: list) -> None:
        self.answers = answers
        self.prompts = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def with_structured_output(self, schema, include_raw=False, **kwargs):
        def respond(prompt):
            result = self.answers[min(self.calls, len(self.answers) - 1)]
            self.prompts.append(prompt)
            if isinstance(result, Exception):
                raise result
            return result

        return RunnableLambda(respond)


# --- check_output ---------------------------------------------------------


def test_check_output_returns_parsed_object():
    assert check_output(answer(parsed=VALID)) == VALID


def test_check_output_detects_truncated_openai_response():
    with pytest.raises(InvalidOutputError, match="truncated"):
        check_output(answer(parsed=VALID, finish_reason="length"))


def test_check_output_detects_truncated_anthropic_response():
    raw = AIMessage(content="", response_metadata={"stop_reason": "max_tokens"})
    with pytest.raises(InvalidOutputError, match="truncated"):
        check_output({"raw": raw, "parsed": None, "parsing_error": None})


def test_check_output_detects_parsing_error():
    with pytest.raises(InvalidOutputError, match="Invalid output"):
        check_output(answer(parsing_error=ValueError("bad JSON")))


def test_check_output_detects_missing_output():
    with pytest.raises(InvalidOutputError, match="no structured output"):
        check_output(answer(parsed=None))


# --- cadena y reintentos --------------------------------------------------


async def test_chain_returns_validated_object():
    chain = build_chain(FakeModel([answer(parsed=VALID)]), backoff=False)
    assert await chain.ainvoke({"text": "FastAPI timeout"}) == VALID


async def test_chain_retries_invalid_output_with_feedback():
    model = FakeModel([answer(parsing_error=ValueError("bad JSON")), answer(parsed=VALID)])
    chain = build_chain(model, backoff=False)

    result = await chain.ainvoke({"text": "FastAPI timeout"})

    assert result == VALID
    assert model.calls == 2
    assert "rejected" not in model.prompts[0].to_string()
    assert "rejected: Invalid output: bad JSON" in model.prompts[1].to_string()


async def test_chain_retries_truncation_raised_by_openai_sdk():
    model = FakeModel([length_error(), answer(parsed=VALID)])
    chain = build_chain(model, backoff=False)

    assert await chain.ainvoke({"text": "FastAPI timeout"}) == VALID
    assert model.calls == 2
    assert "rejected: Response truncated" in model.prompts[1].to_string()


async def test_process_text_wraps_truncation_raised_by_openai_sdk():
    chain = build_chain(FakeModel([length_error()]), max_attempts=2, backoff=False)
    with pytest.raises(ExtractionError, match="truncated"):
        await process_text("FastAPI timeout", chain)


async def test_chain_gives_up_after_max_attempts():
    model = FakeModel([answer(parsed=VALID, finish_reason="length")])
    chain = build_chain(model, max_attempts=3, backoff=False)

    with pytest.raises(InvalidOutputError):
        await chain.ainvoke({"text": "FastAPI timeout"})
    assert model.calls == 3


async def test_chain_retries_transient_errors_with_same_prompt():
    model = FakeModel([connection_error(), answer(parsed=VALID)])
    chain = build_chain(model, backoff=False)

    assert await chain.ainvoke({"text": "FastAPI timeout"}) == VALID
    assert model.calls == 2
    assert model.prompts[0] == model.prompts[1]


async def test_chain_logs_duration_of_every_attempt(caplog):
    caplog.set_level("INFO", logger="pipeline")
    model = FakeModel([connection_error(), answer(parsed=None), answer(parsed=VALID)])

    await build_chain(model, backoff=False).ainvoke({"text": "FastAPI timeout"})

    durations = [m for m in caplog.messages if re.fullmatch(r"Model call took \d+\.\d{2}s", m)]
    assert len(durations) == model.calls == 3


async def test_chain_does_not_retry_permanent_errors():
    model = FakeModel([PermissionError("invalid API key")])
    chain = build_chain(model, backoff=False)

    with pytest.raises(PermissionError):
        await chain.ainvoke({"text": "FastAPI timeout"})
    assert model.calls == 1


# --- process_text ---------------------------------------------------------


async def test_process_text_wraps_invalid_output():
    chain = build_chain(FakeModel([answer(parsed=None)]), max_attempts=2, backoff=False)
    with pytest.raises(ExtractionError):
        await process_text("FastAPI timeout", chain)


async def test_process_text_wraps_provider_errors():
    chain = build_chain(FakeModel([connection_error()]), max_attempts=2, backoff=False)
    with pytest.raises(ExtractionError):
        await process_text("FastAPI timeout", chain)


async def test_process_text_does_not_hide_bugs():
    chain = build_chain(FakeModel([KeyError("bug")]), backoff=False)
    with pytest.raises(KeyError):
        await process_text("FastAPI timeout", chain)


async def test_process_text_rejects_empty_text():
    with pytest.raises(ValueError):
        await process_text("   ", build_chain(FakeModel([answer(parsed=VALID)])))


# --- build_model ----------------------------------------------------------


def test_build_model_sets_timeout(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("LLM_TIMEOUT", "15")

    assert build_model("openai").request_timeout == 15


# --- esquema --------------------------------------------------------------


def test_schema_cleans_technologies():
    data = TechnicalExtraction(
        tecnologias=[" Redis ", "redis", "", "FastAPI"],
        nivel_de_criticidad="media",
        resumen_tecnico="Latencia alta en el caché de Redis.",
    )
    assert data.tecnologias == ["Redis", "FastAPI"]


def test_schema_rejects_empty_technologies():
    with pytest.raises(ValidationError):
        TechnicalExtraction(
            tecnologias=[], nivel_de_criticidad="baja", resumen_tecnico="Sin tecnologías claras."
        )


def test_schema_rejects_unknown_criticality():
    with pytest.raises(ValidationError):
        TechnicalExtraction(
            tecnologias=["Redis"], nivel_de_criticidad="urgente", resumen_tecnico="Redis caído."
        )


def test_schema_rejects_short_summary():
    with pytest.raises(ValidationError):
        TechnicalExtraction(
            tecnologias=["Redis"], nivel_de_criticidad="alta", resumen_tecnico="caído"
        )
