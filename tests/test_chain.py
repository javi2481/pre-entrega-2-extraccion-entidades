"""Chain tests with a fake model: no API keys and no network.
Tests de la cadena con un modelo falso: sin API keys y sin red.
"""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from chain import ExtractionError, InvalidOutputError, build_chain, check_output, process_text
from schemas import TechnicalExtraction

VALID = TechnicalExtraction(
    tecnologias=["FastAPI", "Redis", "PostgreSQL"],
    nivel_de_criticidad="alta",
    resumen_tecnico="API con caché en Redis y persistencia en PostgreSQL.",
)


# Build what with_structured_output(include_raw=True) returns: raw message + parsed + error.
# Arma lo que devuelve with_structured_output(include_raw=True): mensaje crudo + parseado + error.
def answer(parsed=None, parsing_error=None, finish_reason="stop") -> dict:
    raw = AIMessage(content="", response_metadata={"finish_reason": finish_reason})
    return {"raw": raw, "parsed": parsed, "parsing_error": parsing_error}


# Fake chat model: each call returns the next prepared answer.
# Modelo falso: cada llamada devuelve la siguiente respuesta preparada.
class FakeModel:
    def __init__(self, answers: list[dict]) -> None:
        self.answers = answers
        self.calls = 0

    def with_structured_output(self, schema, include_raw=False):
        def respond(_prompt):
            result = self.answers[min(self.calls, len(self.answers) - 1)]
            self.calls += 1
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


# --- chain + retry --------------------------------------------------------


async def test_chain_returns_validated_object():
    chain = build_chain(FakeModel([answer(parsed=VALID)]), backoff=False)
    result = await chain.ainvoke({"text": "FastAPI timeout"})
    assert result == VALID


async def test_chain_retries_malformed_json_and_recovers():
    model = FakeModel([answer(parsing_error=ValueError("bad JSON")), answer(parsed=VALID)])
    chain = build_chain(model, max_attempts=3, backoff=False)

    result = await chain.ainvoke({"text": "FastAPI timeout"})

    assert result == VALID
    assert model.calls == 2  # falló una vez y el reintento funcionó


async def test_chain_gives_up_after_max_attempts():
    model = FakeModel([answer(parsed=VALID, finish_reason="length")])
    chain = build_chain(model, max_attempts=3, backoff=False)

    with pytest.raises(InvalidOutputError):
        await chain.ainvoke({"text": "FastAPI timeout"})
    assert model.calls == 3


async def test_chain_does_not_retry_permanent_errors():
    model = FakeModel([PermissionError("invalid API key")])
    chain = build_chain(model, max_attempts=3, backoff=False)

    with pytest.raises(PermissionError):
        await chain.ainvoke({"text": "FastAPI timeout"})
    assert model.calls == 1  # un error que no es temporal no se reintenta


# --- process_text ---------------------------------------------------------


async def test_process_text_wraps_final_error():
    chain = build_chain(FakeModel([answer(parsed=None)]), max_attempts=2, backoff=False)
    with pytest.raises(ExtractionError):
        await process_text("FastAPI timeout", chain)


async def test_process_text_rejects_empty_text():
    with pytest.raises(ValueError):
        await process_text("   ", build_chain(FakeModel([answer(parsed=VALID)])))


# --- schema ---------------------------------------------------------------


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
