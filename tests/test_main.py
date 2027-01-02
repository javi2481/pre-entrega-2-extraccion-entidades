"""Tests del código de salida del script, sin API keys y sin red."""

import pytest

import main as script
from chain import ExtractionError
from schemas import TechnicalExtraction

VALID = TechnicalExtraction(
    tecnologias=["Redis"], nivel_de_criticidad="alta", resumen_tecnico="Redis no acepta conexiones."
)


@pytest.mark.parametrize("fails, expected", [(False, 0), (True, 1)])
async def test_exit_code(monkeypatch, fails, expected):
    async def fake_process_text(text, chain):
        if fails:
            raise ExtractionError("401")
        return VALID

    monkeypatch.setattr("sys.argv", ["main.py"])
    monkeypatch.setattr(script, "build_chain_from_env", lambda provider: None)
    monkeypatch.setattr(script, "process_text", fake_process_text)
    assert await script.main() == expected


async def test_exit_code_on_configuration_error(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "gemini"])
    assert await script.main() == 1
