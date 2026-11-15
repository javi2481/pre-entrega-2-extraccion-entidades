"""Contrato Pydantic de la salida del pipeline."""

from enum import Enum

from pydantic import BaseModel, Field, field_validator

MIN_SUMMARY_LENGTH = 10


class Criticality(str, Enum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class TechnicalExtraction(BaseModel):
    """Tecnologías, criticidad y un resumen técnico corto.

    Las reglas están en validadores y no en Field(min_length=...) para que el
    JSON Schema que se envía al proveedor sea simple y lo acepten OpenAI y Anthropic.
    """

    tecnologias: list[str] = Field(
        description="Technologies, frameworks, databases or services mentioned in the text"
    )
    nivel_de_criticidad: Criticality = Field(
        description="Impact of the described situation: baja, media or alta"
    )
    resumen_tecnico: str = Field(
        description="One or two sentences summarizing the technical situation"
    )

    @field_validator("tecnologias")
    @classmethod
    def clean_tecnologias(cls, value: list[str]) -> list[str]:
        """Quita espacios, vacíos y duplicados (sin distinguir mayúsculas); exige al menos una."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for tech in (t.strip() for t in value):
            if tech and tech.lower() not in seen:
                seen.add(tech.lower())
                cleaned.append(tech)

        if not cleaned:
            raise ValueError("tecnologias must contain at least one technology")
        return cleaned

    @field_validator("resumen_tecnico")
    @classmethod
    def check_resumen(cls, value: str) -> str:
        value = value.strip()
        if len(value) < MIN_SUMMARY_LENGTH:
            raise ValueError(
                f"resumen_tecnico is too short (min {MIN_SUMMARY_LENGTH} characters)"
            )
        return value
