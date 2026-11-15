"""Pydantic contract for the extraction pipeline.
Contrato de Pydantic del pipeline: define qué tiene que devolver el modelo
y valida cada campo antes de que el resultado llegue a la app.
"""

from enum import Enum

from pydantic import BaseModel, Field, field_validator


# Allowed criticality levels. The model can only answer one of these three values.
# Niveles de criticidad permitidos. El modelo solo puede responder uno de estos tres valores.
class Criticality(str, Enum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


# Structured output of the pipeline: technologies, criticality and a short technical summary.
# Salida estructurada del pipeline: tecnologías, criticidad y un resumen técnico corto.
#
# Las reglas (lista no vacía, resumen con contenido) están en validadores y no en
# Field(min_length=...), así el JSON Schema que se envía al proveedor queda simple y
# lo aceptan tanto OpenAI como Anthropic. La validación ocurre igual, del lado de Python.
class TechnicalExtraction(BaseModel):
    tecnologias: list[str] = Field(
        description="Technologies, frameworks, databases or services mentioned in the text"
    )
    nivel_de_criticidad: Criticality = Field(
        description="Impact of the described situation: baja, media or alta"
    )
    resumen_tecnico: str = Field(
        description="One or two sentences summarizing the technical situation"
    )

    # Clean the list (strip spaces, drop empties and duplicates) and require at least one item.
    # Limpia la lista (espacios, vacíos y duplicados) y exige al menos una tecnología.
    @field_validator("tecnologias")
    @classmethod
    def check_tecnologias(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for tech in value:
            tech = tech.strip()
            if tech and tech.lower() not in (t.lower() for t in cleaned):
                cleaned.append(tech)
        if not cleaned:
            raise ValueError("tecnologias must contain at least one technology")
        return cleaned

    # The summary must have real content, not an empty string or a single word.
    # El resumen tiene que tener contenido real, no un string vacío o una sola palabra.
    @field_validator("resumen_tecnico")
    @classmethod
    def check_resumen(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 10:
            raise ValueError("resumen_tecnico is too short (min 10 characters)")
        return value
