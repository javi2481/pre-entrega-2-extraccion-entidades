# Pipeline de Extracción de Entidades Técnicas

Pipeline con LangChain (LCEL) que recibe texto crudo, por ejemplo un log de error o una descripción de arquitectura, y devuelve un objeto **validado con Pydantic** con las tecnologías mencionadas, el nivel de criticidad y un resumen técnico. Funciona con **OpenAI** y con **Anthropic**: el proveedor se elige desde el `.env`, igual que en el Módulo 1.

## Cómo ejecutarlo

Requiere **Python 3.12** o superior.

```bash
# 1. Crear y activar el entorno virtual
py -3.12 -m venv .venv             # Windows
.venv\Scripts\activate
# python3.12 -m venv .venv         # macOS / Linux
# source .venv/bin/activate

# 2. Instalar las dependencias
pip install -r requirements.txt

# 3. Crear el .env a partir del ejemplo y completar las API keys
cp .env.example .env

# 4. Ejecutar el script de prueba
python main.py                     # usa el proveedor de LLM_PROVIDER
python main.py anthropic           # elige el proveedor desde la línea de comandos
```

`main.py` procesa dos textos: un **log de error claro** y un **texto ambiguo** (la prueba de estrés), y muestra el resultado de cada uno en JSON.

## Ejemplo de salida

Entrada:

```text
2024-05-12 14:03:22 ERROR uvicorn: FastAPI worker timeout on /orders.
redis.exceptions.ConnectionError: Too many connections.
psycopg2.OperationalError: FATAL: remaining connection slots are reserved
for PostgreSQL superuser. 37% of requests returning 503.
```

Salida real con `deepseek-chat` (objeto `TechnicalExtraction` validado):

```text
INFO    pipeline: Processing text (256 chars)
INFO    pipeline: Calling model...
INFO    pipeline: Validation OK (finish_reason=tool_calls)
INFO    pipeline: Extraction OK: 5 technologies, criticality=alta
```

```json
{
  "tecnologias": ["FastAPI", "uvicorn", "Redis", "PostgreSQL", "psycopg2"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "El worker de FastAPI (uvicorn) sufre un timeout en el endpoint /orders debido al agotamiento del pool de conexiones en Redis y PostgreSQL. Como consecuencia, el 37% de las peticiones devuelven errores 503."
}
```

El texto exacto de `resumen_tecnico` cambia según el modelo y la ejecución.

## Usarlo con DeepSeek (u otro proveedor compatible con OpenAI)

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
LLM_STRUCTURED_METHOD=function_calling
```

- `LLM_STRUCTURED_METHOD=function_calling` es necesario porque DeepSeek no soporta `response_format` de tipo `json_schema` (el default de `ChatOpenAI`). Sin esta línea responde `400 - This response_format type is unavailable now`. Ese error no se reintenta, porque es permanente.
- Con un `OPENAI_BASE_URL` definido, el límite de tokens se manda también como `max_tokens`: `ChatOpenAI` envía `max_completion_tokens`, que DeepSeek ignora sin avisar.

## Variables de entorno

| Variable | Descripción |
|----------|-------------|
| `LLM_PROVIDER` | `openai` o `anthropic` (por defecto `openai`) |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Key y modelo de OpenAI |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | Key y modelo de Anthropic |
| `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` | Opcional: otro endpoint compatible |
| `LLM_STRUCTURED_METHOD` | Opcional: `function_calling` para proveedores sin soporte de `json_schema` (ej. DeepSeek) |
| `LLM_TEMPERATURE` | Opcional. Sin definir, no se envía |
| `LLM_MAX_TOKENS` | Tokens máximos de la respuesta (por defecto 1024) |
| `LLM_MAX_RETRIES` | Reintentos (por defecto 2, o sea 3 intentos en total) |

Solo son obligatorias la key y el modelo del proveedor que se use.

## Estructura

```
schemas.py           Contrato Pydantic: TechnicalExtraction y el enum Criticality
chain.py             Modelo, ChatPromptTemplate, cadena LCEL, reintentos y process_text()
main.py              Mini-script de prueba asíncrono
tests/test_chain.py  Tests con un modelo falso (sin API keys)
```

## Cómo funciona

```mermaid
flowchart LR
    A[/"Texto crudo<br/>log o arquitectura"/] --> B["ChatPromptTemplate<br/>{text} + {format_instructions}"]
    subgraph RETRY["with_retry(): hasta LLM_MAX_RETRIES + 1 intentos"]
        C["model.with_structured_output<br/>(TechnicalExtraction, include_raw=True)"] --> D{"check_output<br/>¿cortada? ¿JSON inválido?"}
    end
    B --> C
    D -->|"OK"| E(["TechnicalExtraction<br/>validado"])
    D -->|"InvalidOutputError"| C
```

La cadena, en `chain.py`:

```python
structured_model = model.with_structured_output(TechnicalExtraction, include_raw=True)

validated = (
    RunnableLambda(log_attempt) | structured_model | RunnableLambda(check_output)
).with_retry(retry_if_exception_type=RETRYABLE_ERRORS, stop_after_attempt=max_attempts)

chain = PROMPT | validated
```

### Las piezas

1. **Esquema (`schemas.py`).** `tecnologias` es una lista que se limpia (sin espacios, vacíos ni duplicados) y no puede quedar vacía. `nivel_de_criticidad` es un `Enum` (`baja`, `media`, `alta`). `resumen_tecnico` tiene que tener al menos 10 caracteres. Las reglas están en `field_validator` y no en `Field(min_length=...)`, para que el JSON Schema que se envía al proveedor sea simple y lo acepten OpenAI y Anthropic.
2. **Prompt.** `ChatPromptTemplate` con dos variables: `{format_instructions}` (las reglas de cada campo, que se completan una vez con `.partial()`) y `{text}` (el texto de cada llamada). No hay f-strings: LangChain maneja las variables.
3. **Salida estructurada.** `with_structured_output()` usa Tool Calling o JSON Schema del proveedor para que el modelo responda con la forma de `TechnicalExtraction`.
4. **Validación (`check_output`).** Revisa la respuesta cruda **antes** de usarla:
   - `finish_reason == "length"` (OpenAI) o `stop_reason == "max_tokens"` (Anthropic): la respuesta se cortó por falta de tokens y el objeto está incompleto.
   - `parsing_error`: el JSON estaba mal formado o no cumplía el esquema.
   - `parsed is None`: el modelo no devolvió nada estructurado.
5. **Reintentos.** `.with_retry()` envuelve al modelo **y** a la validación, así reintenta tanto los errores de red como un JSON roto.
6. **`process_text(text)`.** Ejecuta la cadena con `.ainvoke()`, registra cada paso con `logging` y, si fallan todos los intentos, lanza `ExtractionError`.

### Por qué `check_output` lanza la excepción

Con `include_raw=True` (lo necesitamos para leer el `finish_reason`), `with_structured_output()` **no lanza excepción** cuando el parseo falla: guarda el error en la clave `parsing_error` y sigue. Sin una excepción, `.with_retry()` nunca se activaría. Por eso `check_output` convierte esos casos en `InvalidOutputError`.

## Manejo de errores

| Error | ¿Se reintenta? |
|-------|----------------|
| Respuesta cortada (`finish_reason` = `length` / `max_tokens`) | Sí |
| JSON mal formado o que no cumple el esquema | Sí |
| Rate limit (429) | Sí |
| Sin conexión / timeout | Sí |
| API key inválida (401) u otro error de la API | No: reintentar no lo soluciona |

Entre intentos hay una espera exponencial con jitter (la de `with_retry`). Los SDKs se crean con `max_retries=0` para que no reintenten por su cuenta además de la cadena.

### Ejemplo: qué pasa si no hay conexión

Salida real de `python main.py` apuntando a un servidor que no responde (`OPENAI_BASE_URL=http://127.0.0.1:1`, `LLM_MAX_RETRIES=1`):

```text
=== Log de error (texto claro) ===
10:47:38 INFO    pipeline: Processing text (256 chars)
10:47:38 INFO    pipeline: Calling model...
10:47:41 INFO    pipeline: Calling model...
10:47:43 ERROR   pipeline: Extraction failed after retries: OpenAIConnectionError: Connection error.
[error] Connection error.
```

Se ven los dos intentos (`Calling model...`) y después el error controlado. El programa no se corta con un traceback.

### Ejemplo: probar la detección de respuestas cortadas

Con `LLM_MAX_TOKENS=20` el modelo no llega a terminar el JSON. Salida real con DeepSeek:

```text
INFO    pipeline: Calling model...
WARNING pipeline: Validation failed: response truncated (finish_reason=length)
INFO    pipeline: Calling model...
WARNING pipeline: Validation failed: response truncated (finish_reason=length)
INFO    pipeline: Calling model...
WARNING pipeline: Validation failed: response truncated (finish_reason=length)
ERROR   pipeline: Extraction failed after retries: InvalidOutputError: Response truncated (finish_reason=length)
```

El objeto incompleto nunca llega a la app: se detecta, se reintenta y, si sigue cortado, termina en un error controlado.

## Prueba de estrés: texto ambiguo

El segundo ejemplo de `main.py` es vago a propósito: *"anda medio lenta... puede ser la base o el cache"*. Pueden pasar dos cosas:

- **El modelo se recupera:** infiere tecnologías genéricas y una criticidad `media`. El prompt le pide no devolver nunca una lista vacía. Salida real con DeepSeek:

  ```json
  {
    "tecnologias": ["contenedores", "base de datos", "caché"],
    "nivel_de_criticidad": "media",
    "resumen_tecnico": "El usuario reporta una degradación intermitente del rendimiento de la aplicación desde el día anterior, con posibles causas en la base de datos, la capa de caché o los contenedores según infraestructura. La información es vaga, por lo que se requiere diagnóstico para acotar el origen del problema."
  }
  ```

- **El validador lo rechaza:** si devuelve `tecnologias: []`, el `field_validator` lanza un error, `check_output` lo convierte en `InvalidOutputError` y la cadena reintenta. En los logs se ve `Validation failed: ...` seguido de un nuevo `Calling model...`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Los tests usan un modelo falso, no necesitan API keys y cubren:

- La detección de respuestas cortadas (OpenAI y Anthropic), JSON inválido y salida vacía.
- Un JSON roto seguido de una respuesta válida: la cadena se recupera en el segundo intento.
- Un error que persiste: la cadena se rinde después de `max_attempts`.
- Que un error permanente no se reintente.
- Las reglas del esquema (lista vacía, criticidad desconocida, resumen corto, limpieza de duplicados).
