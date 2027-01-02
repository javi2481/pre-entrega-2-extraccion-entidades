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

Salida real de `python main.py openai` (objeto `TechnicalExtraction` validado):

```text
INFO    pipeline: Processing text (256 chars)
INFO    pipeline: Calling model...
INFO    pipeline: Model call took 1.43s
INFO    pipeline: Validation OK (finish_reason=tool_calls)
INFO    pipeline: Extraction OK: 5 technologies, criticality=alta
```

```json
{
  "tecnologias": ["FastAPI", "Uvicorn", "Redis", "PostgreSQL", "psycopg2"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "El worker de FastAPI bajo Uvicorn agota el tiempo de espera en /orders mientras Redis rechaza conexiones por exceso de las mismas y PostgreSQL no tiene slots de conexión disponibles (reservados para superusuario). El 37% de las peticiones devuelven 503, lo que indica una caída parcial del servicio en producción."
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
| `LLM_TIMEOUT` | Segundos máximos por llamada al modelo (por defecto 60) |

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
    A[/"Texto crudo<br/>log o arquitectura"/] --> B["ChatPromptTemplate<br/>{text} + {field_rules} + {feedback}"]
    subgraph RETRY["with_retry(): errores transitorios"]
        C["model.with_structured_output<br/>(TechnicalExtraction, include_raw=True)"]
    end
    B --> C
    C --> D{"check_output<br/>¿cortada? ¿JSON inválido?"}
    D -->|"OK"| E(["TechnicalExtraction<br/>validado"])
    D -->|"InvalidOutputError<br/>+ error en {feedback}"| B
```

La cadena, en `chain.py`:

```python
call_model = RunnableLambda(timed_call).with_retry(  # llama a structured_model y mide el tiempo
    retry_if_exception_type=TRANSIENT_ERRORS, stop_after_attempt=max_attempts
)
attempt = PROMPT | call_model | RunnableLambda(check_output)
```

`attempt` se ejecuta dentro de un loop (`extract`). Si `check_output` rechaza la respuesta, el loop la vuelve a ejecutar con el error en `{feedback}`. Ese loop no se arma con `|` porque no es un flujo lineal: tiene que volver al principio con otra entrada.

### Las piezas

1. **Esquema (`schemas.py`).** `tecnologias` es una lista que se limpia (sin espacios, vacíos ni duplicados) y no puede quedar vacía. `nivel_de_criticidad` es un `Enum` (`baja`, `media`, `alta`). `resumen_tecnico` tiene que tener al menos 10 caracteres. Las reglas están en `field_validator` y no en `Field(min_length=...)`, para que el JSON Schema que se envía al proveedor sea simple y lo acepten OpenAI y Anthropic.
2. **Prompt.** `ChatPromptTemplate` con tres variables: `{field_rules}` (las reglas de cada campo, que se completan una vez con `.partial()`), `{text}` (el texto de cada llamada) y `{feedback}` (un `MessagesPlaceholder` opcional, vacío en el primer intento).
3. **Salida estructurada.** `with_structured_output()` usa Tool Calling o JSON Schema del proveedor para que el modelo responda con la forma de `TechnicalExtraction`.
4. **Validación (`check_output`).** Revisa la respuesta cruda **antes** de usarla:
   - `finish_reason == "length"` (OpenAI) o `stop_reason == "max_tokens"` (Anthropic): la respuesta se cortó por falta de tokens y el objeto está incompleto.
     Con `json_schema`, el SDK de OpenAI no devuelve la respuesta cortada: lanza `LengthFinishReasonError`. La cadena lo convierte en el mismo `InvalidOutputError`.
   - `parsing_error`: el JSON estaba mal formado o no cumplía el esquema.
   - `parsed is None`: el modelo no devolvió nada estructurado.
5. **Reintentos.** Hay dos tipos, porque cada error necesita una respuesta distinta:
   - **Transitorios** (red, timeout, 429, 5xx): `.with_retry()` repite la misma llamada con espera exponencial. La respuesta no tenía nada de malo; el problema era la red o el proveedor.
   - **Salida inválida**: se vuelve a preguntar agregando el error al prompt. Repetir el mismo prompt suele dar el mismo error; con el feedback, el modelo sabe qué corregir.
6. **`process_text(text)`.** Ejecuta la cadena con `.ainvoke()` y registra cada paso con `logging`, incluido el tiempo de cada llamada al modelo (`Model call took ...`), también si falla. Las esperas entre reintentos no se cuentan. Si falla por un error esperable (salida inválida o un error de la API), lanza `ExtractionError`. Cualquier otro error (un bug, por ejemplo) se propaga tal cual para no ocultarlo.

### Por qué `check_output` lanza la excepción

Con `include_raw=True` (lo necesitamos para leer el `finish_reason`), `with_structured_output()` **no lanza excepción** cuando el parseo falla: guarda el error en la clave `parsing_error` y sigue. Sin una excepción, el reintento nunca se activaría. Por eso `check_output` convierte esos casos en `InvalidOutputError`.

## Manejo de errores

| Error | ¿Se reintenta? | Cómo |
|-------|----------------|------|
| Respuesta cortada (`finish_reason` = `length` / `max_tokens`) | Sí | Con el error en el prompt |
| JSON mal formado o que no cumple el esquema | Sí | Con el error en el prompt |
| Rate limit (429) | Sí | Mismo prompt, con espera |
| Sin conexión / timeout | Sí | Mismo prompt, con espera |
| Error del servidor (5xx, incluido el 529 "overloaded" de Anthropic) | Sí | Mismo prompt, con espera |
| API key inválida (401), request inválido (400) | No | Reintentar no lo soluciona |

Cada tipo tiene hasta `LLM_MAX_RETRIES + 1` intentos. Como los transitorios se reintentan dentro de cada intento de validación, en el peor caso (fallan los dos tipos) hay `(LLM_MAX_RETRIES + 1)²` llamadas: 9 con el valor por defecto.

Cada llamada tiene un límite de `LLM_TIMEOUT` segundos (60 por defecto); sin él, los SDKs esperan hasta 10 minutos. Los SDKs se crean con `max_retries=0` para que no reintenten por su cuenta además de la cadena.

### Ejemplo: qué pasa si no hay conexión

Salida real de `python main.py` apuntando a un servidor que no responde (`OPENAI_BASE_URL=http://127.0.0.1:1`, `LLM_MAX_RETRIES=1`):

```text
=== Log de error (texto claro) ===
18:20:07 INFO    pipeline: Processing text (256 chars)
18:20:07 INFO    pipeline: Calling model...
18:20:09 INFO    pipeline: Model call took 2.08s
18:20:11 INFO    pipeline: Calling model...
18:20:13 INFO    pipeline: Model call took 2.05s
18:20:13 ERROR   pipeline: Extraction failed: OpenAIConnectionError: Connection error.
[error] Connection error.
```

Se ven los dos intentos (`Calling model...`) y después el error controlado. El programa no se corta con un traceback.

### Ejemplo: probar la detección de respuestas cortadas

Con `LLM_MAX_TOKENS=20` el modelo no llega a terminar el JSON. Salida real:

```text
INFO    pipeline: Calling model...
INFO    pipeline: Model call took 1.29s
WARNING pipeline: Validation failed: Response truncated (finish_reason=length). Keep the answer shorter.
INFO    pipeline: Calling model...
INFO    pipeline: Model call took 1.39s
WARNING pipeline: Validation failed: Response truncated (finish_reason=length). Keep the answer shorter.
INFO    pipeline: Calling model...
INFO    pipeline: Model call took 0.92s
WARNING pipeline: Validation failed: Response truncated (finish_reason=length). Keep the answer shorter.
ERROR   pipeline: Extraction failed: InvalidOutputError: Response truncated (finish_reason=length). Keep the answer shorter.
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
- Un JSON roto seguido de una respuesta válida: la cadena se recupera en el segundo intento y ese intento lleva el error en el prompt.
- Un error de conexión: se reintenta con el mismo prompt.
- Un error que persiste: la cadena se rinde después de `max_attempts`.
- Que un error permanente no se reintente.
- Que `process_text` envuelva los errores esperables en `ExtractionError` y no oculte los bugs.
- Que se registre la duración de cada intento, incluidos los que fallan.
- Que `LLM_TIMEOUT` llegue al modelo.
- Las reglas del esquema (lista vacía, criticidad desconocida, resumen corto, limpieza de duplicados).
