"""Ejecuta el pipeline sobre un texto claro y sobre uno ambiguo.

Uso:
    python main.py              # proveedor de LLM_PROVIDER en el .env
    python main.py anthropic    # proveedor desde la línea de comandos
"""

import asyncio
import logging
import sys

from dotenv import load_dotenv

from chain import ExtractionError, build_chain_from_env, process_text

SAMPLES = {
    "Log de error (texto claro)": (
        "2024-05-12 14:03:22 ERROR uvicorn: FastAPI worker timeout on /orders. "
        "redis.exceptions.ConnectionError: Too many connections. "
        "psycopg2.OperationalError: FATAL: remaining connection slots are reserved "
        "for PostgreSQL superuser. 37% of requests returning 503."
    ),
    "Prueba de estrés (texto ambiguo)": (
        "Desde ayer la app anda medio lenta, a veces. Puede ser la base o el cache, "
        "no sé. El de infra dijo algo de los contenedores."
    ),
}


async def main() -> int:
    """Arma la cadena una sola vez y procesa cada ejemplo.

    Devuelve el código de salida: 0 si todo funcionó, 1 si algo falló.
    """
    load_dotenv()
    provider = sys.argv[1] if len(sys.argv) > 1 else None

    try:
        chain = build_chain_from_env(provider)
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 1

    exit_code = 0

    for title, text in SAMPLES.items():
        print(f"\n=== {title} ===")
        try:
            result = await process_text(text, chain)
            print(result.model_dump_json(indent=2))
        except ExtractionError as e:
            print(f"[error] {e}")
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # muestra los acentos en la consola de Windows
    logging.basicConfig(
        stream=sys.stdout,  # logs y resultados en el mismo canal, en orden
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in ("httpx", "httpx2"):  # oculta el log de cada request HTTP
        logging.getLogger(name).setLevel(logging.WARNING)
    sys.exit(asyncio.run(main()))
