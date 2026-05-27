"""
main.py — Punto de entrada del sistema multi-agente de podcasts
===============================================================
Interfaz de línea de comandos para interactuar con el sistema.

Uso:
  python agentes_clasico/interfaz/main.py
  python agentes_clasico/interfaz/main.py --pregunta "..."
  python agentes_clasico/interfaz/main.py --verbose
"""

import argparse
import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))


class _SilenciadorLogs:
    """Redirige stdout a /dev/null para ocultar los logs de los agentes."""
    def __init__(self): self._stdout = sys.stdout
    def __enter__(self): sys.stdout = open(os.devnull, "w")
    def __exit__(self, *_):
        sys.stdout.close()
        sys.stdout = self._stdout


def mostrar_resultado(resultado: dict, verbose: bool = False):
    """Formatea y muestra el resultado del Orquestador al usuario."""
    print("\n" + "─" * 60)
    print(resultado["respuesta"])

    if resultado["fuentes"]:
        print("\nFuentes consultadas:")
        for f in resultado["fuentes"]:
            print(f"  · {f['episodio']} — {f['podcast']} [{f['tematica']}]")

    if verbose:
        print(f"\n[info] Temáticas detectadas : {resultado['tematicas']}")
        print(f"[info] Chunks usados        : {resultado['num_chunks']}")
        print(f"[info] Reintentos           : {resultado['reintentos']}")
        print(f"[info] Puntuación validador : {resultado['puntuacion']}/5")

    print("─" * 60)


def modo_interactivo(orquestador, verbose: bool):
    """Bucle de conversación interactivo."""
    print("=" * 60)
    print("  Sistema RAG Multi-Agente — Podcasts")
    print("  Escribe tu pregunta o 'salir' para terminar.")
    print("=" * 60)

    while True:
        print()
        try:
            pregunta = input("Pregunta: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nHasta luego.")
            break

        if not pregunta:
            continue

        if pregunta.lower() in ["salir", "exit", "quit", "q"]:
            print("Hasta luego.")
            break

        try:
            if verbose:
                resultado = orquestador.procesar(pregunta)
            else:
                with _SilenciadorLogs():
                    resultado = orquestador.procesar(pregunta)

            mostrar_resultado(resultado, verbose)

        except Exception as e:
            print(f"\nError: {e}")
            print("Asegúrate de que Ollama está corriendo: ollama serve")


def modo_una_pregunta(orquestador, pregunta: str, verbose: bool):
    """Responde una sola pregunta y termina."""
    try:
        if verbose:
            resultado = orquestador.procesar(pregunta)
        else:
            with _SilenciadorLogs():
                resultado = orquestador.procesar(pregunta)

        mostrar_resultado(resultado, verbose)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sistema RAG Multi-Agente de Podcasts"
    )
    parser.add_argument(
        "--pregunta", "-p",
        type=str,
        default=None,
        help="Responde esta pregunta y termina (modo no interactivo)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Muestra los logs internos de los agentes",
    )
    args = parser.parse_args()

    from agentes.orquestador import AgenteOrquestador

    print("Inicializando sistema...")
    if not args.verbose:
        with _SilenciadorLogs():
            orquestador = AgenteOrquestador()
    else:
        orquestador = AgenteOrquestador()

    print("Sistema listo.\n")

    if args.pregunta:
        modo_una_pregunta(orquestador, args.pregunta, args.verbose)
    else:
        modo_interactivo(orquestador, args.verbose)
