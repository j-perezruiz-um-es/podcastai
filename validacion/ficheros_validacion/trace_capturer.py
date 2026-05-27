"""
trace_capturer.py — Captura la traza del grafo via HTTP al servidor Flask
=========================================================================
Llama al endpoint /chat del servidor en ejecucion y extrae la traza de nodos
a partir del campo `logs` que devuelve el servidor.

El servidor debe estar corriendo antes de ejecutar la evaluacion:
    cd agentes_langgraph && python app_langgraph.py

Por defecto apunta a http://localhost:5002

Devuelve:
    {
        "nodos_activados": list[str],   # nodos en orden de ejecucion
        "respuesta":       str,          # texto de respuesta final
        "estado_final":    dict,         # campos relevantes del estado
    }
"""

import re
import requests

APP_URL = "http://localhost:5002"

# Patron que extrae el nombre del nodo del primer token de cada log
# Ejemplo: "[analizar_intencion] Intencion detectada: ..." → "analizar_intencion"
_LOG_NODO_RE = re.compile(r"^\[([a-z_]+)\]")


def _extraer_nodos_de_logs(logs: list[str]) -> list[str]:
    """
    Extrae los nombres de nodo en orden de aparicion en los logs.
    Elimina duplicados consecutivos (un nodo puede emitir varios logs).
    """
    nodos = []
    for log in logs:
        m = _LOG_NODO_RE.match(log)
        if m:
            nombre = m.group(1)
            if not nodos or nodos[-1] != nombre:
                nodos.append(nombre)
    return nodos


def capturar_traza(
    pregunta: str,
    intencion: str = "",
    tipo_recurso: str = "",
    instrucciones_recurso: str = "",
    notebook_id: str = "",
    tema_cuaderno: str = "",
    timeout: int = 300,
) -> dict:
    """
    Envia la pregunta al endpoint /chat del servidor y extrae la traza.

    Args:
        pregunta:             Texto de la pregunta del usuario.
        intencion:            Si se quiere forzar una intencion concreta.
        tipo_recurso:         "tarjetas" | "resumen" | "test" | ""
        instrucciones_recurso: Instrucciones adicionales para el test.
        notebook_id:          ID del cuaderno (vacio = modo global).
        tema_cuaderno:        Tema del cuaderno.
        timeout:              Segundos maximos de espera (descarga YouTube puede tardar).

    Returns:
        {
            "nodos_activados": list[str],
            "respuesta":       str,
            "estado_final":    dict,
        }
    """
    if notebook_id:
        url     = f"{APP_URL}/api/notebooks/{notebook_id}/chat"
        payload = {"pregunta": pregunta}
    else:
        url     = f"{APP_URL}/chat"
        payload = {"pregunta": pregunta}

    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"No se puede conectar al servidor en {APP_URL}. "
            "Asegurate de que app_langgraph.py esta en ejecucion."
        )

    datos = response.json()

    logs            = datos.get("logs", [])
    nodos_activados = _extraer_nodos_de_logs(logs)
    respuesta       = datos.get("respuesta", datos.get("contenido", ""))

    estado_final = {
        "intencion":           datos.get("intencion", intencion),
        "puntuacion":          datos.get("puntuacion", 0),
        "num_reintentos":      datos.get("num_reintentos", 0),
        "busqueda_automatica": datos.get("busqueda_automatica", False),
        "fuentes":             datos.get("fuentes", []),
        "tematica_nueva":      datos.get("tematica_nueva", ""),
        "logs":                logs,
    }

    return {
        "nodos_activados": nodos_activados,
        "respuesta":       str(respuesta) if not isinstance(respuesta, str) else respuesta,
        "estado_final":    estado_final,
    }


def verificar_servidor(url: str = APP_URL) -> bool:
    """Devuelve True si el servidor responde en la URL indicada."""
    try:
        r = requests.get(url, timeout=5)
        return r.status_code < 500
    except Exception:
        return False


# ─── Prueba rapida ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Verificando servidor en {APP_URL}...")
    if not verificar_servidor():
        print(f"ERROR: El servidor no esta disponible en {APP_URL}")
        print("Arranca app_langgraph.py y vuelve a intentarlo.")
        raise SystemExit(1)

    pregunta = "Hola, como estas?"
    print(f"Pregunta: {pregunta}")
    traza = capturar_traza(pregunta)

    print(f"\nNodos activados : {' -> '.join(traza['nodos_activados'])}")
    print(f"Respuesta       : {traza['respuesta'][:120]}")
    print(f"Intencion       : {traza['estado_final'].get('intencion', '?')}")
    print("\nOK")
