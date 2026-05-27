"""
app_langgraph.py — Interfaz web del sistema RAG con LangGraph
=============================================================
Puerto 5002.

Endpoints:
  GET  /                      -> interfaz de chat (index.html)
  GET  /estado                -> SSE: progreso en tiempo real
  POST /chat                  -> pregunta -> respuesta RAG via grafo LangGraph
  POST /aprendizaje/iniciar   -> descarga y transcribe episodios YouTube
  POST /aprendizaje/recurso   -> genera recurso (tarjetas/resumen/test) por tipo
  POST /aprendizaje/chat      -> interpreta peticion en lenguaje natural
"""

import sys
import os
import queue

LANGGRAPH_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR      = os.path.dirname(LANGGRAPH_DIR)
CLASICO_DIR   = os.path.join(BASE_DIR, "agentes_clasico")

sys.path.append(LANGGRAPH_DIR)
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "RAG"))
sys.path.append(CLASICO_DIR)

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from rag_config import TOP_K
from grafo import grafo
import nodos as _nodos_mod   # para inyectar _cola_usuario antes de cada peticion
import notebooks_manager
from agentes.orquestador_aprendizaje import AgenteOrquestadorAprendizaje
from agentes.interpretador_recurso   import AgenteInterpretadorRecurso

TEMPLATE_DIR = os.path.join(LANGGRAPH_DIR, "templates")
app = Flask(__name__, template_folder=TEMPLATE_DIR)

# Cola compartida para enviar mensajes de progreso via SSE.
# Los nodos del grafo escriben en ella a traves del callback de streaming.
_cola_progreso: queue.Queue = queue.Queue()

print("Inicializando agentes de aprendizaje...")
orquestador_aprendizaje = AgenteOrquestadorAprendizaje()
interpretador_recurso   = AgenteInterpretadorRecurso()
print("Sistema LangGraph listo. Abre http://localhost:5002\n")


def _ejecutar_grafo(
    pregunta: str,
    intencion: str = "",
    tipo_recurso: str = "",
    instrucciones_recurso: str = "",
    notebook_id: str = "",
    vectorstore_path_notebook: str = "",
    tema_cuaderno: str = "",
) -> dict:
    """
    Ejecuta el grafo LangGraph completo e inyecta la cola SSE.
    Devuelve el estado final.

    Si intencion/tipo_recurso vienen informados (llamada desde /aprendizaje/recurso),
    nodo_analizar_intencion los preserva sin llamar al LLM clasificador.
    """
    while not _cola_progreso.empty():
        try:
            _cola_progreso.get_nowait()
        except queue.Empty:
            break

    _nodos_mod._cola_usuario = _cola_progreso

    estado_inicial = {
        "notebook_id":               notebook_id,
        "vectorstore_path_notebook": vectorstore_path_notebook,
        "tema_cuaderno":             tema_cuaderno,
        "pregunta":                  pregunta,
        "intencion":                 intencion,
        "tipo_recurso":              tipo_recurso,
        "instrucciones_recurso":     instrucciones_recurso,
        "contenido_recurso":         [],
        "chunks":                    [],
        "respuesta":                 "",
        "puntuacion":                0,
        "es_valida":                 False,
        "motivo_validacion":         "",
        "fuentes":                   [],
        "num_reintentos":            0,
        "k_actual":                  TOP_K,
        "url_incorporar":            [],
        "busqueda_automatica":       False,
        "tematica_nueva":            "",
        "query_youtube":             "",
        "logs":                      [],
    }

    resultado    = None
    logs_impresos = 0
    for estado_actual in grafo.stream(estado_inicial, stream_mode="values"):
        resultado     = estado_actual
        logs_actuales = estado_actual.get("logs", [])
        for log in logs_actuales[logs_impresos:]:
            print(f"[grafo] {log}")
        logs_impresos = len(logs_actuales)

    return resultado if resultado is not None else estado_inicial


# ─── SSE de progreso ──────────────────────────────────────────────────────────

@app.route("/estado")
def estado():
    """
    Stream SSE que emite los logs del grafo mientras se ejecuta.
    El cliente cierra la conexion al recibir [FIN].
    """
    def generar():
        while True:
            try:
                msg = _cola_progreso.get(timeout=600)
                if msg is None or msg == "[FIN]":
                    yield "data: [FIN]\n\n"
                    break
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield ": keepalive\n\n"

    return Response(
        stream_with_context(generar()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Interfaz web ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "Cuerpo JSON invalido"}), 400

    pregunta = datos.get("pregunta", "").strip()
    if not pregunta:
        return jsonify({"error": "Pregunta vacia"}), 400

    try:
        resultado = _ejecutar_grafo(pregunta)
    except Exception as e:
        _cola_progreso.put("[FIN]")
        return jsonify({"error": str(e)}), 500
    finally:
        _cola_progreso.put("[FIN]")

    return jsonify({
        "respuesta":           resultado["respuesta"],
        "fuentes":             resultado["fuentes"],
        "tematicas":           [resultado["tematica_nueva"]] if resultado["tematica_nueva"] else ["general"],
        "puntuacion":          resultado["puntuacion"],
        "num_chunks":          len(resultado["chunks"]),
        "busqueda_automatica": resultado["busqueda_automatica"],
        "tematica_nueva":      resultado["tematica_nueva"],
        "intencion":           resultado["intencion"],
        "num_reintentos":      resultado["num_reintentos"],
        "logs":                resultado["logs"],
    })


# ─── Modo aprendizaje ─────────────────────────────────────────────────────────

@app.route("/aprendizaje/iniciar", methods=["POST"])
def aprendizaje_iniciar():
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "Cuerpo JSON invalido"}), 400

    tema = datos.get("tema", "").strip()
    if not tema:
        return jsonify({"error": "Tema vacio"}), 400

    while not _cola_progreso.empty():
        try:
            _cola_progreso.get_nowait()
        except queue.Empty:
            break

    def callback(msg):
        _cola_progreso.put(msg)

    try:
        resultado = orquestador_aprendizaje.preparar_tema(tema, callback=callback)
        _cola_progreso.put(None)
        return jsonify(resultado)
    except Exception as e:
        _cola_progreso.put(None)
        return jsonify({"error": str(e)}), 500


@app.route("/aprendizaje/recurso", methods=["POST"])
def aprendizaje_recurso():
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "Cuerpo JSON invalido"}), 400

    tema          = datos.get("tema", "").strip()
    tipo          = datos.get("tipo", "").strip()
    instrucciones = datos.get("instrucciones", "").strip()

    if not tema or not tipo:
        return jsonify({"error": "Faltan campos: tema, tipo"}), 400

    try:
        resultado = _ejecutar_grafo(
            pregunta=tema,
            intencion="aprendizaje",
            tipo_recurso=tipo,
            instrucciones_recurso=instrucciones,
        )
        contenido = resultado["respuesta"] if tipo == "resumen" else resultado["contenido_recurso"]
        return jsonify({"tipo": tipo, "contenido": contenido})
    except Exception as e:
        _cola_progreso.put("[FIN]")
        return jsonify({"error": str(e)}), 500
    finally:
        _cola_progreso.put("[FIN]")


@app.route("/aprendizaje/chat", methods=["POST"])
def aprendizaje_chat():
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "json_invalido", "mensaje": "Cuerpo JSON invalido."}), 400

    mensaje = datos.get("mensaje", "").strip()
    tema    = datos.get("tema",    "").strip()

    if not mensaje or not tema:
        return jsonify({"error": "faltan_campos", "mensaje": "Faltan campos: mensaje, tema."}), 400

    interpretacion = interpretador_recurso.interpretar(mensaje)

    if interpretacion["tipo"] == "desconocido":
        # Pregunta conceptual: pipeline informativo completo via grafo
        try:
            resultado = _ejecutar_grafo(mensaje)
            return jsonify({
                "tipo":                "texto",
                "contenido":           resultado["respuesta"],
                "fuentes":             resultado["fuentes"],
                "busqueda_automatica": resultado["busqueda_automatica"],
            })
        except Exception as e:
            return jsonify({"error": "error_generacion", "mensaje": str(e)}), 500
        finally:
            _cola_progreso.put("[FIN]")

    # Recurso de aprendizaje concreto: pipeline aprendizaje via grafo
    try:
        resultado = _ejecutar_grafo(
            pregunta=tema,
            intencion="aprendizaje",
            tipo_recurso=interpretacion["tipo"],
            instrucciones_recurso=interpretacion["instrucciones"],
        )
        tipo      = interpretacion["tipo"]
        contenido = resultado["respuesta"] if tipo == "resumen" else resultado["contenido_recurso"]
        return jsonify({"tipo": tipo, "contenido": contenido})
    except Exception as e:
        return jsonify({"error": "error_generacion", "mensaje": str(e)}), 500
    finally:
        _cola_progreso.put("[FIN]")


# ─── API de cuadernos ─────────────────────────────────────────────────────────

@app.route("/api/notebooks", methods=["GET"])
def api_notebooks_list():
    return jsonify(notebooks_manager.listar())


@app.route("/api/notebooks", methods=["POST"])
def api_notebooks_crear():
    datos  = request.get_json() or {}
    nombre = datos.get("nombre", "").strip()
    if not nombre:
        return jsonify({"error": "Nombre vacio"}), 400
    nb = notebooks_manager.crear(nombre)
    return jsonify(nb), 201


@app.route("/api/notebooks/<nid>", methods=["DELETE"])
def api_notebooks_eliminar(nid):
    ok = notebooks_manager.eliminar(nid)
    if not ok:
        return jsonify({"error": "Cuaderno no encontrado"}), 404
    return jsonify({"ok": True})


@app.route("/api/notebooks/<nid>/messages", methods=["GET"])
def api_notebooks_mensajes(nid):
    nb = notebooks_manager.obtener(nid)
    if not nb:
        return jsonify({"error": "Cuaderno no encontrado"}), 404
    return jsonify(notebooks_manager.get_messages(nid))


@app.route("/api/notebooks/<nid>/chat", methods=["POST"])
def api_notebooks_chat(nid):
    nb = notebooks_manager.obtener(nid)
    if not nb:
        return jsonify({"error": "Cuaderno no encontrado"}), 404

    datos             = request.get_json() or {}
    pregunta          = datos.get("pregunta", "").strip()
    forzar_incorporar = datos.get("forzar_incorporar", False)
    if not pregunta:
        return jsonify({"error": "Pregunta vacia"}), 400

    notebooks_manager.add_message(nid, "user", pregunta, "texto")

    vs_path = notebooks_manager.vectorstore_path(nid)

    try:
        resultado = _ejecutar_grafo(
            pregunta=pregunta,
            notebook_id=nid,
            vectorstore_path_notebook=vs_path,
            tema_cuaderno=nb["nombre"],
            intencion="incorporar" if forzar_incorporar else "",
        )
    except Exception as e:
        _cola_progreso.put("[FIN]")
        return jsonify({"error": str(e)}), 500
    finally:
        _cola_progreso.put("[FIN]")

    intencion    = resultado.get("intencion", "informacion")
    tipo_recurso = resultado.get("tipo_recurso", "")
    if intencion == "aprendizaje" and resultado.get("contenido_recurso"):
        tipo      = tipo_recurso or "tarjetas"
        contenido = resultado["contenido_recurso"]
    elif intencion == "aprendizaje" and tipo_recurso == "resumen":
        tipo      = "resumen"
        contenido = resultado["respuesta"]
    else:
        tipo      = "texto"
        contenido = resultado["respuesta"]

    notebooks_manager.add_message(nid, "assistant", contenido, tipo)

    return jsonify({
        "tipo":                tipo,
        "contenido":           contenido,
        "fuentes":             resultado.get("fuentes", []),
        "busqueda_automatica": resultado.get("busqueda_automatica", False),
        "solicitar_descarga":  resultado.get("solicitar_descarga", False),
        "intencion":           intencion,
        "num_reintentos":      resultado.get("num_reintentos", 0),
        "logs":                resultado.get("logs", []),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False, threaded=True)
