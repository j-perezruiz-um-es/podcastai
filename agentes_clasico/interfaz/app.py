"""
app.py — Interfaz web del sistema RAG multi-agente
===================================================
Servidor Flask que expone la interfaz de chat en http://localhost:5000

Uso:
  python agentes_clasico/interfaz/app.py
"""

import sys
import os
import queue
from flask import Flask, render_template, request, jsonify, Response, stream_with_context

# agentes_clasico/ al sys.path para poder importar el paquete agentes
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# RAG/ al sys.path para rag_config
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))

from agentes.orquestador import AgenteOrquestador
from agentes.orquestador_aprendizaje import AgenteOrquestadorAprendizaje
from agentes.interpretador_recurso import AgenteInterpretadorRecurso

app = Flask(__name__)

# Cola compartida para enviar mensajes de progreso al frontend via SSE.
cola_eventos = queue.Queue()

print("Inicializando orquestadores...")
orquestador              = AgenteOrquestador()
orquestador_aprendizaje  = AgenteOrquestadorAprendizaje()
interpretador_recurso    = AgenteInterpretadorRecurso()
print("Sistema listo. Abre http://localhost:5000\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/estado")
def estado():
    """
    Endpoint SSE que transmite mensajes de progreso al frontend en tiempo real.
    El cliente abre una conexion EventSource a este endpoint antes de enviar
    /chat, y la cierra cuando recibe la respuesta final.
    """
    def generar():
        while True:
            try:
                mensaje = cola_eventos.get(timeout=120)
                if mensaje is None:
                    yield "data: [FIN]\n\n"
                    break
                yield f"data: {mensaje}\n\n"
            except queue.Empty:
                yield ": keepalive\n\n"

    return Response(
        stream_with_context(generar()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/chat", methods=["POST"])
def chat():
    """
    Recibe la pregunta del usuario en JSON y devuelve la respuesta del sistema.
    Pasa cola_eventos al orquestador para notificar progreso via SSE.
    """
    datos = request.get_json()
    pregunta = datos.get("pregunta", "").strip()

    if not pregunta:
        return jsonify({"error": "Pregunta vacia"}), 400

    while not cola_eventos.empty():
        try:
            cola_eventos.get_nowait()
        except queue.Empty:
            break

    try:
        resultado = orquestador.procesar(pregunta, cola_eventos)
    except Exception as e:
        cola_eventos.put(None)
        return jsonify({"error": str(e)}), 500
    finally:
        cola_eventos.put(None)

    return jsonify({
        "respuesta":           resultado["respuesta"],
        "fuentes":             resultado["fuentes"],
        "tematicas":           resultado["tematicas"],
        "puntuacion":          resultado["puntuacion"],
        "num_chunks":          resultado["num_chunks"],
        "busqueda_automatica": resultado.get("busqueda_automatica", False),
        "tematica_nueva":      resultado.get("tematica_nueva", ""),
    })


# ─── Modo aprendizaje ──────────────────────────────────────────────────────────

@app.route("/aprendizaje/iniciar", methods=["POST"])
def aprendizaje_iniciar():
    """
    Descarga y transcribe hasta 3 episodios de YouTube sobre el tema dado.
    Envia progreso via SSE mientras se ejecuta (puede tardar varios minutos).
    """
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "Cuerpo JSON invalido"}), 400

    tema = datos.get("tema", "").strip()
    if not tema:
        return jsonify({"error": "Tema vacio"}), 400

    while not cola_eventos.empty():
        try:
            cola_eventos.get_nowait()
        except queue.Empty:
            break

    def callback(msg):
        cola_eventos.put(msg)

    try:
        resultado = orquestador_aprendizaje.preparar_tema(tema, callback=callback)
        cola_eventos.put(None)
        return jsonify(resultado)
    except Exception as e:
        cola_eventos.put(None)
        return jsonify({"error": str(e)}), 500


@app.route("/aprendizaje/recurso", methods=["POST"])
def aprendizaje_recurso():
    """
    Genera el recurso de aprendizaje solicitado usando el RAG.
    tipo: 'tarjetas' | 'resumen' | 'test'
    instrucciones: solo para tipo 'test', describe el test deseado.
    """
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "Cuerpo JSON invalido"}), 400

    tema          = datos.get("tema", "").strip()
    tipo          = datos.get("tipo", "").strip()
    instrucciones = datos.get("instrucciones", "").strip()

    if not tema or not tipo:
        return jsonify({"error": "Faltan campos: tema, tipo"}), 400

    try:
        resultado = orquestador_aprendizaje.generar_recurso(tema, tipo, instrucciones)
        return jsonify({"tipo": resultado["tipo"], "contenido": resultado["contenido"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/aprendizaje/chat", methods=["POST"])
def aprendizaje_chat():
    """
    Interpreta en lenguaje natural que recurso quiere el usuario y lo genera.
    Recibe: {mensaje, tema}
    Devuelve: {tipo, contenido} o {error, mensaje}
    """
    datos = request.get_json()
    if datos is None:
        return jsonify({"error": "json_invalido", "mensaje": "Cuerpo JSON invalido."}), 400

    mensaje = datos.get("mensaje", "").strip()
    tema    = datos.get("tema",    "").strip()

    if not mensaje or not tema:
        return jsonify({"error": "faltan_campos", "mensaje": "Faltan campos: mensaje, tema."}), 400

    interpretacion = interpretador_recurso.interpretar(mensaje)

    if interpretacion["tipo"] == "desconocido":
        # Pregunta conceptual sobre el tema: pipeline informativo completo
        # (recuperar → generar → validar → reintentos → búsqueda YouTube si falta)
        while not cola_eventos.empty():
            try:
                cola_eventos.get_nowait()
            except queue.Empty:
                break
        try:
            resultado = orquestador.procesar(mensaje, cola_eventos)
            return jsonify({
                "tipo":                "texto",
                "contenido":           resultado["respuesta"],
                "fuentes":             resultado["fuentes"],
                "busqueda_automatica": resultado.get("busqueda_automatica", False),
            })
        except Exception as e:
            return jsonify({"error": "error_generacion", "mensaje": str(e)}), 500
        finally:
            cola_eventos.put(None)

    try:
        resultado = orquestador_aprendizaje.generar_recurso(
            tema,
            interpretacion["tipo"],
            interpretacion["instrucciones"],
        )
        return jsonify({"tipo": resultado["tipo"], "contenido": resultado["contenido"]})
    except Exception as e:
        return jsonify({"error": "error_generacion", "mensaje": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
