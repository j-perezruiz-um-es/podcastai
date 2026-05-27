"""
interpretador_recurso.py — Agente interpretador de peticiones de aprendizaje
=============================================================================
Recibe el mensaje en lenguaje natural del usuario durante el modo aprendizaje
y detecta que tipo de recurso quiere generar y con que instrucciones.

Tipos reconocidos:
  tarjetas  — flashcards, fichas, tarjetas de estudio/memoria
  resumen   — resumen, sintesis, esquema
  test      — test, preguntas, examen, quiz, autoevaluacion

Devuelve:
  {tipo: "tarjetas"|"resumen"|"test"|"desconocido", instrucciones: str}

Incluye fallback por palabras clave si el LLM falla o devuelve JSON invalido.
"""

import sys
import os
import json
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))

from langchain_ollama import ChatOllama
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL

PROMPT = (
    "Eres un asistente que interpreta peticiones de recursos de aprendizaje.\n\n"
    "El usuario puede pedir uno de estos tres recursos:\n"
    "  tarjetas  — flashcards, fichas, tarjetas de memoria o de estudio\n"
    "  resumen   — resumen, sintesis, esquema, resumen estructurado\n"
    "  test      — tipo test, preguntas, examen, quiz, autoevaluacion, opcion multiple\n\n"
    "Analiza el mensaje y devuelve SOLO un JSON con estos dos campos:\n"
    '  "tipo":         "tarjetas" | "resumen" | "test" | "desconocido"\n'
    '  "instrucciones": string con detalles adicionales que haya dado el usuario '
    "(numero de preguntas, dificultad, enfoque, etc.). "
    "Cadena vacia si no hay instrucciones adicionales.\n\n"
    "Si el mensaje no pide claramente ninguno de los tres tipos, usa \"desconocido\".\n\n"
    'Mensaje del usuario: "{mensaje}"\n\nJSON:'
)


class AgenteInterpretadorRecurso:
    """
    Interpreta en lenguaje natural que recurso de aprendizaje quiere el usuario.
    Usa LLM temp=0 para maxima consistencia e incluye fallback por keywords.
    """

    def __init__(self):
        print("[InterpretadorRecurso] Inicializando LLM...")
        self._llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        print("[InterpretadorRecurso] Listo.")

    def interpretar(self, mensaje: str) -> dict:
        """
        Parametros:
          mensaje : texto libre del usuario

        Devuelve:
          {tipo: str, instrucciones: str}
        """
        prompt = PROMPT.format(mensaje=mensaje.replace('"', "'"))
        try:
            texto = self._llm.invoke(prompt).content.strip()
            texto_limpio = re.sub(r"```(?:json)?|```", "", texto).strip()
            datos = json.loads(texto_limpio)
            tipo = datos.get("tipo", "desconocido")
            if tipo not in ("tarjetas", "resumen", "test", "desconocido"):
                tipo = "desconocido"
            return {
                "tipo":         tipo,
                "instrucciones": str(datos.get("instrucciones", "")),
            }
        except Exception as e:
            print(f"[InterpretadorRecurso] Error LLM ({e}). Usando fallback keywords.")
            return self._fallback(mensaje)

    def _fallback(self, mensaje: str) -> dict:
        """Deteccion por palabras clave cuando el LLM falla."""
        msg = mensaje.lower()
        if any(p in msg for p in ("tarjeta", "flashcard", "ficha", "flash card")):
            return {"tipo": "tarjetas", "instrucciones": ""}
        if any(p in msg for p in ("resumen", "sintesis", "síntesis", "esquema", "sintetiza")):
            return {"tipo": "resumen", "instrucciones": ""}
        if any(p in msg for p in ("test", "pregunta", "examen", "quiz", "autoevalua", "evalua")):
            return {"tipo": "test", "instrucciones": ""}
        return {"tipo": "desconocido", "instrucciones": ""}


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    agente = AgenteInterpretadorRecurso()
    casos = [
        "hazme un resumen",
        "quiero unas tarjetas sobre los conceptos clave",
        "ponme un test de 5 preguntas difíciles",
        "genera unas flashcards sencillas",
        "quiero autoevaluarme con 10 preguntas",
        "hola buenas",
    ]
    for msg in casos:
        resultado = agente.interpretar(msg)
        print(f"  '{msg}' → {resultado}")
