"""
Agente Validador
================
Cuarto agente del pipeline. Evalúa si la respuesta generada por el
Agente Generador realmente responde la pregunta del usuario de forma
satisfactoria, o si es necesario reintentar con más contexto.

Este agente es clave para la calidad del sistema:
  - Si la respuesta es buena → el Orquestador la devuelve al usuario
  - Si la respuesta es pobre → el Orquestador puede reintentar con k mayor

Criterios de evaluación:
  - ¿La respuesta está relacionada con la pregunta?
  - ¿Hay suficiente información o el LLM admite que no sabe?
  - ¿La respuesta tiene una longitud razonable?

Ejemplo de uso:
  validador = AgenteValidador()
  evaluacion = validador.validar(
      pregunta="¿Qué es la mecánica cuántica?",
      respuesta="No encontré información relevante..."
  )
  # evaluacion -> {"es_valida": False, "motivo": "...", "puntuacion": 2}
"""

import sys
import os
import json
import re

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL


PUNTUACION_MINIMA = 3
LONGITUD_MINIMA = 100

FRASES_SIN_INFORMACION = [
    "no encontré información",
    "no tengo información",
    "no hay información",
    "no se menciona",
    "no se habla",
    "fuera de mi conocimiento",
    "no puedo responder",
]

PROMPT_VALIDACION = ChatPromptTemplate.from_template(
    """Eres un evaluador de calidad de respuestas. Tu tarea es juzgar si la
respuesta generada responde adecuadamente la pregunta del usuario.

Evalúa según estos criterios:
1. ¿La respuesta está relacionada con la pregunta? (relevancia)
2. ¿La respuesta aporta información concreta o es vaga/evasiva?
3. ¿La respuesta tiene suficiente contenido o es demasiado corta?

Devuelve SOLO un objeto JSON válido con este formato:
{{
  "puntuacion": <número entre 1 y 5>,
  "es_valida": <true o false>,
  "motivo": "<explicación breve de la puntuación>"
}}

Escala de puntuación:
  5 = Respuesta excelente, completa y relevante
  4 = Respuesta buena con información útil
  3 = Respuesta aceptable pero mejorable
  2 = Respuesta pobre, vaga o poco relevante
  1 = Respuesta inútil o no relacionada con la pregunta

Pregunta del usuario: {pregunta}

Respuesta generada: {respuesta}

Responde SOLO con el JSON:"""
)


class AgenteValidador:
    """
    Agente responsable de evaluar la calidad de la respuesta generada
    y decidir si es suficiente para el usuario o si hay que reintentar.
    """

    def __init__(self):
        self.llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        self.chain = PROMPT_VALIDACION | self.llm

    def validar(self, pregunta: str, respuesta: str) -> dict:
        """
        Evalúa la calidad de la respuesta.

        Parámetros:
          pregunta  : pregunta original del usuario
          respuesta : texto generado por el Agente Generador

        Devuelve un diccionario con:
          - es_valida  : bool — True si la respuesta es aceptable
          - puntuacion : int (1-5)
          - motivo     : explicación del resultado
        """
        print("[Validador] Evaluando calidad de la respuesta...")

        check_rapido = self._validacion_rapida(respuesta)
        if check_rapido is not None:
            return check_rapido

        try:
            resultado_llm = self.chain.invoke({
                "pregunta": pregunta,
                "respuesta": respuesta,
            })
            evaluacion = self._parsear_evaluacion(resultado_llm.content.strip())

        except Exception as e:
            print(f"[Validador] Error al evaluar con LLM: {e}")
            evaluacion = {
                "es_valida": True,
                "puntuacion": 3,
                "motivo": "No se pudo evaluar automáticamente, se asume válida.",
            }

        estado = "VALIDA" if evaluacion["es_valida"] else "INSUFICIENTE"
        print(f"[Validador] Respuesta {estado} "
              f"(puntuación: {evaluacion['puntuacion']}/5) — {evaluacion['motivo']}")

        return evaluacion

    def _validacion_rapida(self, respuesta: str) -> dict | None:
        if not respuesta or not respuesta.strip():
            return {
                "es_valida": False,
                "puntuacion": 1,
                "motivo": "La respuesta está vacía.",
            }

        if len(respuesta.strip()) < LONGITUD_MINIMA:
            return {
                "es_valida": False,
                "puntuacion": 2,
                "motivo": f"La respuesta es demasiado corta ({len(respuesta)} caracteres).",
            }

        respuesta_lower = respuesta.lower()
        for frase in FRASES_SIN_INFORMACION:
            if frase in respuesta_lower:
                return {
                    "es_valida": False,
                    "puntuacion": 1,
                    "motivo": f"El generador indicó falta de información: '{frase}'.",
                }

        return None

    def _parsear_evaluacion(self, texto: str) -> dict:
        texto_limpio = re.sub(r"```(?:json)?|```", "", texto).strip()

        try:
            datos = json.loads(texto_limpio)
            puntuacion = int(datos.get("puntuacion", 3))
            es_valida = datos.get("es_valida", puntuacion >= PUNTUACION_MINIMA)

            return {
                "es_valida": bool(es_valida),
                "puntuacion": puntuacion,
                "motivo": datos.get("motivo", ""),
            }

        except (json.JSONDecodeError, ValueError):
            print(f"[Validador] No se pudo parsear la evaluación: '{texto_limpio}'")
            return {
                "es_valida": True,
                "puntuacion": 3,
                "motivo": "Evaluación no parseable, se asume válida.",
            }


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    validador = AgenteValidador()

    casos_prueba = [
        {
            "pregunta": "¿Qué es la mecánica cuántica?",
            "respuesta": "No encontré información relevante en los podcasts para responder esta pregunta.",
        },
        {
            "pregunta": "¿Qué es la mecánica cuántica?",
            "respuesta": "Sí.",
        },
        {
            "pregunta": "¿Qué es la mecánica cuántica?",
            "respuesta": (
                "La mecánica cuántica es una rama de la física que estudia el comportamiento "
                "de la materia y la energía a escala subatómica. A diferencia de la física clásica, "
                "en el mundo cuántico las partículas no tienen posición ni velocidad definidas hasta "
                "que son observadas, un principio conocido como superposición. Este campo ha dado lugar "
                "a tecnologías como los transistores, los láseres y, actualmente, los ordenadores cuánticos."
            ),
        },
    ]

    print("=" * 60)
    print("  TEST DEL AGENTE VALIDADOR")
    print("=" * 60)

    for caso in casos_prueba:
        print(f"\nPregunta : {caso['pregunta']}")
        print(f"Respuesta: {caso['respuesta'][:80]}...")
        evaluacion = validador.validar(caso["pregunta"], caso["respuesta"])
        print(f"  → Válida     : {evaluacion['es_valida']}")
        print(f"  → Puntuación : {evaluacion['puntuacion']}/5")
        print(f"  → Motivo     : {evaluacion['motivo']}")
        print("-" * 60)
