"""
Agente Clasificador
===================
Primer agente del pipeline. Recibe la pregunta del usuario y determina
a qué temática(s) pertenece, para que el Agente Recuperador pueda
filtrar la búsqueda en ChromaDB y no buscar en toda la base de datos.

Temáticas disponibles (deben coincidir con las carpetas de rag_ready/):
  - baloncesto
  - fisica
  - historia
  - psicologia

Ejemplo de uso:
  clasificador = AgenteClasificador()
  resultado = clasificador.clasificar("¿Qué es la mecánica cuántica?")
  # resultado -> {"tematicas": ["fisica"], "confianza": "alta", "razonamiento": "..."}
"""

import sys
import os
import json
import re

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL


TEMATICAS_VALIDAS = ["baloncesto", "fisica", "historia", "psicologia"]


PROMPT_CLASIFICACION = ChatPromptTemplate.from_template(
    """Eres un clasificador de preguntas. Tu única tarea es identificar a qué temática
o temáticas pertenece la pregunta del usuario.

Las temáticas disponibles son EXACTAMENTE estas (usa solo estas palabras):
- baloncesto
- fisica
- historia
- psicologia

Reglas:
1. Devuelve SOLO un objeto JSON válido, sin texto adicional antes ni después.
2. El campo "tematicas" es una lista con una o varias de las temáticas anteriores.
3. Si la pregunta no encaja claramente en ninguna, devuelve las más probables.
4. El campo "confianza" puede ser "alta", "media" o "baja".
5. El campo "razonamiento" explica brevemente por qué elegiste esas temáticas.

Ejemplo de respuesta válida:
{{
  "tematicas": ["fisica"],
  "confianza": "alta",
  "razonamiento": "La pregunta menciona mecánica cuántica, que es un tema de física."
}}

Pregunta del usuario: {pregunta}

Responde SOLO con el JSON:"""
)


class AgenteClasificador:
    """
    Agente responsable de clasificar la pregunta del usuario en una
    o varias temáticas para filtrar la búsqueda posterior en ChromaDB.
    """

    def __init__(self):
        self.llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        self.chain = PROMPT_CLASIFICACION | self.llm

    def clasificar(self, pregunta: str) -> dict:
        """
        Clasifica la pregunta y devuelve un diccionario con:
          - tematicas: lista de temáticas detectadas (siempre válidas)
          - confianza: "alta", "media" o "baja"
          - razonamiento: explicación breve del LLM

        Si el LLM devuelve algo inesperado, se activa el fallback
        que devuelve todas las temáticas (búsqueda global).
        """
        print(f"[Clasificador] Analizando pregunta: '{pregunta}'")

        try:
            respuesta = self.chain.invoke({"pregunta": pregunta})
            texto = respuesta.content.strip()
            resultado = self._parsear_respuesta(texto)

        except Exception as e:
            print(f"[Clasificador] Error al llamar al LLM: {e}")
            resultado = self._fallback()

        print(f"[Clasificador] Temáticas detectadas: {resultado['tematicas']} "
              f"(confianza: {resultado['confianza']})")

        return resultado

    def _parsear_respuesta(self, texto: str) -> dict:
        texto_limpio = re.sub(r"```(?:json)?|```", "", texto).strip()

        try:
            datos = json.loads(texto_limpio)
        except json.JSONDecodeError:
            print(f"[Clasificador] No se pudo parsear JSON: '{texto_limpio}'")
            return self._fallback()

        tematicas_raw = datos.get("tematicas", [])
        tematicas_validas = [t for t in tematicas_raw if t in TEMATICAS_VALIDAS]

        if not tematicas_validas:
            print(f"[Clasificador] Temáticas inválidas recibidas: {tematicas_raw}")
            return self._fallback()

        return {
            "tematicas": tematicas_validas,
            "confianza": datos.get("confianza", "media"),
            "razonamiento": datos.get("razonamiento", ""),
        }

    def _fallback(self) -> dict:
        print("[Clasificador] Usando fallback: búsqueda en todas las temáticas.")
        return {
            "tematicas": TEMATICAS_VALIDAS,
            "confianza": "baja",
            "razonamiento": "No se pudo clasificar la pregunta, se buscará en todo el corpus.",
        }


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    clasificador = AgenteClasificador()

    preguntas_prueba = [
        "¿Qué es la mecánica cuántica?",
        "¿Quién ganó el campeonato de la ACB?",
        "¿Cuáles fueron las causas de la Primera Guerra Mundial?",
        "¿Cómo afecta la ansiedad al rendimiento?",
        "¿Qué relación hay entre el estrés y el sistema inmunitario?",
        "Es bueno Carlitos Alcaraz"
    ]

    print("=" * 60)
    print("  TEST DEL AGENTE CLASIFICADOR")
    print("=" * 60)

    for pregunta in preguntas_prueba:
        print(f"\nPregunta: {pregunta}")
        resultado = clasificador.clasificar(pregunta)
        print(f"  → Temáticas: {resultado['tematicas']}")
        print(f"  → Confianza: {resultado['confianza']}")
        print(f"  → Razonamiento: {resultado['razonamiento']}")
        print("-" * 60)
