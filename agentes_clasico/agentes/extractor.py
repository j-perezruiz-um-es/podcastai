"""
Agente Extractor
================
Analiza la pregunta del usuario y extrae dos cosas:
  - tematica : nombre corto del tema ("biologia", "derecho", etc.)
  - query    : cadena optimizada para buscar episodios en YouTube

Se activa cuando el Orquestador no encuentra contenido relevante en el
vectorstore y necesita buscar nuevos episodios en YouTube antes de
activar el fallback.

Ejemplo de uso:
  extractor = AgenteExtractor()
  resultado = extractor.extraer("¿Como funciona la fotosintesis?")
  # resultado -> {"tematica": "biologia", "query": "podcast fotosintesis biologia divulgacion español"}
"""

import sys
import os
import json
import re

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL


PROMPT_EXTRACCION = ChatPromptTemplate.from_template(
    """Eres un asistente que analiza preguntas y genera queries de busqueda para YouTube.
Tu unica tarea es identificar que se pregunta y generar una query optimizada.

Reglas:
1. Devuelve SOLO un objeto JSON valido, sin texto adicional antes ni despues.
2. El campo "tematica" es un nombre corto y generico del tema, sin espacios ni caracteres especiales.
3. El campo "query" es una cadena de busqueda de YouTube 
4. La query debe estar en español.

Ejemplo de respuesta valida:
{{
  "tematica": "biologia",
  "query": "fotosintesis biologia divulgacion español"
}}

Pregunta del usuario: {pregunta}

Responde SOLO con el JSON:"""
)


class AgenteExtractor:
    """
    Extrae la tematica y una query de busqueda de YouTube a partir
    de la pregunta del usuario, usando el LLM como motor de analisis.
    """

    def __init__(self):
        self.llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        self.chain = PROMPT_EXTRACCION | self.llm

    def extraer(self, pregunta: str) -> dict:
        """
        Analiza la pregunta y devuelve:
          - tematica : nombre corto del tema
          - query    : string optimizado para buscar en YouTube

        Si el LLM falla, activa el fallback que construye una query
        basica a partir de las primeras palabras de la pregunta.
        """
        print(f"[Extractor] Analizando pregunta: '{pregunta}'")

        try:
            respuesta = self.chain.invoke({"pregunta": pregunta})
            texto = respuesta.content.strip()
            resultado = self._parsear_respuesta(texto, pregunta)
        except Exception as e:
            print(f"[Extractor] Error al llamar al LLM: {e}")
            resultado = self._fallback(pregunta)

        print(f"[Extractor] Tematica: '{resultado['tematica']}' | Query: '{resultado['query']}'")
        return resultado

    def _parsear_respuesta(self, texto: str, pregunta: str) -> dict:
        texto_limpio = re.sub(r"```(?:json)?|```", "", texto).strip()

        try:
            datos = json.loads(texto_limpio)
        except json.JSONDecodeError:
            print(f"[Extractor] No se pudo parsear JSON: '{texto_limpio}'")
            return self._fallback(pregunta)

        tematica = datos.get("tematica", "").strip().lower()
        query = datos.get("query", "").strip()

        if not tematica or not query:
            print("[Extractor] JSON incompleto, usando fallback.")
            return self._fallback(pregunta)

        return {"tematica": tematica, "query": query}

    def _fallback(self, pregunta: str) -> dict:
        palabras = pregunta.strip("¿?").split()[:4]
        query_base = " ".join(palabras)
        return {
            "tematica": "usuario",
            "query": f"{query_base} divulgacion español",
        }


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    extractor = AgenteExtractor()

    preguntas_prueba = [
        "Quien gano el ultimo Eurobasket"
    ]

    print("=" * 60)
    print("  TEST DEL AGENTE EXTRACTOR")
    print("=" * 60)

    for pregunta in preguntas_prueba:
        print(f"\nPregunta: {pregunta}")
        resultado = extractor.extraer(pregunta)
        print(f"  -> Tematica : {resultado['tematica']}")
        print(f"  -> Query    : {resultado['query']}")
        print("-" * 60)
