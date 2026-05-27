"""
Agente Generador
================
Tercer agente del pipeline. Recibe la pregunta original y los chunks
recuperados por el Agente Recuperador, y genera una respuesta coherente
en lenguaje natural usando el LLM (Ollama / llama3.1:8b).

Su responsabilidad es exclusivamente la síntesis: NO busca en ChromaDB,
solo transforma contexto + pregunta en una respuesta de calidad.

Ejemplo de uso:
  generador = AgenteGenerador()
  resultado = generador.generar(
      pregunta="¿Qué es la mecánica cuántica?",
      chunks=[...]   # lista de Chunk del Recuperador
  )
  # resultado -> {"respuesta": "...", "fuentes": [...]}
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "RAG"))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL


PROMPT_GENERACION = ChatPromptTemplate.from_template(
    """Eres un asistente que responde preguntas ÚNICAMENTE con la información contenida en los fragmentos de podcast proporcionados.

Instrucciones:
- Usa SOLO la información de los fragmentos. No uses conocimiento general ni inventes nada.
- Si los fragmentos no contienen información relevante para la pregunta, responde EXACTAMENTE: "No encontré información relevante en los podcasts para responder esta pregunta."
- Si hay información relevante, escribe en prosa fluida, como un artículo de divulgación.
- NO menciones en ningún momento de qué episodio, podcast o hablante proviene cada idea.
- NO incluyas sección de fuentes, referencias ni bibliografía al final.

Fragmentos de podcasts recuperados:
{contexto}

Pregunta: {pregunta}

Respuesta:"""
)


class AgenteGenerador:
    """
    Agente responsable de generar la respuesta final en lenguaje natural
    a partir de los chunks recuperados y la pregunta del usuario.
    """

    def __init__(self):
        self.llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
        self.chain = PROMPT_GENERACION | self.llm | StrOutputParser()

    def generar(self, pregunta: str, chunks: list) -> dict:
        """
        Genera una respuesta en lenguaje natural.

        Parámetros:
          pregunta : texto original del usuario
          chunks   : lista de Chunk (salida del Recuperador)

        Devuelve un diccionario con:
          - respuesta : texto generado por el LLM
          - fuentes   : lista de dicts con metadata de cada chunk usado
          - num_chunks: número de chunks usados como contexto
        """
        if not chunks:
            return {
                "respuesta": "No encontré información relevante en los podcasts para responder esta pregunta.",
                "fuentes": [],
                "num_chunks": 0,
            }

        print(f"[Generador] Generando respuesta con {len(chunks)} chunks de contexto...")

        contexto = self._formatear_contexto(chunks)

        try:
            respuesta = self.chain.invoke({
                "contexto": contexto,
                "pregunta": pregunta,
            })

            fuentes = self._extraer_fuentes(chunks)

            print("[Generador] Respuesta generada correctamente.")
            return {
                "respuesta": respuesta,
                "fuentes": fuentes,
                "num_chunks": len(chunks),
            }

        except Exception as e:
            print(f"[Generador] Error al generar respuesta: {e}")
            return {
                "respuesta": f"Error al generar la respuesta: {e}",
                "fuentes": [],
                "num_chunks": 0,
            }

    def _formatear_contexto(self, chunks: list) -> str:
        partes = []
        for i, doc in enumerate(chunks):
            meta = doc.metadata
            parte = (
                f"[Fragmento {i+1}]\n"
                f"Episodio : {meta.get('episodio_titulo', 'N/A')}\n"
                f"Podcast  : {meta.get('podcast', 'N/A')}\n"
                f"Temática : {meta.get('tematica', 'N/A')}\n"
                f"Tiempo   : {meta.get('start', '?')}s - {meta.get('end', '?')}s\n"
                f"Texto    : {doc.page_content}\n"
            )
            partes.append(parte)
        return "\n---\n".join(partes)

    def _extraer_fuentes(self, chunks: list) -> list[dict]:
        fuentes_vistas = set()
        fuentes = []

        for doc in chunks:
            meta = doc.metadata
            episodio = meta.get("episodio_titulo", "N/A")

            if episodio not in fuentes_vistas:
                fuentes_vistas.add(episodio)
                fuentes.append({
                    "episodio": episodio,
                    "podcast": meta.get("podcast", "N/A"),
                    "tematica": meta.get("tematica", "N/A"),
                })

        return fuentes


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from recuperador import AgenteRecuperador
    from clasificador import AgenteClasificador

    pregunta = "¿Qué es la mecánica cuántica?"

    clasificador = AgenteClasificador()
    recuperador = AgenteRecuperador()
    generador = AgenteGenerador()

    clasificacion = clasificador.clasificar(pregunta)
    chunks = recuperador.recuperar(pregunta, clasificacion["tematicas"])
    resultado = generador.generar(pregunta, chunks)

    print("\n" + "=" * 60)
    print("  TEST DEL AGENTE GENERADOR")
    print("=" * 60)
    print(f"\nPregunta: {pregunta}")
    print(f"\nRespuesta:\n{resultado['respuesta']}")
    print(f"\nFuentes usadas ({resultado['num_chunks']} chunks):")
    for f in resultado["fuentes"]:
        print(f"  - {f['episodio']} ({f['podcast']})")
