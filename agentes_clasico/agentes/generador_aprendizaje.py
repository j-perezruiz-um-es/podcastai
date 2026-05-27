"""
generador_aprendizaje.py — Agente generador de recursos de aprendizaje
=======================================================================
Genera tarjetas de estudio, resumenes y tests a partir de chunks
recuperados del vectorstore.

Devuelve siempre el mismo contrato:
  {tipo, contenido, fuentes}
  contenido: list (tarjetas/test) o str (resumen)
  fuentes:   lista de {episodio, podcast, tematica}
"""

import sys
import os
import json
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))

from langchain_ollama import ChatOllama
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL


class AgenteGeneradorAprendizaje:
    """
    Genera recursos pedagogicos (tarjetas, resumen, test) usando el LLM
    a partir de fragmentos recuperados del vectorstore.
    """

    def __init__(self):
        print("[GeneradorAprendizaje] Inicializando LLM...")
        self._llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
        # LLM con format="json": Ollama fuerza JSON valido a nivel de protocolo,
        # elimina respuestas en prosa que ignoran la instruccion de devolver JSON.
        self._llm_json = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
            format="json",
        )
        print("[GeneradorAprendizaje] Listo.")

    def generar(
        self,
        tema: str,
        chunks: list,
        tipo: str,
        instrucciones: str = "",
    ) -> dict:
        contexto = self._formatear_contexto(chunks)
        fuentes  = self._extraer_fuentes(chunks)

        if tipo == "tarjetas":
            contenido = self._generar_tarjetas(tema, contexto)
        elif tipo == "resumen":
            contenido = self._generar_resumen(tema, contexto)
        elif tipo == "test":
            contenido = self._generar_test(tema, contexto, instrucciones)
        else:
            contenido = []

        return {"tipo": tipo, "contenido": contenido, "fuentes": fuentes}

    # ─────────────────────────────────────────────────────────────────
    # Generadores por tipo
    # ─────────────────────────────────────────────────────────────────

    def _generar_tarjetas(self, tema: str, contexto: str) -> list:
        prompt = (
            f"Eres un experto en pedagogia. Crea 8 tarjetas de estudio sobre '{tema}' "
            "usando SOLO el contenido educativo de los fragmentos.\n\n"
            "IGNORA completamente:\n"
            "- Preguntas entre presentadores o entrevistados ('¿y tu que opinas?', "
            "'¿como lo ves tu?', '¿verdad?', '¿no?')\n"
            "- Comentarios de transicion ('bueno', 'entonces', 'como decimos', "
            "'pasamos a hablar de')\n"
            "- Anecdotas personales sin valor educativo\n"
            "- Preguntas retotricas o de relleno conversacional\n\n"
            "USA solo: definiciones, conceptos explicados, procesos descritos, "
            "hechos concretos, mecanismos o causas-efectos presentes en los fragmentos.\n\n"
            "Cada tarjeta debe:\n"
            "- FRENTE: pregunta educativa concreta sobre un concepto del tema (max 15 palabras)\n"
            "- DORSO: respuesta factual y completa (max 60 palabras)\n\n"
            "NO menciones presentadores, episodios, podcasts ni fuentes.\n\n"
            "Responde UNICAMENTE con este JSON:\n"
            '{"items": [{"frente": "...", "dorso": "..."}, ...]}\n\n'
            f"Fragmentos:\n{contexto}"
        )
        return self._invocar_json(prompt, "tarjetas")

    def _generar_resumen(self, tema: str, contexto: str) -> str:
        prompt = (
            f"Eres un experto en divulgacion. A partir de estos fragmentos sobre '{tema}', "
            "genera un resumen estructurado para estudiar.\n\n"
            "Secciones obligatorias:\n"
            "1. Introduccion (2-3 frases)\n"
            "2. Conceptos principales (lista de 4-6 puntos)\n"
            "3. Ideas destacadas (2-3 parrafos breves)\n"
            "4. Conclusion (1-2 frases)\n\n"
            "Usa lenguaje claro y didactico. "
            "Basa el resumen UNICAMENTE en los fragmentos proporcionados. "
            "NO menciones titulos de episodios, podcasts ni fuentes en el texto.\n\n"
            f"Fragmentos:\n{contexto}\n\nResumen:"
        )
        try:
            return self._llm.invoke(prompt).content.strip()
        except Exception as e:
            print(f"[GeneradorAprendizaje] Error resumen: {e}")
            return "Error al generar el resumen."

    def _generar_test(self, tema: str, contexto: str, instrucciones: str) -> list:
        instr = instrucciones.strip() or "10 preguntas de opcion multiple sobre los conceptos principales"
        prompt = (
            f"Eres un experto en evaluacion educativa sobre '{tema}'.\n"
            f"Instrucciones: {instr}\n\n"
            "Usa SOLO el contenido educativo de los fragmentos: definiciones, conceptos, "
            "procesos y hechos concretos.\n"
            "IGNORA preguntas entre presentadores, comentarios de transicion, "
            "anecdotas personales y frases de relleno conversacional.\n\n"
            "Responde UNICAMENTE con este JSON:\n"
            '{"items": [{'
            '"pregunta": "enunciado educativo concreto", '
            '"opciones": ["A. ...", "B. ...", "C. ...", "D. ..."], '
            '"correcta": "A", '
            '"explicacion": "por que es correcta (max 30 palabras)"'
            '}, ...]}\n\n'
            "NO menciones presentadores, episodios ni fuentes.\n\n"
            f"Fragmentos:\n{contexto}"
        )
        return self._invocar_json(prompt, "test")

    # ─────────────────────────────────────────────────────────────────
    # Utilidades internas
    # ─────────────────────────────────────────────────────────────────

    def _formatear_contexto(self, chunks: list) -> str:
        if not chunks:
            return "No se encontraron fragmentos relevantes."
        return "\n\n".join(
            f"[{i + 1}] {c.metadata.get('episodio_titulo', '')}: {c.page_content}"
            for i, c in enumerate(chunks)
        )

    def _extraer_fuentes(self, chunks: list) -> list:
        vistas = set()
        fuentes = []
        for c in chunks:
            titulo = c.metadata.get("episodio_titulo", "")
            if titulo and titulo not in vistas:
                vistas.add(titulo)
                fuentes.append({
                    "episodio": titulo,
                    "podcast":  c.metadata.get("podcast", ""),
                    "tematica": c.metadata.get("tematica", ""),
                })
        return fuentes

    def _invocar_json(self, prompt: str, tipo: str) -> list:
        texto = ""
        try:
            texto = self._llm_json.invoke(prompt).content.strip()
            if not texto:
                print(f"[GeneradorAprendizaje] LLM devolvio respuesta vacia para {tipo}")
                return []
            data = json.loads(texto)
            # El modelo puede devolver {"items": [...]} o directamente [...]
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                for val in data.values():
                    if isinstance(val, list) and val:
                        return val
            print(f"[GeneradorAprendizaje] JSON sin lista para {tipo}: {texto[:200]!r}")
            return []
        except Exception as e:
            print(f"[GeneradorAprendizaje] Error generando {tipo}: {e}")
            print(f"[GeneradorAprendizaje] Texto recibido ({len(texto)} chars): {texto[:300]!r}")
            return []
