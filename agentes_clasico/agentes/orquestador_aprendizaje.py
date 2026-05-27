"""
orquestador_aprendizaje.py — Orquestador del modo aprendizaje (sistema clasico)
================================================================================
Coordina el flujo completo del modo aprendizaje:
  1. preparar_tema   -> descarga NUM_EPISODIOS de YouTube e ingesta en el RAG
  2. generar_recurso -> genera el recurso solicitado (tarjetas/resumen/test)

Usa los mismos agentes del sistema clasico:
  AgenteExtractor, AgenteBuscadorYouTube, AgenteIncorporador, AgenteRecuperador,
  AgenteGeneradorAprendizaje, AgenteValidadorAprendizaje.

El parametro callback permite enviar mensajes de progreso via SSE.
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentes.extractor           import AgenteExtractor
from agentes.buscador_youtube    import AgenteBuscadorYouTube
from agentes.recuperador         import AgenteRecuperador
from agentes.generador_aprendizaje  import AgenteGeneradorAprendizaje
from agentes.validador_aprendizaje  import AgenteValidadorAprendizaje
from langchain_ollama import ChatOllama
from rag_config import TOP_K, OLLAMA_MODEL, OLLAMA_BASE_URL

NUM_EPISODIOS    = 3
K_APRENDIZAJE    = 15
MIN_CHUNKS_RAG   = 10   # chunks minimos para considerar el RAG suficiente


class AgenteOrquestadorAprendizaje:
    """
    Orquestador del modo aprendizaje para el sistema clasico.
    """

    def __init__(self):
        print("[OrquestadorAprendizaje] Inicializando agentes...")
        self._extractor   = AgenteExtractor()
        self._buscador_yt = AgenteBuscadorYouTube()
        self._recuperador = AgenteRecuperador()
        self._generador   = AgenteGeneradorAprendizaje()
        self._validador   = AgenteValidadorAprendizaje()
        self._llm_chat    = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.7)
        print("[OrquestadorAprendizaje] Listo.")

    def preparar_tema(self, tema: str, callback=None) -> dict:
        """
        Descarga y transcribe hasta NUM_EPISODIOS de YouTube sobre el tema.
        Llama a callback(msg: str) con el progreso en cada fase.

        Devuelve:
          {exito, episodios, tematica, num_chunks, mensaje}
        """
        def notificar(msg):
            print(f"[OrquestadorAprendizaje] {msg}")
            if callback:
                callback(msg)

        notificar("Buscando contenido existente en el RAG...")
        chunks_existentes = self._recuperador.recuperar(tema, [], k=K_APRENDIZAJE)

        if len(chunks_existentes) >= MIN_CHUNKS_RAG:
            episodios = list({
                c.metadata.get("episodio_titulo", "Episodio desconocido")
                for c in chunks_existentes
                if c.metadata.get("episodio_titulo")
            })
            tematica = chunks_existentes[0].metadata.get("tematica", tema)
            notificar(
                f"Contenido encontrado en el RAG: {len(chunks_existentes)} fragmentos "
                f"de {len(episodios)} episodio(s)."
            )
            return {
                "exito":      True,
                "episodios":  episodios,
                "tematica":   tematica,
                "num_chunks": len(chunks_existentes),
                "mensaje":    (
                    f"Contenido ya disponible: {len(episodios)} episodio(s) "
                    f"con {len(chunks_existentes)} fragmentos sobre '{tema}'."
                ),
            }

        notificar("No hay suficiente contenido en el RAG. Buscando en YouTube...")

        notificar("Analizando el tema...")
        # Extrae tematica de la pregunta del usuario y genera una query para YT
        extraccion = self._extractor.extraer(
            f"explica todo sobre {tema} podcast divulgacion"
        )
        query    = extraccion["query"]
        tematica = extraccion["tematica"]

        notificar(f"Buscando episodios: '{query}'...")
        urls = self._buscador_yt.buscar(query, n=NUM_EPISODIOS)

        if not urls:
            return {
                "exito":      False,
                "episodios":  [],
                "tematica":   tematica,
                "num_chunks": 0,
                "mensaje":    "No se encontraron episodios en YouTube sobre este tema.",
            }

        try:
            from agentes.incorporador import AgenteIncorporador
            incorporador = AgenteIncorporador()
        except ImportError as e:
            return {
                "exito":      False,
                "episodios":  [],
                "tematica":   tematica,
                "num_chunks": 0,
                "mensaje":    f"AgenteIncorporador no disponible: {e}",
            }

        episodios    = []
        total_chunks = 0

        # Aqui integramos los episodios descargados, ejecutando todo el pipeline.
        for i, url in enumerate(urls):
            notificar(
                f"Procesando episodio {i + 1}/{len(urls)} "
                "(descarga + transcripcion, puede tardar varios minutos)..."
            )
            try:
                resultado = incorporador.incorporar(url, tematica)
                if resultado["exito"]:
                    episodios.append(resultado["episodio"])
                    total_chunks += resultado["num_chunks"]
                    notificar(f"Episodio {i + 1} listo: '{resultado['episodio']}'")
            except Exception as e:
                print(f"[OrquestadorAprendizaje] Error en episodio {i + 1}: {e}")

        if not episodios:
            return {
                "exito":      False,
                "episodios":  [],
                "tematica":   tematica,
                "num_chunks": 0,
                "mensaje":    "No se pudo incorporar ningun episodio.",
            }

        # Recargar recuperador para que vea los nuevos chunks
        self._recuperador = AgenteRecuperador()
        notificar("Indexacion completada. Puedes elegir un recurso de aprendizaje.")

        return {
            "exito":      True,
            "episodios":  episodios,
            "tematica":   tematica,
            "num_chunks": total_chunks,
            "mensaje":    (
                f"Preparados {len(episodios)} episodios "
                f"con {total_chunks} fragmentos sobre '{tema}'."
            ),
        }

    def generar_recurso(
        self,
        tema: str,
        tipo: str,
        instrucciones: str = "",
    ) -> dict:
        """
        Genera el recurso de aprendizaje solicitado recuperando contexto del RAG.

        Parametros:
          tema          : tema del recurso
          tipo          : 'tarjetas' | 'resumen' | 'test'
          instrucciones : descripcion del test (solo para tipo='test')

        Devuelve:
          {tipo, contenido, fuentes}
        """
        chunks = self._recuperador.recuperar(tema, [], k=K_APRENDIZAJE)

        resultado = self._generador.generar(tema, chunks, tipo, instrucciones)
        validacion = self._validador.validar(tipo, resultado["contenido"])

        if not validacion["es_valido"]:
            print(
                f"[OrquestadorAprendizaje] Contenido invalido para '{tipo}': "
                f"{validacion['motivo']}"
            )

        return {
            "tipo":      tipo,
            "contenido": validacion["contenido_corregido"],
            "fuentes":   resultado["fuentes"],
        }

    def responder_pregunta(self, tema: str, pregunta: str) -> dict:
        """
        Responde una pregunta libre del usuario usando como contexto los chunks
        del tema actual. Si no hay chunks relevantes, responde con conocimiento
        general del LLM.

        Devuelve:
          {tipo: "texto", contenido: str}
        """
        chunks = self._recuperador.recuperar(pregunta, [], k=8)

        if not chunks:
            return {
                "tipo": "texto",
                "contenido": (
                    "No encontre informacion sobre ese tema en los podcasts indexados. "
                    "Prepara primero el tema con el boton 'Preparar tema' para que el sistema "
                    "descargue episodios relacionados."
                ),
            }

        contexto = "\n\n".join(
            f"[{i+1}] {c.page_content}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            f"Eres un asistente de aprendizaje. El usuario esta estudiando el tema '{tema}' "
            f"a partir de episodios de podcast.\n\n"
            f"Contexto extraido de los podcasts:\n{contexto}\n\n"
            f"Pregunta del usuario: {pregunta}\n\n"
            "Responde de forma clara y didactica basandote UNICAMENTE en el contexto. "
            "No menciones de que episodio o fuente proviene cada idea."
        )

        try:
            respuesta = self._llm_chat.invoke(prompt).content.strip()
        except Exception as e:
            print(f"[OrquestadorAprendizaje] Error en responder_pregunta: {e}")
            respuesta = "No pude generar una respuesta. Intenta de nuevo."

        return {"tipo": "texto", "contenido": respuesta}
