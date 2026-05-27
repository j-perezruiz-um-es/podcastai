"""
Agente Orquestador
==================
Agente central del sistema. Coordina a todos los demás agentes en orden
y gestiona la lógica de reintento cuando la respuesta no es suficiente.

Flujo del pipeline:
  1. Clasificador  → detecta temáticas en la pregunta
  2. Recuperador   → busca chunks en vectorstore.pkl filtrando por temática
  3. Generador     → sintetiza una respuesta con los chunks
  4. Validador     → evalúa si la respuesta es suficiente
       └─ Si no es válida y hay reintentos disponibles:
          vuelve al paso 2 ampliando el número de chunks (k mayor)
  5. Si puntuacion <= 1 o sin chunks tras MAX_REINTENTOS:
       a. AgenteExtractor   → extrae tematica y query de YouTube
       b. AgenteBuscadorYouTube → obtiene URLs de episodios
       c. AgenteIncorporador    → descarga, transcribe e indexa cada URL
       d. Reintento con el nuevo contenido indexado
       e. Si sigue sin funcionar → fallback con mensaje generico

El Orquestador es el único agente que "ve" el resultado completo
y decide si entregarlo al usuario o reintentar.

Ejemplo de uso:
  orquestador = AgenteOrquestador()
  resultado = orquestador.procesar("¿Qué es la mecánica cuántica?")
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentes.clasificador import AgenteClasificador
from agentes.recuperador import AgenteRecuperador
from agentes.generador import AgenteGenerador
from agentes.validador import AgenteValidador
from agentes.extractor import AgenteExtractor
from agentes.buscador_youtube import AgenteBuscadorYouTube
from langchain_ollama import ChatOllama
from rag_config import TOP_K, OLLAMA_MODEL, OLLAMA_BASE_URL


MAX_REINTENTOS = 2
INCREMENTO_K = 3
N_EPISODIOS_AUTO = 2


class AgenteOrquestador:
    """
    Coordina el pipeline completo de agentes para responder
    la pregunta del usuario con la máxima calidad posible.
    """

    def __init__(self):
        print("[Orquestador] Inicializando agentes...")
        self.clasificador = AgenteClasificador()
        self.recuperador  = AgenteRecuperador()
        self.generador    = AgenteGenerador()
        self.validador    = AgenteValidador()
        self.extractor    = AgenteExtractor()
        self.buscador     = AgenteBuscadorYouTube()
        self._llm_intent  = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
        self._llm_chat    = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.7)
        print("[Orquestador] Todos los agentes listos.\n")

    def procesar(self, pregunta: str, cola_eventos=None) -> dict:
        """
        Ejecuta el pipeline completo para responder una pregunta.

        Parámetros:
          pregunta     : texto del usuario
          cola_eventos : queue.Queue opcional para notificar progreso via SSE

        Devuelve un diccionario con:
          - respuesta          : texto final para mostrar al usuario
          - fuentes            : lista de fuentes usadas
          - tematicas          : temáticas detectadas por el Clasificador
          - num_chunks         : chunks usados en la respuesta final
          - reintentos         : número de reintentos realizados
          - es_valida          : si la respuesta superó la validación
          - puntuacion         : puntuación del Validador (1-5)
          - busqueda_automatica: True si se incorporaron episodios nuevos
          - tematica_nueva     : temática detectada por el Extractor
        """
        print(f"\n{'='*60}")
        print(f"[Orquestador] Nueva pregunta: '{pregunta}'")
        print(f"{'='*60}")

        # ── Paso 0: Detectar si es conversacion casual ────────────────
        if self._es_conversacion(pregunta):
            return self._responder_directo(pregunta)

        # ── Paso 1: Clasificar la pregunta ────────────────────────────
        clasificacion = self.clasificador.clasificar(pregunta)
        tematicas = clasificacion["tematicas"]

        # ── Pasos 2-4: Recuperar → Generar → Validar (con reintentos) ─
        resultado_final = None
        reintentos = 0

        for intento in range(MAX_REINTENTOS + 1):
            if intento > 0:
                reintentos += 1
                print(f"\n[Orquestador] Reintento {reintentos}/{MAX_REINTENTOS}...")

            k_actual = TOP_K + (INCREMENTO_K * intento)

            chunks = self.recuperador.recuperar(pregunta, tematicas, k=k_actual)

            if not chunks:
                print("[Orquestador] No se encontraron chunks. Terminando.")
                break

            generacion = self.generador.generar(pregunta, chunks)
            evaluacion = self.validador.validar(pregunta, generacion["respuesta"])

            resultado_final = {
                "respuesta":          generacion["respuesta"],
                "fuentes":            generacion["fuentes"],
                "tematicas":          tematicas,
                "num_chunks":         generacion["num_chunks"],
                "reintentos":         reintentos,
                "es_valida":          evaluacion["es_valida"],
                "puntuacion":         evaluacion["puntuacion"],
                "motivo_validacion":  evaluacion["motivo"],
                "busqueda_automatica": False,
                "tematica_nueva":     "",
            }

            if evaluacion["es_valida"]:
                print(f"[Orquestador] Respuesta válida en intento {intento + 1}.")
                break
            else:
                print(f"[Orquestador] Respuesta insuficiente: {evaluacion['motivo']}")

        # ── Paso 5: Búsqueda automática si no hay resultado suficiente ─
        necesita_busqueda = (
            resultado_final is None
            or not resultado_final["es_valida"]
            or resultado_final["num_chunks"] == 0
        )

        if necesita_busqueda:
            resultado_final = self._buscar_e_incorporar(
                pregunta, resultado_final, tematicas, reintentos, cola_eventos
            )

        print(f"\n[Orquestador] Pipeline completado. "
              f"Puntuación: {resultado_final['puntuacion']}/5, "
              f"Reintentos: {resultado_final['reintentos']}, "
              f"Búsqueda automática: {resultado_final['busqueda_automatica']}")

        return resultado_final

    def _es_conversacion(self, pregunta: str) -> bool:
        """Devuelve True si el mensaje es conversacional y no requiere el RAG."""
        prompt = (
            "Clasifica el siguiente mensaje en UNA de estas dos categorias:\n"
            "- 'conversacion': saludo, agradecimiento, pregunta sobre el propio asistente "
            "o mensaje casual que NO pide informacion concreta sobre ningun tema externo. "
            "Ejemplos: 'hola', 'gracias', 'que puedes hacer', 'quien eres', 'como funcionas'.\n"
            "- 'consulta': pregunta o peticion que requiere buscar informacion sobre un tema.\n\n"
            "Responde UNICAMENTE con una de estas dos palabras exactas:\n"
            "conversacion | consulta\n\n"
            f"Mensaje: {pregunta}"
        )
        try:
            resultado = self._llm_intent.invoke(prompt).content.strip().lower()
            return resultado == "conversacion"
        except Exception:
            return False

    def _responder_directo(self, pregunta: str) -> dict:
        """Responde con el LLM directamente, sin acceder al RAG."""
        prompt = (
            "Eres PodcastAI, un asistente especializado en responder preguntas "
            "sobre episodios de podcasts de divulgacion en areas como fisica, historia, "
            "psicologia y baloncesto. Cuando el usuario pregunta sobre un tema concreto, "
            "buscas en los podcasts indexados. Si no encuentras informacion, buscas y "
            "descargas automaticamente episodios relevantes de YouTube.\n\n"
            "Responde de forma natural, concisa y amigable al siguiente mensaje. "
            "Si el usuario pregunta que puedes hacer, explica brevemente tus capacidades "
            "sin inventar funciones que no tienes.\n\n"
            f"Mensaje del usuario: {pregunta}"
        )
        try:
            respuesta = self._llm_chat.invoke(prompt).content.strip()
        except Exception:
            respuesta = (
                "Hola, soy PodcastAI. Puedo responder preguntas sobre podcasts "
                "de fisica, historia, psicologia y baloncesto, y buscar nuevos "
                "episodios en YouTube automaticamente si no tengo el tema indexado."
            )
        return {
            "respuesta":           respuesta,
            "fuentes":             [],
            "tematicas":           [],
            "num_chunks":          0,
            "reintentos":          0,
            "es_valida":           True,
            "puntuacion":          5,
            "motivo_validacion":   "Respuesta conversacional directa",
            "busqueda_automatica": False,
            "tematica_nueva":      "",
        }

    def _notificar(self, mensaje: str, cola_eventos) -> None:
        print(f"[Orquestador] {mensaje}")
        if cola_eventos is not None:
            cola_eventos.put(mensaje)

    def _resultado_fallback(self, tematicas: list, reintentos: int) -> dict:
        return {
            "respuesta": (
                "No encontré información sobre este tema en los podcasts disponibles "
                "ni en los episodios que intenté incorporar automáticamente."
            ),
            "fuentes":             [],
            "tematicas":           tematicas,
            "num_chunks":          0,
            "reintentos":          reintentos,
            "es_valida":           False,
            "puntuacion":          0,
            "motivo_validacion":   "Sin chunks tras búsqueda automática.",
            "busqueda_automatica": False,
            "tematica_nueva":      "",
        }

    def _buscar_e_incorporar(
        self, pregunta: str, resultado_previo, tematicas: list, reintentos: int, cola_eventos
    ) -> dict:
        """
        Busca episodios en YouTube, los incorpora al vectorstore y reintenta
        responder. Se activa cuando el pipeline normal no obtiene resultado válido.
        """
        def notificar_usuario(msg):
            print(f"[Orquestador] {msg}")
            if cola_eventos is not None:
                cola_eventos.put(msg)

        notificar_usuario("Buscando episodios en YouTube...")

        extraccion     = self.extractor.extraer(pregunta)
        tematica_nueva = extraccion["tematica"]
        query          = extraccion["query"]

        urls = self.buscador.buscar(query, n=N_EPISODIOS_AUTO)

        if not urls:
            notificar_usuario("No se encontraron episodios en YouTube.")
            return resultado_previo or self._resultado_fallback(tematicas, reintentos)

        try:
            from agentes.incorporador import AgenteIncorporador
            incorporador = AgenteIncorporador()
        except ImportError:
            return resultado_previo or self._resultado_fallback(tematicas, reintentos)

        for i, url in enumerate(urls, 1):
            notificar_usuario(f"Procesando episodio {i}/{len(urls)} (descarga + transcripcion, puede tardar varios minutos)...")
            try:
                resultado_inc = incorporador.incorporar(url, tematica_nueva, callback=notificar_usuario)
                if resultado_inc["exito"]:
                    notificar_usuario(f"Episodio {i}/{len(urls)} listo: '{resultado_inc['episodio']}'")
            except Exception as e:
                print(f"[Orquestador] Error incorporando {url}: {e}")

        self.recuperador = AgenteRecuperador()

        chunks = self.recuperador.recuperar(pregunta, [tematica_nueva], k=TOP_K)
        if not chunks:
            chunks = self.recuperador.recuperar(
                pregunta, tematicas + [tematica_nueva], k=TOP_K
            )

        if not chunks:
            resultado = resultado_previo or self._resultado_fallback(tematicas, reintentos)
            resultado["busqueda_automatica"] = True
            resultado["tematica_nueva"]      = tematica_nueva
            return resultado

        generacion = self.generador.generar(pregunta, chunks)
        evaluacion = self.validador.validar(pregunta, generacion["respuesta"])

        return {
            "respuesta":           generacion["respuesta"],
            "fuentes":             generacion["fuentes"],
            "tematicas":           list(set(tematicas + [tematica_nueva])),
            "num_chunks":          generacion["num_chunks"],
            "reintentos":          reintentos,
            "es_valida":           evaluacion["es_valida"],
            "puntuacion":          evaluacion["puntuacion"],
            "motivo_validacion":   evaluacion["motivo"],
            "busqueda_automatica": True,
            "tematica_nueva":      tematica_nueva,
        }


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    orquestador = AgenteOrquestador()

    pregunta = "¿Qué es la mecánica cuántica?"
    resultado = orquestador.procesar(pregunta)

    print("\n" + "=" * 60)
    print("  RESULTADO FINAL")
    print("=" * 60)
    print(f"\nPregunta            : {pregunta}")
    print(f"Temáticas           : {resultado['tematicas']}")
    print(f"Chunks              : {resultado['num_chunks']}")
    print(f"Reintentos          : {resultado['reintentos']}")
    print(f"Puntuación          : {resultado['puntuacion']}/5")
    print(f"Búsqueda automática : {resultado['busqueda_automatica']}")
    print(f"Temática nueva      : {resultado['tematica_nueva']}")
    print(f"\nRespuesta:\n{resultado['respuesta']}")
    print(f"\nFuentes:")
    for f in resultado["fuentes"]:
        print(f"  - {f['episodio']} ({f['podcast']})")
