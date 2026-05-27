"""
nodos.py — Funciones de nodo y aristas condicionales del grafo LangGraph
=========================================================================
Cada funcion de nodo recibe el EstadoRAG completo y devuelve un dict
con SOLO los campos que modifica. LangGraph se encarga de fusionar el
dict parcial con el estado existente.

Los agentes pesados (recuperador, generador, validador...) se instancian
una sola vez de forma lazy mediante el cache _agentes para no duplicar
la carga de modelos en memoria entre nodos.

Todos los agentes se importan desde agentes_clasico/ sin duplicar codigo.
"""

import sys
import os
import re

_YOUTUBE_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?(?:youtube\.com/watch\?[^\s]*v=|youtu\.be/)[\w\-]+"
)

LANGGRAPH_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR      = os.path.dirname(LANGGRAPH_DIR)
CLASICO_DIR   = os.path.join(BASE_DIR, "agentes_clasico")

sys.path.append(CLASICO_DIR)
sys.path.append(os.path.join(BASE_DIR, "RAG"))

from langchain_ollama import ChatOllama
from langgraph.graph import END
from rag_config import OLLAMA_MODEL, OLLAMA_BASE_URL, TOP_K


MAX_REINTENTOS         = 1
INCREMENTO_K           = 3
K_APRENDIZAJE          = 15   # chunks pedidos al recuperador en modo aprendizaje
MIN_CHUNKS_APRENDIZAJE = 10   # minimo para considerar el RAG suficiente
SIMILITUD_MINIMA       = 0.30 # umbral global (modo sin cuaderno)
SIMILITUD_NOTEBOOK     = 0.20 # umbral reducido en modo cuaderno: preguntas sobre el propio contenido descargado

# ─── Cola de notificaciones de usuario ───────────────────────────────────────
# app_langgraph.py inyecta aqui la cola SSE antes de cada peticion.
# Solo los nodos de busqueda/descarga escriben en ella.
_cola_usuario = None


def _notificar_usuario(msg: str) -> None:
    if _cola_usuario is not None:
        _cola_usuario.put(msg)


# ─── Cache lazy de agentes ────────────────────────────────────────────────────
# Evita reinstanciar agentes pesados en cada llamada al nodo.
# nodo_incorporar invalida "recuperador" despues de ingestar nuevo contenido.
_agentes: dict = {}


def _get(clave: str, fabrica):
    """Devuelve el agente del cache o lo crea llamando a fabrica()."""
    if clave not in _agentes:
        _agentes[clave] = fabrica()
    return _agentes[clave]


# ─── Nodos ───────────────────────────────────────────────────────────────────

def nodo_analizar_intencion(estado: dict) -> dict:
    """
    Clasifica la intencion del usuario con el LLM (temp=0, determinista).
    Posibles valores: "conversacion" | "informacion" | "aprendizaje" | "sin_informacion"
    Fallback a "informacion" si el LLM devuelve algo inesperado.

    Si la intencion ya viene pre-establecida en el estado (llamada desde
    /aprendizaje/recurso), omite la clasificacion LLM y preserva los valores.
    """
    if estado.get("intencion"):
        k = K_APRENDIZAJE if estado.get("tipo_recurso") else TOP_K
        return {
            "k_actual":       k,
            "num_reintentos": 0,
            "logs": [f"[analizar_intencion] Intencion pre-establecida: '{estado['intencion']}' / tipo_recurso: '{estado.get('tipo_recurso', '')}'"],
        }

    # Deteccion rapida de URL de YouTube: salta el LLM clasificador
    url_match = _YOUTUBE_URL_RE.search(estado["pregunta"])
    if url_match:
        url      = url_match.group(0)
        tematica = estado.get("tema_cuaderno", "usuario") or "usuario"
        return {
            "intencion":      "incorporar",
            "url_incorporar": [url],
            "tematica_nueva": tematica,
            "k_actual":       TOP_K,
            "num_reintentos": 0,
            "logs": [f"[analizar_intencion] URL de YouTube detectada, descarga directa: {url}"],
        }

    llm = _get("llm_clasificador", lambda: ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    ))

    prompt = (
        "Eres un clasificador de intenciones para un asistente de podcasts.\n"
        "Tu unica tarea es clasificar el mensaje del usuario en UNA de estas "
        "cuatro categorias. Lee las definiciones con atencion antes de decidir.\n\n"

        "CATEGORIAS:\n\n"

        "conversacion: el mensaje es social, casual o personal. No requiere buscar "
        "informacion factual. Incluye: saludos, despedidas, agradecimientos, preguntas "
        "sobre el asistente, opiniones, comentarios vagos o ambiguos.\n"
        "Ejemplos: 'hola', 'gracias', 'que tal', 'quien eres', 'que puedes hacer', "
        "'te gusta la fisica', 'que opinas de la IA', 'adios', 'muy bien', 'que recursos de aprendizaje puedes generar'.\n\n"

        "informacion: el usuario quiere saber algo concreto sobre un tema. "
        "La pregunta tiene una respuesta factual aunque el usuario no use signos "
        "de interrogacion. Incluye preguntas directas, peticiones de explicacion "
        "y consultas sobre hechos o conceptos.\n"
        "Ejemplos: 'que es el machine learning', 'explicame la fotosintesis', "
        "'como funciona una red neuronal', 'cuales son los tipos de aprendizaje'.\n\n"

        "aprendizaje: el usuario quiere estudiar o practicar un tema de forma "
        "estructurada. Pide explicitamente recursos pedagogicos.\n"
        "Ejemplos: 'hazme unas tarjetas sobre X', 'quiero un resumen de Y', "
        "'ponme un test sobre Z', 'quiero aprender sobre X', "
        "'dame una guia de estudio de Y', 'ayudame a estudiar Z'.\n\n"

        "incorporar: el usuario pide EXPLICITAMENTE añadir, descargar, buscar o "
        "incorporar nuevos videos, episodios o contenido al sistema. "
        "Esta categoria SOLO se activa si el usuario menciona la accion de añadir "
        "contenido, no si simplemente pregunta sobre un tema.\n"
        "Ejemplos: 'descarga videos sobre X', 'añade episodios de Y', "
        "'busca contenido sobre Z', 'quiero que incorpores mas videos de X', "
        "'agrega episodios sobre Y'.\n\n"

        "REGLAS DE DECISION:\n"
        "1. Si el mensaje es ambiguo entre conversacion e informacion -> conversacion.\n"
        "2. Si el mensaje es ambiguo entre informacion y aprendizaje -> informacion.\n"
        "3. Si el mensaje pregunta sobre las CAPACIDADES del asistente o que tipos de "
        "recursos puede generar, aunque mencione 'aprender' -> conversacion.\n"
        "   Ejemplos de conversacion aunque mencionen aprendizaje: "
        "'que recursos puedes generarme', 'que tipos de recursos tienes', "
        "'como puedes ayudarme a estudiar', 'dime que puedes hacer para que aprenda'.\n"
        "4. aprendizaje SOLO si el usuario pide UN RECURSO CONCRETO "
        "(tarjetas, resumen, test, guia) o pide directamente aprender sobre un tema "
        "sin preguntar por las opciones disponibles.\n"
        "5. incorporar SOLO si el usuario menciona explicitamente añadir contenido.\n"
        "6. Si no encaja en ninguna categoria claramente -> informacion.\n\n"

        "FORMATO DE RESPUESTA:\n"
        "Responde UNICAMENTE con una de estas cuatro palabras exactas, "
        "sin puntuacion, sin explicacion, sin texto adicional:\n"
        "conversacion | informacion | aprendizaje | incorporar\n\n"

        f"Mensaje del usuario: {estado['pregunta']}"
    )

    try:
        intencion = llm.invoke(prompt).content.strip().lower()
        if intencion not in ("conversacion", "informacion", "aprendizaje", "incorporar", "sin_informacion"):
            intencion = "informacion"
    except Exception as e:
        print(f"[nodo_analizar_intencion] Error LLM: {e}. Usando fallback 'informacion'.")
        intencion = "informacion"

    # Si detecta aprendizaje, determinar tambien que tipo de recurso quiere
    tipo_recurso      = ""
    instrucciones_rec = ""
    if intencion == "aprendizaje":
        from agentes.interpretador_recurso import AgenteInterpretadorRecurso
        interpretador = _get("interpretador_recurso", AgenteInterpretadorRecurso)
        interp = interpretador.interpretar(estado["pregunta"])
        if interp["tipo"] != "desconocido":
            tipo_recurso      = interp["tipo"]
            instrucciones_rec = interp["instrucciones"]
        else:
            tipo_recurso = "resumen"   # defecto si no queda claro

    k_inicial = K_APRENDIZAJE if intencion == "aprendizaje" else TOP_K

    return {
        "intencion":              intencion,
        "tipo_recurso":           tipo_recurso,
        "instrucciones_recurso":  instrucciones_rec,
        "k_actual":               k_inicial,
        "num_reintentos":         0,
        "logs": [f"[analizar_intencion] Intencion: '{intencion}' / tipo_recurso: '{tipo_recurso}'"],
    }


def nodo_respuesta_directa(estado: dict) -> dict:
    """
    Responde directamente con el LLM sin acceder al RAG.
    Se activa cuando la intencion es 'conversacion': saludos,
    preguntas sobre el propio asistente, mensajes de cortesia, etc.
    """
    llm = _get("llm_chat", lambda: ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
    ))

    tema_cuaderno = estado.get("tema_cuaderno", "").strip()
    if tema_cuaderno:
        contexto_asistente = (
            f"Eres PodcastAI, un asistente de estudio. Ahora mismo estas ayudando "
            f"al usuario con su cuaderno sobre '{tema_cuaderno}', que contiene videos "
            f"descargados sobre ese tema.\n"
            f"Puedes hacer TRES cosas con el contenido de este cuaderno:\n"
            f"  1. Responder preguntas concretas sobre el tema.\n"
            f"  2. Generar recursos de estudio: TARJETAS (frente/dorso para repasar), "
            f"RESUMEN (texto estructurado con los conceptos clave) o TEST (preguntas "
            f"de opcion multiple con autocorreccion).\n"
            f"  3. Descargar mas videos de YouTube sobre el tema si el usuario lo pide.\n"
            f"Si el usuario pregunta que puedes hacer, explica estos tres puntos de forma "
            f"clara y amigable, mencionando el tema '{tema_cuaderno}'."
        )
    else:
        contexto_asistente = (
            "Eres PodcastAI, un asistente especializado en responder preguntas "
            "sobre episodios de podcasts de divulgacion en areas como fisica, historia, "
            "psicologia y baloncesto. Cuando el usuario pregunta sobre un tema concreto, "
            "buscas en los podcasts indexados. Si no encuentras informacion, buscas y "
            "descargas automaticamente episodios relevantes de YouTube."
        )

    prompt = (
        f"{contexto_asistente}\n\n"
        "Responde de forma natural, concisa y amigable. "
        "Puedes dar tu opinion cuando te la pidan. "
        "Si el usuario pregunta que puedes hacer, explica brevemente tus capacidades.\n\n"
        f"Mensaje del usuario: {estado['pregunta']}"
    )

    try:
        respuesta = llm.invoke(prompt).content.strip()
    except Exception as e:
        print(f"[nodo_respuesta_directa] Error LLM: {e}.")
        respuesta = (
            "Hola, soy PodcastAI. Puedo responder preguntas sobre podcasts "
            "de fisica, historia, psicologia y baloncesto, y buscar nuevos "
            "episodios en YouTube automaticamente si no tengo el tema indexado."
        )

    return {
        "respuesta":  respuesta,
        "fuentes":    [],
        "puntuacion": 5,
        "es_valida":  True,
        "logs":       ["[respuesta_directa] Respuesta conversacional sin RAG"],
    }


def nodo_recuperar(estado: dict) -> dict:
    """
    Busca los chunks mas relevantes en el vectorstore del cuaderno activo.
    Aplica SIMILITUD_MINIMA para descartar chunks sin relacion con la pregunta.
    Si todos los chunks quedan por debajo del umbral (o el corpus esta vacio),
    devuelve lista vacia y el flujo condicional activa el pipeline de YouTube.
    """
    from agentes.recuperador import AgenteRecuperador

    notebook_id = estado.get("notebook_id", "")
    vs_path     = estado.get("vectorstore_path_notebook", "")

    if notebook_id:
        cache_key   = f"recuperador_{notebook_id}"
        recuperador = _get(cache_key, lambda: AgenteRecuperador(vectorstore_path=vs_path))
    else:
        recuperador = _get("recuperador", AgenteRecuperador)

    k = estado["k_actual"]

    # En modo aprendizaje o tras incorporar una URL directa, la pregunta no es
    # una query semantica util. En modo cuaderno, el nombre del cuaderno es
    # siempre la mejor query. Las instrucciones ("5 puntos", "sobre X") se
    # reservan para el generador, no para la busqueda semantica.
    if estado.get("intencion") in ("aprendizaje", "incorporar"):
        tema_cuaderno = estado.get("tema_cuaderno", "").strip()
        instrucciones = estado.get("instrucciones_recurso", "").strip()
        if notebook_id:
            if estado.get("intencion") == "incorporar":
                # Post-incorporacion: buscar con la tematica extraida para dar respuesta directa
                query = estado.get("tematica_nueva", "").strip() or estado["pregunta"]
            else:
                query = tema_cuaderno or instrucciones or estado["pregunta"]
        else:
            query = instrucciones or tema_cuaderno or estado["pregunta"]
    else:
        query = estado["pregunta"]

    # En modo cuaderno usamos un umbral mas bajo: el usuario pregunta sobre su
    # propio contenido descargado y las consultas pueden ser tangenciales.
    umbral = SIMILITUD_NOTEBOOK if notebook_id else SIMILITUD_MINIMA
    chunks = recuperador.recuperar(query, [], k=k, min_similitud=umbral)

    detalle = []
    for c in chunks:
        sim    = c.metadata.get("_similitud", "?")
        titulo = c.metadata.get("episodio_titulo", "sin titulo")[:60]
        detalle.append(f"  sim={sim}  {titulo}")

    logs_rec = [f"[recuperar] query='{query}' → {len(chunks)} chunks (k={k}, umbral={SIMILITUD_MINIMA})"]
    if detalle:
        logs_rec.extend(detalle)
    elif len(chunks) == 0:
        logs_rec.append("  (ninguno supero el umbral de similitud)")

    modo = f"cuaderno (umbral={umbral})" if notebook_id else f"global (umbral={umbral})"
    logs_rec[0] = f"[recuperar] query='{query}' → {len(chunks)} chunks (k={k}, {modo})"

    return {
        "chunks": chunks,
        "logs":   logs_rec,
    }


def nodo_generar_respuesta(estado: dict) -> dict:
    """
    Sintetiza una respuesta en prosa a partir de los chunks recuperados.
    Usa AgenteGenerador de agentes_clasico (temp=0.3).
    """
    from agentes.generador import AgenteGenerador
    generador = _get("generador", AgenteGenerador)

    resultado = generador.generar(estado["pregunta"], estado["chunks"])

    return {
        "respuesta": resultado["respuesta"],
        "fuentes":   resultado["fuentes"],
        "logs":      [f"[generar_respuesta] Respuesta generada ({resultado['num_chunks']} chunks)"],
    }


def nodo_generar_guia(estado: dict) -> dict:
    """
    Genera el recurso de aprendizaje solicitado (tarjetas, resumen o test)
    a partir de los chunks recuperados.

    El tipo se lee de estado["tipo_recurso"]. Si no viene informado, usa "resumen".
    - resumen  : texto estructurado → se almacena en "respuesta"
    - tarjetas : lista [{frente, dorso}] → se almacena en "contenido_recurso"
    - test     : lista [{pregunta, opciones, correcta, explicacion}] → "contenido_recurso"
    """
    from agentes.generador_aprendizaje import AgenteGeneradorAprendizaje
    from agentes.validador_aprendizaje import AgenteValidadorAprendizaje
    generador  = _get("generador_aprendizaje",  AgenteGeneradorAprendizaje)
    validador  = _get("validador_aprendizaje",   AgenteValidadorAprendizaje)

    tipo          = estado.get("tipo_recurso")          or "resumen"
    instrucciones = estado.get("instrucciones_recurso") or ""

    # Usar el nombre del cuaderno como tema; evita pasar "hazme unas flashcards" al LLM
    tema_cuaderno = estado.get("tema_cuaderno", "").strip()
    tema = tema_cuaderno or estado["pregunta"]

    # Limitar chunks al generador: demasiado contexto hace que llama3.1:8b
    # devuelva respuesta vacia o JSON malformado
    MAX_CHUNKS_GENERADOR = 6
    chunks_gen = estado["chunks"][:MAX_CHUNKS_GENERADOR]

    resultado  = generador.generar(tema, chunks_gen, tipo, instrucciones)
    validacion = validador.validar(tipo, resultado["contenido"])
    contenido  = validacion["contenido_corregido"]

    if tipo == "resumen":
        respuesta         = contenido if isinstance(contenido, str) else str(contenido)
        contenido_recurso = []
    else:
        respuesta         = f"[{tipo}]"   # placeholder; el frontend usa contenido_recurso
        contenido_recurso = contenido if isinstance(contenido, list) else []

    return {
        "respuesta":         respuesta,
        "contenido_recurso": contenido_recurso,
        "fuentes":           resultado["fuentes"],
        "puntuacion":        5 if contenido else 1,
        "es_valida":         bool(contenido),
        "logs":              [f"[generar_guia] Recurso '{tipo}' generado ({len(contenido_recurso) if contenido_recurso else 'texto'})"],
    }


def nodo_validar(estado: dict) -> dict:
    """
    Evalua la calidad de la respuesta con el LLM (temp=0).
    Primero ejecuta checks rapidos sin LLM (respuesta vacia, corta, sin-info).
    """
    from agentes.validador import AgenteValidador
    validador = _get("validador", AgenteValidador)

    evaluacion = validador.validar(estado["pregunta"], estado["respuesta"])

    return {
        "puntuacion":       evaluacion["puntuacion"],
        "es_valida":        evaluacion["es_valida"],
        "motivo_validacion": evaluacion["motivo"],
        "logs": [
            f"[validar] Puntuacion: {evaluacion['puntuacion']}/5 "
            f"({'valida' if evaluacion['es_valida'] else 'invalida'}) "
            f"— {evaluacion['motivo']}"
        ],
    }


def nodo_reintento(estado: dict) -> dict:
    """
    Logica pura sin LLM. Incrementa el contador de reintentos y
    aumenta k para recuperar mas chunks en el siguiente intento.
    """
    nuevo_reintentos = estado["num_reintentos"] + 1
    nueva_k          = estado["k_actual"] + INCREMENTO_K

    return {
        "num_reintentos": nuevo_reintentos,
        "k_actual":       nueva_k,
        "logs": [
            f"[reintento] Reintento {nuevo_reintentos}/{MAX_REINTENTOS} "
            f"con k={nueva_k}"
        ],
    }


def nodo_fallback(estado: dict) -> dict:
    """
    Ultimo recurso: responde con una nota explicando que no hay
    informacion disponible. No usa LLM para evitar alucinaciones.
    """
    if estado.get("notebook_id"):
        respuesta = (
            "No encontre informacion suficiente sobre esto en los videos descargados "
            "en este cuaderno. Puedes descargar mas episodios sobre el tema para "
            "ampliar el contenido disponible."
        )
    else:
        respuesta = (
            "No encontre informacion suficiente sobre este tema en los podcasts "
            "disponibles, ni en los episodios que intente incorporar automaticamente. "
            "Te recomiendo buscar directamente en fuentes especializadas sobre este tema."
        )

    return {
        "respuesta": respuesta,
        "fuentes":   [],
        "logs":      ["[fallback] Respuesta de fallback generada"],
    }


def nodo_extractor(estado: dict) -> dict:
    """
    Extrae la tematica real de la pregunta y genera una query optimizada
    para buscar episodios en YouTube.
    Usa AgenteExtractor de agentes_clasico (temp=0).
    """
    from agentes.extractor import AgenteExtractor
    extractor = _get("extractor", AgenteExtractor)

    # En aprendizaje, si la pregunta es solo un request de recurso ("hazme unas flashcards"),
    # usar el nombre del cuaderno como tema base para YouTube.
    # En informacion, siempre usar la pregunta original para que la query sea relevante.
    if estado.get("intencion") == "aprendizaje":
        texto_base = estado.get("tema_cuaderno", "").strip() or estado["pregunta"]
    else:
        texto_base = estado["pregunta"]
    extraccion = extractor.extraer(texto_base)
    tematica   = extraccion["tematica"]
    query      = extraccion["query"]

    return {
        "tematica_nueva": tematica,
        "query_youtube":  query,
        "logs": [
            f"[extractor] Tematica: '{tematica}' | "
            f"Query YouTube: '{query}'"
        ],
    }


def nodo_buscar_youtube(estado: dict) -> dict:
    """
    Busca episodios en YouTube usando la query del extractor.
    Filtra por duracion (10-90 min). Devuelve hasta 3 URLs.
    """
    from agentes.buscador_youtube import AgenteBuscadorYouTube
    buscador = _get("buscador_youtube", AgenteBuscadorYouTube)

    _notificar_usuario("Buscando episodios en YouTube...")
    urls = buscador.buscar(estado["query_youtube"], n=3)

    if not urls:
        _notificar_usuario("No se encontraron episodios en YouTube.")

    return {
        "url_incorporar": urls,
        "logs": [f"[buscar_youtube] {len(urls)} URLs encontradas"],
    }


def nodo_incorporar(estado: dict) -> dict:
    """
    Descarga, transcribe e ingesta cada URL en el vectorstore.
    Tras la ingesta invalida el cache del recuperador para que
    nodo_recuperar cargue el vectorstore actualizado.
    """
    from agentes.incorporador import AgenteIncorporador
    incorporador = _get("incorporador", AgenteIncorporador)

    urls      = estado.get("url_incorporar", [])
    tematica  = estado.get("tematica_nueva", "general")
    logs_paso = [f"[incorporar] Iniciando incorporacion de {len(urls)} episodios"]

    notebook_id = estado.get("notebook_id", "")
    vs_path     = estado.get("vectorstore_path_notebook") or None

    for i, url in enumerate(urls, 1):
        _notificar_usuario(f"Procesando episodio {i}/{len(urls)} (descarga + transcripcion, puede tardar varios minutos)...")
        try:
            resultado = incorporador.incorporar(
                url, tematica,
                callback=_notificar_usuario,
                vectorstore_path=vs_path,
            )
            if resultado["exito"]:
                _notificar_usuario(f"Episodio {i}/{len(urls)} listo: '{resultado['episodio']}'")
                logs_paso.append(
                    f"[incorporar] Episodio {i}/{len(urls)} listo: "
                    f"'{resultado['episodio']}' ({resultado['num_chunks']} chunks)"
                )
            else:
                logs_paso.append(f"[incorporar] Episodio {i}/{len(urls)} fallido: {resultado.get('mensaje','')}")
        except Exception as e:
            logs_paso.append(f"[incorporar] Error en episodio {i}/{len(urls)}: {e}")

    # Invalidar el recuperador del cuaderno para que recargue el vectorstore actualizado
    cache_key = f"recuperador_{notebook_id}" if notebook_id else "recuperador"
    _agentes.pop(cache_key, None)
    logs_paso.append(f"[incorporar] Cache '{cache_key}' invalidado — recarga en el siguiente nodo")

    return {
        "busqueda_automatica": True,
        "logs": logs_paso,
    }


def nodo_proponer_descarga(estado: dict) -> dict:
    """
    Cuaderno vacio + intencion informacion: extrae la tematica de la pregunta
    y propone al usuario descargar episodios de YouTube.
    El frontend muestra botones Si/No; si el usuario acepta, reenvía la pregunta
    original con forzar_incorporar=true para arrancar el pipeline de descarga.
    """
    from agentes.extractor import AgenteExtractor
    extractor  = _get("extractor", AgenteExtractor)
    extraccion = extractor.extraer(estado["pregunta"])
    tematica   = extraccion["tematica"]
    query      = extraccion["query"]

    respuesta = (
        f"No tengo información sobre '{tematica}' en los videos de este cuaderno. "
        "¿Quieres que busque y descargue episodios de YouTube relacionados con este tema? (Puede tardar varios minutos)"
    )
    return {
        "respuesta":          respuesta,
        "fuentes":            [],
        "tematica_nueva":     tematica,
        "query_youtube":      query,
        "solicitar_descarga": True,
        "logs": [f"[proponer_descarga] Sin chunks — proponiendo descarga de '{tematica}'"],
    }


# ─── Aristas condicionales ────────────────────────────────────────────────────

def decidir_tras_analizar(estado: dict) -> str:
    """
    Despues de clasificar la intencion:
    - "conversacion"    -> respuesta directa del LLM, sin RAG
    - "incorporar"      -> usuario pide explicitamente descargar videos -> extractor
    - "sin_informacion" -> buscar en YouTube directamente
    - cualquier otra    -> recuperar del vectorstore primero
    """
    if estado["intencion"] == "conversacion":
        return "respuesta_directa"
    if estado["intencion"] in ("incorporar", "sin_informacion"):
        # Si ya tenemos la URL (detectada en el mensaje), saltar extractor y buscador
        if estado.get("url_incorporar"):
            return "incorporar"
        return "extractor"
    return "recuperar"


def decidir_tras_recuperar(estado: dict) -> str:
    """
    Despues de recuperar chunks:

    Modo cuaderno (notebook_id):
      - informacion: responder siempre con lo que haya (sin YouTube)
      - aprendizaje: igual, salvo que el cuaderno este completamente vacio
                     (sin vectorstore) en cuyo caso si se permite YouTube

    Modo global:
      - aprendizaje: menos de MIN_CHUNKS_APRENDIZAJE y sin busqueda previa -> YouTube
      - informacion: sin chunks -> YouTube
    """
    notebook_id = estado.get("notebook_id", "")
    intencion   = estado["intencion"]

    if notebook_id:
        if intencion == "aprendizaje":
            vs_path        = estado.get("vectorstore_path_notebook", "")
            notebook_vacio = not vs_path or not os.path.exists(vs_path)
            if notebook_vacio and not estado["busqueda_automatica"]:
                return "extractor"
        if not estado["chunks"]:
            if intencion == "informacion":
                return "proponer_descarga"
            return "fallback"   # incorporar o aprendizaje sin chunks: descarga fallida
        return "generar_guia" if intencion == "aprendizaje" else "generar_respuesta"

    # Modo global
    if intencion == "aprendizaje":
        if len(estado["chunks"]) < MIN_CHUNKS_APRENDIZAJE and not estado["busqueda_automatica"]:
            return "extractor"
        return "generar_guia"
    if not estado["chunks"]:
        return "extractor"
    return "generar_respuesta"


def decidir_tras_validar(estado: dict) -> str:
    """
    Despues de validar la respuesta:
    - respuesta valida                              -> fin del grafo
    - reintentos disponibles                        -> ampliar k y volver a recuperar
    - reintentos agotados + puntuacion muy baja
      y sin busqueda previa en YouTube              -> extractor (busqueda automatica)
    - reintentos agotados + puntuacion aceptable    -> fallback
    """
    if estado["es_valida"]:
        return END
    if estado["num_reintentos"] < MAX_REINTENTOS:
        return "reintento"
    # En modo cuaderno no se dispara YouTube automaticamente para informacion:
    # el usuario pregunta sobre su contenido descargado, no quiere nuevas descargas.
    if not estado.get("notebook_id") and not estado["busqueda_automatica"]:
        return "extractor"
    return "fallback"


def decidir_tras_generar_guia(estado: dict) -> str:
    """
    Despues de generar el recurso de aprendizaje:
    - tarjetas / test con contenido  -> fin del grafo (la calidad ya la valido AgenteValidadorAprendizaje)
    - tarjetas / test sin contenido  -> reintento (JSON mal parseado) o fallback si se agotaron
    - resumen                        -> nodo_validar para comprobar calidad del texto
    """
    tipo = estado.get("tipo_recurso", "resumen")
    if tipo in ("tarjetas", "test"):
        if estado.get("contenido_recurso"):
            return END
        if estado["num_reintentos"] < MAX_REINTENTOS:
            return "reintento"
        return "fallback"
    return "validar"


def nodo_confirmacion(estado: dict) -> dict:
    """
    Respuesta simple tras descarga directa de URL: confirma al usuario
    que el video esta listo sin hacer busqueda en el RAG.
    """
    tema = estado.get("tema_cuaderno", "").strip()
    contexto = f" sobre '{tema}'" if tema else ""
    respuesta = (
        f"Video descargado e indexado correctamente{contexto}. "
        "Ya puedes hacerme preguntas sobre su contenido: de que trata, "
        "puntos clave, resumenes, tarjetas de estudio, etc."
    )
    return {
        "respuesta":  respuesta,
        "fuentes":    [],
        "puntuacion": 5,
        "es_valida":  True,
        "logs":       ["[confirmacion] Video incorporado, confirmacion enviada al usuario"],
    }


def decidir_tras_incorporar(estado: dict) -> str:
    """
    Tras incorporar:
    - Si el origen fue una URL directa del usuario -> confirmacion simple (sin RAG)
    - Si fue busqueda automatica (extractor+buscador) -> recuperar para generar respuesta
    """
    if _YOUTUBE_URL_RE.search(estado.get("pregunta", "")):
        return "confirmacion"
    return "recuperar"
