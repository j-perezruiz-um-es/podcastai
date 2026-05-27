"""
Consulta RAG para TFG - Podcasts
=================================
Conecta con ChromaDB y Llama 3.1 8B (Ollama) para responder
preguntas sobre el contenido de los podcasts.

Adaptado a langchain >= 1.2 usando LCEL (LangChain Expression Language)
en vez del deprecado RetrievalQA.

Uso:
  python rag_query.py             # Modo interactivo
  python rag_query.py --test      # Ejecutar queries de prueba predefinidas
"""

import argparse
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from rag_config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    TOP_K,
    LocalEmbeddings,
)


def formatear_contexto(docs):
    """
    Toma los documentos recuperados por el retriever y los formatea
    como texto para inyectar en el prompt del LLM.
    """
    contexto_partes = []
    for i, doc in enumerate(docs):
        meta = doc.metadata
        parte = (
            f"[Fuente {i+1}]\n"
            f"Episodio: {meta.get('episodio_titulo', 'N/A')}\n"
            f"Podcast: {meta.get('podcast', 'N/A')}\n"
            f"Speaker: {meta.get('speaker', 'N/A')}\n"
            f"Tiempo: {meta.get('start', '?')}s - {meta.get('end', '?')}s\n"
            f"Texto: {doc.page_content}\n"
        )
        contexto_partes.append(parte)
    return "\n---\n".join(contexto_partes)


def crear_chain():
    """
    Crea el chain de RAG usando LCEL:
    Pregunta -> Retriever -> Formatear contexto -> Prompt -> LLM -> Respuesta
    """
    embeddings = LocalEmbeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
    )

    prompt = ChatPromptTemplate.from_template(
        """Eres un asistente experto que sintetiza información extraída de podcasts.
    Tu objetivo es dar una respuesta completa, coherente y bien estructurada a la pregunta del usuario,
    integrando la información de todos los fragmentos disponibles como si fuera un único conocimiento.

    NO menciones en el cuerpo de la respuesta de qué episodio o hablante proviene cada idea.
    Escribe en prosa fluida, como si fuera un artículo de divulgación.
    Al final de la respuesta, incluye una sección breve titulada 'Fuentes consultadas'
    donde listes los episodios y podcasts de los que proviene la información.

    Si la información de los fragmentos es insuficiente o contradictoria, indícalo al final.

    Contexto extraído de los podcasts:
    {context}

    Pregunta del usuario: {question}

    Respuesta:"""
    )

    # Chain con LCEL
    chain = (
        {
            "context": retriever | formatear_contexto,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def mostrar_fuentes(docs):
    """Muestra las fuentes (chunks) que se usaron para generar la respuesta."""
    print("\n📎 Fuentes utilizadas:")
    print("─" * 60)
    for i, doc in enumerate(docs):
        meta = doc.metadata
        print(f"\n  [{i+1}] Episodio: {meta.get('episodio_titulo', 'N/A')}")
        print(f"      Podcast: {meta.get('podcast', 'N/A')}")
        print(f"      Speaker: {meta.get('speaker', 'N/A')}")
        print(f"      Tiempo:  {meta.get('start', '?')}s - {meta.get('end', '?')}s")
        print(f"      Texto:   {doc.page_content[:150]}...")


def ejecutar_query(chain, retriever, pregunta):
    """Ejecuta una query y muestra la respuesta con sus fuentes."""
    docs = retriever.invoke(pregunta)
    respuesta = chain.invoke(pregunta)

    print("💬 Respuesta:")
    print("─" * 60)
    print(respuesta)

    mostrar_fuentes(docs)


def modo_interactivo(chain, retriever):
    """Modo consulta interactivo."""
    print("═" * 60)
    print("  MODO CONSULTA - RAG de Podcasts")
    print("  Escribe tu pregunta o 'salir' para terminar")
    print("═" * 60)

    while True:
        print()
        pregunta = input("🎙️ Tu pregunta: ").strip()

        if pregunta.lower() in ["salir", "exit", "quit", "q"]:
            print("\n👋 ¡Hasta luego!")
            break

        if not pregunta:
            continue

        try:
            print("🔍 Buscando en los podcasts...\n")
            ejecutar_query(chain, retriever, pregunta)
        except Exception as e:
            print(f"❌ Error: {e}")
            print("   Asegúrate de que Ollama está corriendo con el modelo cargado.")


def modo_test(chain, retriever):
    """Ejecuta queries de prueba predefinidas para validar el RAG."""
    queries_test = [
        "¿Qué es el estrés según el podcast?",
        "¿Qué síntomas físicos produce el estrés?",
        "¿Quién fue Hans Selye y qué descubrió?",
        "¿Qué relación hay entre el estrés y el sistema inmunitario?",
        "¿Qué sustancias libera el cuerpo cuando estamos estresados?",
    ]

    print("═" * 60)
    print("  MODO TEST - Queries de validación")
    print("═" * 60)

    for i, query in enumerate(queries_test):
        print(f"\n{'─' * 60}")
        print(f"📝 Test {i+1}/{len(queries_test)}: {query}")
        print("─" * 60)

        try:
            ejecutar_query(chain, retriever, query)
        except Exception as e:
            print(f"❌ Error: {e}")

    print(f"\n{'═' * 60}")
    print("  Tests completados!")
    print("═" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consulta RAG de Podcasts")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Ejecutar queries de prueba predefinidas",
    )

    args = parser.parse_args()

    print("⏳ Inicializando RAG...")
    chain, retriever = crear_chain()
    print("✅ RAG listo!\n")

    if args.test:
        modo_test(chain, retriever)
    else:
        modo_interactivo(chain, retriever)