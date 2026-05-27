"""
Ingesta de documentos para TFG - Podcasts
==========================================
Lee los JSONs enriquecidos de rag_ready/ y genera dos cosas:
  1. vectorstore.pkl  — fichero con todos los embeddings + documentos + metadata
                        que usa el Agente Recuperador para buscar por similitud.
  2. ChromaDB         — base de datos vectorial (opcional, para rag_query.py).

El fichero vectorstore.pkl es el que realmente usan los agentes.
ChromaDB solo se mantiene para compatibilidad con rag_query.py.

Uso:
  python rag_ingest.py
"""

import json
import os
import pickle
import numpy as np
import chromadb
from rag_config import (
    RAG_READY_DIR,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    LocalEmbeddings,
)

# Ruta donde se guarda el índice vectorial propio (junto a chroma_db/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORSTORE_PATH = os.path.join(BASE_DIR, "vectorstore.pkl")


def cargar_documentos():
    """Lee todos los JSONs de rag_ready/ y sus subdirectorios, devuelve lista plana."""
    documentos = []
    archivos_encontrados = []

    for raiz, _, ficheros in os.walk(RAG_READY_DIR):
        for fichero in ficheros:
            if fichero.endswith("_rag_ready.json"):
                archivos_encontrados.append(os.path.join(raiz, fichero))

    if not archivos_encontrados:
        print(f"No se encontraron archivos en {RAG_READY_DIR}")
        return documentos

    for ruta in archivos_encontrados:
        with open(ruta, "r", encoding="utf-8") as f:
            docs = json.load(f)
            documentos.extend(docs)

    return documentos


def preparar_metadata(metadata):
    """
    ChromaDB solo acepta metadata con valores de tipo str, int, float o bool.
    Convierte listas (como tags) a string y maneja valores None.
    """
    metadata_limpia = {}
    for key, value in metadata.items():
        if value is None:
            metadata_limpia[key] = ""
        elif isinstance(value, list):
            metadata_limpia[key] = ", ".join(str(v) for v in value)
        else:
            metadata_limpia[key] = value
    return metadata_limpia


def guardar_vectorstore(documentos, embeddings_modelo):
    """
    Genera los embeddings de todos los documentos y los guarda en vectorstore.pkl.

    El fichero contiene un diccionario con:
      - "documents" : lista de textos (content de cada chunk)
      - "metadatas" : lista de dicts con metadata de cada chunk
      - "embeddings": array numpy de shape (n_docs, embedding_dim)

    Este fichero lo usa el Agente Recuperador para hacer búsqueda por similitud
    sin depender de ChromaDB.
    """
    print(f"Generando embeddings para {len(documentos)} documentos...")

    textos = [doc["content"] for doc in documentos]
    metadatas = [doc["metadata"] for doc in documentos]

    # Generamos todos los embeddings en un solo batch (más eficiente)
    embeddings_array = np.array(embeddings_modelo.embed_documents(textos), dtype=np.float32)

    vectorstore = {
        "documents": textos,
        "metadatas": metadatas,
        "embeddings": embeddings_array,
    }

    with open(VECTORSTORE_PATH, "wb") as f:
        pickle.dump(vectorstore, f)

    print(f"Vectorstore guardado en: {VECTORSTORE_PATH}")
    print(f"  Shape embeddings: {embeddings_array.shape}")


def ingestar_chromadb(documentos, embeddings_modelo):
    """
    Inserta los documentos en ChromaDB (para compatibilidad con rag_query.py).
    Si falla, lo avisa pero no interrumpe el proceso.
    """
    try:
        cliente = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        coleccion = cliente.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        BATCH_SIZE = 50
        total = len(documentos)

        for i in range(0, total, BATCH_SIZE):
            lote = documentos[i : i + BATCH_SIZE]

            ids, textos, metadatas = [], [], []
            for j, doc in enumerate(lote):
                ep_id = doc["metadata"].get("episodio_id", "unknown")
                chunk_idx = doc["metadata"].get("chunk_index", j)
                ids.append(f"{ep_id}_chunk_{chunk_idx}")
                textos.append(doc["content"])
                metadatas.append(preparar_metadata(doc["metadata"]))

            embs = embeddings_modelo.embed_documents(textos)
            coleccion.upsert(ids=ids, documents=textos, embeddings=embs, metadatas=metadatas)

            print(f"  ChromaDB: {min(i + BATCH_SIZE, total)}/{total}...")

        print(f"ChromaDB: {total} documentos insertados en {CHROMA_PERSIST_DIR}")

    except Exception as e:
        print(f"Aviso: ChromaDB fallo ({e}). Los agentes usaran vectorstore.pkl igualmente.")


def ingestar():
    """Pipeline de ingesta completo."""
    print("Cargando modelo de embeddings...")
    embeddings = LocalEmbeddings()

    print("Cargando documentos enriquecidos...")
    documentos = cargar_documentos()

    if not documentos:
        return

    print(f"Encontrados {len(documentos)} documentos\n")

    # Paso 1: Guardar vectorstore.pkl (usado por los agentes)
    guardar_vectorstore(documentos, embeddings)

    # Paso 2: Insertar en ChromaDB (usado por rag_query.py)
    print("\nInsertando en ChromaDB...")
    ingestar_chromadb(documentos, embeddings)

    print(f"\nIngesta completada!")
    print(f"  vectorstore.pkl : {VECTORSTORE_PATH}")
    print(f"  ChromaDB        : {CHROMA_PERSIST_DIR}")


if __name__ == "__main__":
    ingestar()
