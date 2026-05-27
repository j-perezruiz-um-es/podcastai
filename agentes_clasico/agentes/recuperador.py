"""
Agente Recuperador
==================
Segundo agente del pipeline. Recibe la pregunta del usuario y las temáticas
detectadas por el Clasificador, y realiza la búsqueda semántica usando
vectorstore.pkl (generado por rag_ingest.py).

Usa numpy para calcular la similitud coseno entre el embedding de la pregunta
y todos los embeddings precalculados, sin depender de ChromaDB.

Ejemplo de uso:
  recuperador = AgenteRecuperador()
  chunks = recuperador.recuperar(
      pregunta="¿Qué es la mecánica cuántica?",
      tematicas=["fisica"]
  )
"""

import sys
import os
import pickle

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))

from rag_config import TOP_K, LocalEmbeddings

VECTORSTORE_PATH_GLOBAL = os.path.join(BASE_DIR, "vectorstore.pkl")


class Chunk:
    """
    Clase simple que representa un fragmento recuperado.
    Tiene la misma interfaz que Document de LangChain
    (page_content + metadata) para que el Generador no necesite cambios.
    """
    def __init__(self, page_content: str, metadata: dict):
        self.page_content = page_content
        self.metadata = metadata


class AgenteRecuperador:
    """
    Agente responsable de buscar los chunks mas relevantes para la pregunta
    usando similitud coseno sobre embeddings numpy.

    vectorstore_path: ruta al fichero .pkl a usar. Si es None se usa el
    vectorstore global (vectorstore.pkl en la raiz del proyecto).
    Si el fichero no existe, el recuperador arranca en modo vacio y devuelve
    siempre [] hasta que el incorporador crea el fichero.
    """

    def __init__(self, vectorstore_path: str = None):
        self._vs_path = vectorstore_path or VECTORSTORE_PATH_GLOBAL
        print("[Recuperador] Cargando modelo de embeddings...")
        self.embeddings = LocalEmbeddings()

        if os.path.exists(self._vs_path):
            print(f"[Recuperador] Cargando vectorstore desde {self._vs_path}...")
            self._cargar_vectorstore()
        else:
            print(f"[Recuperador] Vectorstore no encontrado en {self._vs_path}, iniciando vacio.")
            self._init_vacio()

    def _init_vacio(self) -> None:
        self.documentos        = []
        self.metadatas         = []
        self.embeddings_matrix = np.empty((0, 768), dtype=np.float32)
        self._mtime            = None

    def _cargar_vectorstore(self) -> None:
        with open(self._vs_path, "rb") as f:
            vs = pickle.load(f)
        self.documentos        = vs["documents"]
        self.metadatas         = vs["metadatas"]
        self.embeddings_matrix = vs["embeddings"].astype(np.float32)
        self._mtime            = os.path.getmtime(self._vs_path)
        print(f"[Recuperador] Vectorstore cargado: {len(self.documentos)} chunks.")

    def _recargar_si_actualizado(self) -> None:
        """Recarga el vectorstore si el fichero fue modificado o creado desde la ultima carga."""
        if not os.path.exists(self._vs_path):
            return
        try:
            mtime = os.path.getmtime(self._vs_path)
            if self._mtime is None or mtime > self._mtime:
                print("[Recuperador] Vectorstore actualizado en disco, recargando...")
                self._cargar_vectorstore()
        except Exception as e:
            print(f"[Recuperador] No se pudo comprobar actualizacion: {e}")

    def recuperar(
        self,
        pregunta: str,
        tematicas: list[str],
        k: int = TOP_K,
        min_similitud: float = 0.0,
    ) -> list[Chunk]:
        """
        Busca los chunks más relevantes para la pregunta.

        Parámetros:
          pregunta      : texto original del usuario
          tematicas     : lista de temáticas (vacía = todo el corpus)
          k             : número máximo de chunks a devolver
          min_similitud : umbral mínimo de similitud coseno (0.0 = sin filtro).
                          Los chunks con similitud inferior se descartan.

        Devuelve:
          Lista de Chunk con page_content y metadata.
        """
        self._recargar_si_actualizado()

        if len(self.documentos) == 0:
            print("[Recuperador] Corpus vacio, devolviendo 0 chunks.")
            return []

        indices_validos = self._filtrar_por_tematica(tematicas)

        if not indices_validos:
            print("[Recuperador] Sin chunks para esas tematicas, buscando en todo el corpus.")
            indices_validos = list(range(len(self.documentos)))

        emb_pregunta = np.array(self.embeddings.embed_query(pregunta), dtype=np.float32)

        submatriz = self.embeddings_matrix[indices_validos]
        similitudes = submatriz @ emb_pregunta

        top_k_local = min(k, len(indices_validos))
        mejores_local = np.argpartition(similitudes, -top_k_local)[-top_k_local:]
        mejores_local = mejores_local[np.argsort(similitudes[mejores_local])[::-1]]

        chunks = []
        for idx_local in mejores_local:
            sim = float(similitudes[idx_local])
            idx_global = indices_validos[idx_local]
            if sim < min_similitud:
                break  # ordenados de mayor a menor: los siguientes tampoco superan el umbral
            chunks.append(Chunk(
                page_content=self.documentos[idx_global],
                metadata={**self.metadatas[idx_global], "_similitud": round(sim, 3)},
            ))

        return chunks

    def _filtrar_por_tematica(self, tematicas: list[str]) -> list[int]:
        if not tematicas:
            return list(range(len(self.documentos)))

        tematicas_set = set(tematicas)
        return [
            i for i, meta in enumerate(self.metadatas)
            if meta.get("tematica") in tematicas_set
        ]


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    recuperador = AgenteRecuperador()

    pregunta = "¿Que es la mecanica cuantica?"
    tematicas = ["fisica"]

    print("\n" + "=" * 60)
    print("  TEST DEL AGENTE RECUPERADOR")
    print("=" * 60)
    print(f"\nPregunta: {pregunta}")
    print(f"Tematicas: {tematicas}\n")

    chunks = recuperador.recuperar(pregunta, tematicas)

    for i, doc in enumerate(chunks):
        print(f"\n[Chunk {i+1}]")
        print(f"  Episodio : {doc.metadata.get('episodio_titulo', 'N/A')}")
        print(f"  Podcast  : {doc.metadata.get('podcast', 'N/A')}")
        print(f"  Tematica : {doc.metadata.get('tematica', 'N/A')}")
        print(f"  Texto    : {doc.page_content[:200]}...")
