"""
Agente Incorporador
===================
Pipeline completo para incorporar nuevos episodios de YouTube al sistema RAG.

Fases:
  1. Descarga      -> yt-dlp descarga el audio a un directorio temporal
  2. Transcripcion -> WhisperX transcribe + alinea + diariza el audio
  3. Chunking      -> chunking hibrido (agrupacion por hablante + corte semantico)
  4. Enriquecimiento -> cruza chunks con metadatos obtenidos de yt-dlp
  5. Ingesta       -> actualiza vectorstore.pkl (np.vstack)
  6. Limpieza      -> elimina el directorio temporal con el audio

Acepta un callback opcional para notificar el progreso paso a paso.

Ejemplo de uso:
  incorporador = AgenteIncorporador()
  resultado = incorporador.incorporar("https://youtube.com/watch?v=...", "biologia")
  # resultado -> {"exito": True, "episodio": "...", "num_chunks": 87, "mensaje": "..."}
"""

import sys
import os
import json
import pickle
import shutil
import tempfile
import gc
import time

import numpy as np
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(BASE_DIR, "RAG"))

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

import yt_dlp

from rag_config import (
    LocalEmbeddings,
    EMBEDDING_MODEL,
)

VECTORSTORE_PATH_GLOBAL = os.path.join(BASE_DIR, "vectorstore.pkl")
MAX_CHARACTERS   = 800


class AgenteIncorporador:
    """
    Ejecuta el pipeline completo de descarga, transcripcion, chunking,
    enriquecimiento e ingesta para un episodio de YouTube dado.

    El modelo de embeddings se carga una sola vez en __init__.
    WhisperX se importa de forma diferida en _transcribir para no
    bloquear el arranque del servidor si no esta instalado.
    """

    def __init__(self):
        print("[Incorporador] Cargando modelo de embeddings...")
        self.embeddings = LocalEmbeddings()
        self.modelo_chunking = self.embeddings.model
        print("[Incorporador] Listo.")

    # ─────────────────────────────────────────────────────────────────
    # Metodo publico principal
    # ─────────────────────────────────────────────────────────────────

    def incorporar(self, url: str, tematica: str = "usuario", callback=None, vectorstore_path: str = None) -> dict:
        """
        Ejecuta el pipeline completo para la URL dada.

        Parametros:
          url      : URL del video de YouTube
          tematica : nombre de la tematica con la que indexar los chunks
          callback : funcion opcional f(mensaje: str) para notificar progreso

        Devuelve:
          {"exito": bool, "episodio": str, "num_chunks": int, "mensaje": str}
        """
        def notificar(msg):
            print(f"[Incorporador] {msg}")
            if callback:
                callback(msg)

        temp_dir = None
        try:
            notificar("Descargando audio de YouTube...")
            audio_path, metadata_yt, temp_dir = self._descargar(url)
            titulo = metadata_yt.get("title", url)
            notificar(f"Descargado: {titulo}")

            notificar("Transcribiendo (puede tardar varios minutos)...")
            segmentos = self._transcribir(audio_path, metadata_yt, tematica)
            notificar(f"Transcripcion completada: {len(segmentos)} segmentos")

            notificar("Aplicando chunking hibrido...")
            chunks = self._chunkear(segmentos, tematica)
            notificar(f"Chunking completado: {len(chunks)} chunks")

            notificar("Enriqueciendo con metadatos del episodio...")
            documentos = self._enriquecer(chunks, metadata_yt, tematica)

            notificar("Indexando en vectorstore...")
            num_chunks = self._ingestar(documentos, vectorstore_path=vectorstore_path)
            notificar(f"Indexacion completada: {num_chunks} chunks añadidos")

            return {
                "exito":      True,
                "episodio":   titulo,
                "num_chunks": num_chunks,
                "mensaje":    f"Episodio incorporado correctamente con {num_chunks} chunks.",
            }

        except Exception as e:
            print(f"[Incorporador] Error: {e}")
            return {
                "exito":      False,
                "episodio":   url,
                "num_chunks": 0,
                "mensaje":    f"Error durante la incorporacion: {e}",
            }

        finally:
            if temp_dir and os.path.exists(temp_dir):
                self._limpiar_audio(temp_dir)

    # ─────────────────────────────────────────────────────────────────
    # Fase 1: Descarga
    # ─────────────────────────────────────────────────────────────────

    def _descargar(self, url: str) -> tuple:
        temp_dir = tempfile.mkdtemp(prefix="incorporador_")

        opciones = {
            "format":      "bestaudio/best",
            "outtmpl":     os.path.join(temp_dir, "%(id)s.%(ext)s"),
            "quiet":       True,
            "no_warnings": True,
            "noplaylist":  True,
        }

        with yt_dlp.YoutubeDL(opciones) as ydl:
            info = ydl.extract_info(url, download=True)

        archivos = [
            f for f in os.listdir(temp_dir)
            if not f.endswith(".part") and not f.endswith(".json")
        ]

        if not archivos:
            raise FileNotFoundError("yt-dlp no descargo ningún archivo de audio.")

        audio_path = os.path.join(temp_dir, archivos[0])
        return audio_path, info, temp_dir

    # ─────────────────────────────────────────────────────────────────
    # Fase 2: Transcripcion + diarizacion (WhisperX)
    # ─────────────────────────────────────────────────────────────────

    def _transcribir(self, audio_path: str, metadata: dict, tematica: str) -> list:
        import subprocess
        import tempfile

        helper = os.path.join(BASE_DIR, "agentes_clasico", "_transcribir_helper.py")
        python_transcripcion = os.path.join(BASE_DIR, "entorno_transcripcion", "Scripts", "python.exe")

        if not os.path.isfile(python_transcripcion):
            raise RuntimeError(
                f"No se encontro entorno_transcripcion en {python_transcripcion}. "
                "Ejecuta setup_entorno_transcripcion.ps1 primero."
            )

        tmp_fd, salida_json = tempfile.mkstemp(suffix=".json")
        os.close(tmp_fd)

        try:
            print(f"[Incorporador] Lanzando subproceso de transcripcion...")
            proc = subprocess.run(
                [python_transcripcion, helper, audio_path, tematica, salida_json],
                timeout=900,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Subproceso de transcripcion fallo (codigo {proc.returncode})")

            with open(salida_json, "r", encoding="utf-8") as f:
                segmentos = json.load(f)

            print(f"[Incorporador] {len(segmentos)} segmentos transcritos")
            return segmentos

        finally:
            if os.path.exists(salida_json):
                os.unlink(salida_json)

    # ─────────────────────────────────────────────────────────────────
    # Fase 3: Chunking hibrido
    # ─────────────────────────────────────────────────────────────────

    def _chunkear(self, segmentos: list, tematica: str) -> list:
        bloques = self._agrupar_por_hablante(segmentos)

        chunks = []
        for bloque in bloques:
            if len(bloque["text"]) <= MAX_CHARACTERS:
                chunks.append({
                    "speaker":  bloque["speaker"],
                    "source":   bloque["source"],
                    "tematica": tematica,
                    "start":    bloque["start"],
                    "end":      bloque["end"],
                    "text":     bloque["text"],
                })
            else:
                chunks.extend(self._dividir_semanticamente(bloque, tematica))

        return chunks

    def _agrupar_por_hablante(self, segmentos: list) -> list:
        if not segmentos:
            return []

        bloques = []
        bloque = {
            "speaker":   segmentos[0]["speaker"],
            "start":     segmentos[0]["start"],
            "end":       segmentos[0]["end"],
            "text":      segmentos[0]["text"],
            "source":    segmentos[0].get("source", ""),
            "tematica":  segmentos[0].get("tematica", ""),
            "segmentos": [segmentos[0]],
        }

        for seg in segmentos[1:]:
            mismo_hablante = seg["speaker"] == bloque["speaker"]
            cabe_en_bloque = len(bloque["text"]) + len(seg["text"]) + 1 <= MAX_CHARACTERS
            if mismo_hablante and cabe_en_bloque:
                bloque["text"] += " " + seg["text"]
                bloque["end"] = seg["end"]
                bloque["segmentos"].append(seg)
            else:
                bloques.append(bloque)
                bloque = {
                    "speaker":   seg["speaker"],
                    "start":     seg["start"],
                    "end":       seg["end"],
                    "text":      seg["text"],
                    "source":    seg.get("source", ""),
                    "tematica":  seg.get("tematica", ""),
                    "segmentos": [seg],
                }

        bloques.append(bloque)
        return bloques

    def _dividir_semanticamente(self, bloque: dict, tematica: str) -> list:
        segmentos = bloque["segmentos"]

        if len(segmentos) < 3:
            return [{
                "speaker":  bloque["speaker"],
                "source":   bloque["source"],
                "tematica": tematica,
                "start":    bloque["start"],
                "end":      bloque["end"],
                "text":     bloque["text"],
            }]

        textos     = [seg["text"] for seg in segmentos]
        embeddings = self.modelo_chunking.encode(textos, normalize_embeddings=True)

        similitudes = [
            float(np.dot(embeddings[i], embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ]

        media  = float(np.mean(similitudes))
        std    = float(np.std(similitudes))
        umbral = media - 1.5 * std

        puntos_corte = [
            i + 1 for i, sim in enumerate(similitudes) if sim < umbral
        ]

        sub_chunks = []
        inicio = 0
        for corte in puntos_corte + [len(segmentos)]:
            grupo = segmentos[inicio:corte]
            if grupo:
                sub_chunks.append({
                    "speaker":  bloque["speaker"],
                    "source":   bloque["source"],
                    "tematica": tematica,
                    "start":    grupo[0]["start"],
                    "end":      grupo[-1]["end"],
                    "text":     " ".join(seg["text"] for seg in grupo),
                })
            inicio = corte

        return sub_chunks

    # ─────────────────────────────────────────────────────────────────
    # Fase 4: Enriquecimiento con metadatos yt-dlp
    # ─────────────────────────────────────────────────────────────────

    def _enriquecer(self, chunks: list, metadata_yt: dict, tematica: str) -> list:
        documentos = []
        for i, chunk in enumerate(chunks):
            documentos.append({
                "content": chunk["text"],
                "metadata": {
                    "podcast":              metadata_yt.get("channel") or metadata_yt.get("uploader", ""),
                    "episodio_id":          metadata_yt.get("id", ""),
                    "episodio_titulo":      metadata_yt.get("title", ""),
                    "episodio_descripcion": metadata_yt.get("description", ""),
                    "episodio_url":         metadata_yt.get("webpage_url", ""),
                    "fecha_publicacion":    metadata_yt.get("upload_date", ""),
                    "duracion_episodio":    metadata_yt.get("duration", 0),
                    "tags":                 metadata_yt.get("tags", []),
                    "tematica":             tematica,
                    "source":               chunk.get("source", ""),
                    "speaker":              chunk.get("speaker", ""),
                    "start":                chunk.get("start", 0.0),
                    "end":                  chunk.get("end", 0.0),
                    "chunk_index":          i,
                },
            })
        return documentos

    # ─────────────────────────────────────────────────────────────────
    # Fase 5: Ingesta incremental
    # ─────────────────────────────────────────────────────────────────

    def _ingestar(self, documentos: list, vectorstore_path: str = None) -> int:
        vs_path   = vectorstore_path or VECTORSTORE_PATH_GLOBAL
        textos    = [doc["content"] for doc in documentos]
        metadatas = [doc["metadata"] for doc in documentos]

        nuevos_embeddings = np.array(
            self.embeddings.embed_documents(textos), dtype=np.float32
        )

        if os.path.exists(vs_path):
            with open(vs_path, "rb") as f:
                vs = pickle.loads(f.read())
            vs["documents"]  = vs["documents"] + textos
            vs["metadatas"]  = vs["metadatas"]  + metadatas
            vs["embeddings"] = np.vstack([vs["embeddings"], nuevos_embeddings])
        else:
            vs = {
                "documents":  textos,
                "metadatas":  metadatas,
                "embeddings": nuevos_embeddings,
            }

        with open(vs_path, "wb") as f:
            pickle.dump(vs, f)

        print(f"[Incorporador] {vs_path} actualizado: {len(vs['documents'])} chunks totales")

        return len(documentos)

    # ─────────────────────────────────────────────────────────────────
    # Utilidades
    # ─────────────────────────────────────────────────────────────────

    def _limpiar_audio(self, temp_dir: str) -> None:
        # Liberar referencias de torch/whisperx antes de intentar borrar en Windows
        gc.collect()
        for intento in range(5):
            try:
                shutil.rmtree(temp_dir)
                print(f"[Incorporador] Directorio temporal eliminado: {temp_dir}")
                return
            except Exception as e:
                if intento < 4:
                    time.sleep(1)
                else:
                    print(f"[Incorporador] No se pudo limpiar {temp_dir} tras 5 intentos: {e}")


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    incorporador = AgenteIncorporador()

    url      = "https://www.youtube.com/watch?v=RsdQQmqxNgc"
    tematica = "usuario"

    print("=" * 60)
    print("  TEST DEL AGENTE INCORPORADOR")
    print("=" * 60)
    print(f"\nURL      : {url}")
    print(f"Tematica : {tematica}\n")

    def progreso(msg):
        print(f"  >> {msg}")

    resultado = incorporador.incorporar(url, tematica, callback=progreso)

    print("\n" + "=" * 60)
    print(f"Exito      : {resultado['exito']}")
    print(f"Episodio   : {resultado['episodio']}")
    print(f"Chunks     : {resultado['num_chunks']}")
    print(f"Mensaje    : {resultado['mensaje']}")
