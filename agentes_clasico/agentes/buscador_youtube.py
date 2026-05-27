"""
Agente Buscador YouTube
=======================
Busca episodios de podcast en YouTube usando yt-dlp y devuelve
una lista de URLs filtradas por duracion y tipo de contenido.

Criterios de filtrado:
  - Descarta directos y retransmisiones pasadas (live_status)
  - Duracion minima: 10 minutos (descarta clips cortos)
  - Duracion maxima: 180 minutos (descarta maratones y streams muy largos)

Se activa cuando el Orquestador no encuentra contenido relevante y necesita
incorporar nuevos episodios antes de activar el fallback.

Ejemplo de uso:
  buscador = AgenteBuscadorYouTube()
  urls = buscador.buscar("podcast fotosintesis biologia divulgacion español", n=3)
  # urls -> ["https://youtube.com/watch?v=...", ...]
"""

import sys
import os
import urllib.parse

import yt_dlp


DURACION_MINIMA = 10 * 60    # 10 minutos en segundos
DURACION_MAXIMA = 150 * 60   # 150 minutos en segundos

ESTADOS_LIVE = {"is_live", "post_live", "was_live"}

CANDIDATOS_FACTOR = 5


class AgenteBuscadorYouTube:
    """
    Busca episodios de podcast en YouTube con yt-dlp y filtra
    los resultados descartando directos y videos fuera del rango de duracion.
    """

    def buscar(self, query: str, n: int = 3) -> list:
        """
        Busca videos en YouTube con la query dada y devuelve hasta n URLs
        que cumplan los criterios de duracion y tipo de contenido.

        Parametros:
          query : cadena de busqueda (generada por AgenteExtractor)
          n     : numero maximo de URLs a devolver

        Devuelve:
          Lista de URLs de YouTube ordenadas por relevancia de busqueda.
          Puede devolver menos de n si no hay suficientes resultados validos.
          Devuelve lista vacia si yt-dlp falla o no encuentra nada.
        """
        print(f"[BuscadorYouTube] Buscando: '{query}' (max {n} resultados)")

        num_candidatos = n * CANDIDATOS_FACTOR

        url_busqueda = (
            "https://www.youtube.com/results?search_query="
            + urllib.parse.quote(query)
        )

        opciones = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
            "playlistend": num_candidatos,
        }

        try:
            with yt_dlp.YoutubeDL(opciones) as ydl:
                info = ydl.extract_info(url_busqueda, download=False)
        except Exception as e:
            print(f"[BuscadorYouTube] Error al buscar en YouTube: {e}")
            return []

        entradas = info.get("entries", []) if info else []
        if not entradas:
            print("[BuscadorYouTube] No se encontraron resultados.")
            return []

        urls_validas = []
        for entrada in entradas:
            if len(urls_validas) >= n:
                break

            video_id    = entrada.get("id", "")
            titulo      = entrada.get("title", "sin titulo")
            duracion    = entrada.get("duration")
            live_status = entrada.get("live_status") or ""
            url = (
                entrada.get("webpage_url")
                or (f"https://www.youtube.com/watch?v={video_id}" if video_id else None)
            )

            if not url:
                continue

            if live_status in ESTADOS_LIVE:
                print(f"[BuscadorYouTube] Descartado (directo/retransmision): {titulo}")
                continue

            if duracion is not None:
                if duracion < DURACION_MINIMA:
                    print(f"[BuscadorYouTube] Descartado ({duracion // 60} min, muy corto): {titulo}")
                    continue
                if duracion > DURACION_MAXIMA:
                    print(f"[BuscadorYouTube] Descartado ({duracion // 60} min, muy largo): {titulo}")
                    continue

            minutos = f"{duracion // 60} min" if duracion else "duracion desconocida"
            print(f"[BuscadorYouTube] Aceptado ({minutos}): {titulo}")
            urls_validas.append(url)

        print(f"[BuscadorYouTube] URLs validas encontradas: {len(urls_validas)}")
        return urls_validas


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    buscador = AgenteBuscadorYouTube()

    queries_prueba = [
        "champions league ganadores 2010 resumen español divulgacion",
        "podcast fotosintesis biologia divulgacion español",
        "podcast historia guerra fria divulgacion español",
    ]

    print("=" * 60)
    print("  TEST DEL AGENTE BUSCADOR YOUTUBE")
    print("=" * 60)

    for query in queries_prueba:
        print(f"\nQuery: '{query}'")
        urls = buscador.buscar(query, n=3)
        if urls:
            for i, url in enumerate(urls, 1):
                print(f"  {i}. {url}")
        else:
            print("  Sin resultados validos.")
        print("-" * 60)
