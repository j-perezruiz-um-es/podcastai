"""
grafo.py — Construccion y compilacion del grafo LangGraph
==========================================================
Define la topologia completa del grafo RAG con LangGraph.

Estructura del grafo:

  START → analizar_intencion
              │
              ├─(conversacion)──► respuesta_directa ──► END
              │
              ├─(sin_informacion)──► extractor ──► buscar_youtube ──► incorporar
              │                                                            │
              └─(informacion/aprendizaje)──► recuperar                    │
                                                │                         │
                                    ┌───────────┘◄────────────────────────┘
                                    │
                                    ├─(sin chunks)──► extractor (ver arriba)
                                    ├─(aprendizaje)──► generar_guia ──► validar
                                    └─(informacion)──► generar_respuesta ──► validar
                                                                              │
                                                              ┌───────────────┤
                                                              │               │
                                                           valida          invalida
                                                              │               │
                                                             END        ┌─────┤
                                                                        │     │
                                                                 reintentos  agotados
                                                                        │     │
                                                                   recuperar  ├─(puntuacion<=1)──► extractor
                                                                              └─(resto)──► fallback ──► END
"""

import sys
import os

LANGGRAPH_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR      = os.path.dirname(LANGGRAPH_DIR)
sys.path.append(os.path.join(BASE_DIR, "RAG"))

from langgraph.graph import StateGraph, END

from estado import EstadoRAG
from nodos import (
    nodo_analizar_intencion,
    nodo_respuesta_directa,
    nodo_recuperar,
    nodo_generar_respuesta,
    nodo_generar_guia,
    nodo_validar,
    nodo_reintento,
    nodo_fallback,
    nodo_extractor,
    nodo_buscar_youtube,
    nodo_incorporar,
    nodo_confirmacion,
    nodo_proponer_descarga,
    decidir_tras_analizar,
    decidir_tras_recuperar,
    decidir_tras_validar,
    decidir_tras_generar_guia,
    decidir_tras_incorporar,
)


def crear_grafo():
    """
    Construye y compila el StateGraph.
    Devuelve el grafo compilado listo para invocar con .invoke() o .stream().
    """
    g = StateGraph(EstadoRAG)

    # ── Registro de nodos ─────────────────────────────────────────────
    g.add_node("analizar_intencion",  nodo_analizar_intencion)
    g.add_node("respuesta_directa",   nodo_respuesta_directa)
    g.add_node("recuperar",           nodo_recuperar)
    g.add_node("generar_respuesta",   nodo_generar_respuesta)
    g.add_node("generar_guia",        nodo_generar_guia)
    g.add_node("validar",             nodo_validar)
    g.add_node("reintento",           nodo_reintento)
    g.add_node("fallback",            nodo_fallback)
    g.add_node("extractor",           nodo_extractor)
    g.add_node("buscar_youtube",      nodo_buscar_youtube)
    g.add_node("incorporar",          nodo_incorporar)
    g.add_node("confirmacion",        nodo_confirmacion)
    g.add_node("proponer_descarga",   nodo_proponer_descarga)

    # ── Punto de entrada ──────────────────────────────────────────────
    g.set_entry_point("analizar_intencion")

    # ── Aristas condicionales ─────────────────────────────────────────
    # analizar_intencion → recuperar | extractor
    g.add_conditional_edges("analizar_intencion", decidir_tras_analizar)

    # recuperar → generar_respuesta | generar_guia | extractor
    g.add_conditional_edges("recuperar", decidir_tras_recuperar)

    # validar → END | reintento | fallback
    g.add_conditional_edges("validar", decidir_tras_validar)

    # incorporar → recuperar (siempre)
    g.add_conditional_edges("incorporar", decidir_tras_incorporar)

    # generar_guia → END | reintento | fallback | validar segun tipo
    g.add_conditional_edges("generar_guia", decidir_tras_generar_guia)

    # ── Aristas fijas ─────────────────────────────────────────────────
    g.add_edge("respuesta_directa",  END)
    g.add_edge("generar_respuesta", "validar")
    g.add_edge("reintento",         "recuperar")
    g.add_edge("fallback",          END)
    g.add_edge("confirmacion",      END)
    g.add_edge("proponer_descarga", END)
    g.add_edge("extractor",         "buscar_youtube")
    g.add_edge("buscar_youtube",    "incorporar")

    return g.compile()


# Instancia global del grafo compilado (reutilizada por app_langgraph.py)
grafo = crear_grafo()


# ─── Bloque de prueba ────────────────────────────────────────────────────────
if __name__ == "__main__":
    from rag_config import TOP_K

    estado_inicial = {
        "pregunta":           "¿Que es la mecanica cuantica?",
        "intencion":          "",
        "chunks":             [],
        "respuesta":          "",
        "puntuacion":         0,
        "es_valida":          False,
        "motivo_validacion":  "",
        "fuentes":            [],
        "num_reintentos":     0,
        "k_actual":           TOP_K,
        "url_incorporar":     [],
        "busqueda_automatica": False,
        "tematica_nueva":     "",
        "query_youtube":      "",
        "logs":               [],
    }

    resultado = grafo.invoke(estado_inicial)

    print("\n" + "=" * 60)
    print("  RESULTADO FINAL")
    print("=" * 60)
    print(f"Intencion      : {resultado['intencion']}")
    print(f"Puntuacion     : {resultado['puntuacion']}/5")
    print(f"Reintentos     : {resultado['num_reintentos']}")
    print(f"Auto-busqueda  : {resultado['busqueda_automatica']}")
    print(f"Fuentes        : {len(resultado['fuentes'])}")
    print(f"\nLogs del grafo:")
    for log in resultado["logs"]:
        print(f"  {log}")
    print(f"\nRespuesta:\n{resultado['respuesta']}")
