"""
estado.py — Definicion del estado compartido del grafo LangGraph
================================================================
EstadoRAG es el TypedDict que fluye entre todos los nodos.

El campo `logs` usa Annotated con operator.add como reductor:
LangGraph concatena automaticamente las listas de cada nodo en lugar
de sobreescribir el valor, permitiendo acumular el historial de pasos.

Todos los demas campos usan el comportamiento por defecto ("last write wins"):
el ultimo nodo que escriba un campo es el que prevalece.
"""

from __future__ import annotations
import operator
from typing import Annotated
from typing_extensions import TypedDict


class EstadoRAG(TypedDict):
    # Contexto del cuaderno activo (vacio = modo global sin aislamiento)
    notebook_id:               str
    vectorstore_path_notebook: str
    tema_cuaderno:             str   # nombre/tema del cuaderno; sustituye la pregunta como query de recuperacion en modo aprendizaje

    # Entrada del usuario
    pregunta: str

    # Clasificacion de la intencion del usuario
    # Valores posibles: "conversacion" | "informacion" | "aprendizaje" | "sin_informacion"
    intencion: str

    # Modo aprendizaje: tipo de recurso y parametros
    # tipo_recurso: "tarjetas" | "resumen" | "test" | ""
    tipo_recurso: str
    instrucciones_recurso: str  # instrucciones adicionales para el test
    contenido_recurso: list     # contenido estructurado (tarjetas/test) como lista de dicts

    # Chunks recuperados del vectorstore
    chunks: list

    # Respuesta final generada para el usuario
    respuesta: str

    # Resultado de la validacion
    puntuacion: int
    es_valida: bool
    motivo_validacion: str

    # Fuentes usadas en la respuesta
    fuentes: list

    # Control de reintentos
    num_reintentos: int
    k_actual: int          # numero de chunks pedidos al recuperador

    # Busqueda automatica en YouTube
    url_incorporar: list   # lista de URLs encontradas por el buscador
    busqueda_automatica: bool
    tematica_nueva: str    # tematica detectada por el extractor
    query_youtube: str     # query optimizada para YouTube generada por el extractor

    # Propuesta de descarga al usuario (cuaderno vacio + informacion)
    solicitar_descarga: bool

    # Historial de pasos: se acumula entre nodos (reducer: operator.add)
    logs: Annotated[list[str], operator.add]
