"""
evaluar.py — Evaluacion del sistema RAG con RAGAS (metricas agénticas)
======================================================================
Lee preguntas de preguntas_test.json, ejecuta el grafo para cada una,
construye un EvaluationDataset con MultiTurnSample y evalua con 4 metricas:

  1. AgentGoalAccuracyWithReference — la respuesta cumple el objetivo de la pregunta
  2. TopicAdherenceScore           — la respuesta se ciñe a los temas esperados
  3. ToolCallAccuracy              — los nodos activados coinciden con los esperados
  4. ToolCallF1                    — F1 entre nodos activados y esperados

Guarda los resultados en resultados_evaluacion.json.

Uso:
    python evaluacion/evaluar.py
    python evaluacion/evaluar.py --solo P01 P02      # solo esas preguntas
    python evaluacion/evaluar.py --sin-descarga      # omite preguntas con descarga
"""

import sys
import os
import json
import argparse
import datetime

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
TFG_DIR  = os.path.dirname(EVAL_DIR)

sys.path.insert(0, EVAL_DIR)

from ragas import evaluate, EvaluationDataset
from ragas.messages import HumanMessage, AIMessage, ToolCall
from ragas.dataset_schema import MultiTurnSample
from ragas.metrics._goal_accuracy import AgentGoalAccuracyWithReference
from ragas.metrics._topic_adherence import TopicAdherenceScore
from ragas.metrics._tool_call_accuracy import ToolCallAccuracy
from ragas.metrics._tool_call_f1 import ToolCallF1

from trace_capturer import capturar_traza, verificar_servidor, APP_URL
from ragas_wrapper import obtener_llm_juez, tracker


PREGUNTAS_FILE = os.path.join(EVAL_DIR, "preguntas_test_single_turn.json")


def _resultados_path(cuaderno: str = None) -> str:
    """Devuelve la ruta del fichero de resultados.
    Con cuaderno='1' -> resultados_evaluacion_C1.json
    Sin cuaderno    -> resultados_evaluacion.json
    """
    if cuaderno:
        return os.path.join(EVAL_DIR, f"resultados_evaluacion_C{cuaderno}.json")
    return os.path.join(EVAL_DIR, "resultados_evaluacion.json")


def construir_sample(pregunta_cfg: dict, traza: dict) -> MultiTurnSample:
    """
    Construye un MultiTurnSample a partir de la configuracion de la pregunta
    y la traza capturada del grafo.

    Estructura de user_input:
      [HumanMessage(pregunta),
       AIMessage(respuesta, tool_calls=[ToolCall(nodo, {}) for nodo in nodos_activados])]
    """
    nodos_activados = traza["nodos_activados"]
    respuesta       = traza["respuesta"]

    # Los nodos del grafo se representan como tool_calls en RAGAS
    tool_calls_reales = [
        ToolCall(name=nodo, args={})
        for nodo in nodos_activados
    ]

    tool_calls_esperados = [
        ToolCall(name=nodo, args={})
        for nodo in pregunta_cfg["nodos_esperados"]
    ]

    user_input = [
        HumanMessage(content=pregunta_cfg["pregunta"]),
        AIMessage(content=respuesta, tool_calls=tool_calls_reales),
    ]

    return MultiTurnSample(
        user_input=user_input,
        reference=pregunta_cfg["referencia"],
        reference_tool_calls=tool_calls_esperados,
        reference_topics=pregunta_cfg["temas_referencia"],
    )


def ejecutar_evaluacion(ids_filtro: list = None, omitir_descarga: bool = False, cuaderno: str = None):
    # ── Verificar que el servidor esta activo ─────────────────────────
    print(f"Verificando servidor en {APP_URL}...")
    if not verificar_servidor():
        print(f"\nERROR: El servidor no responde en {APP_URL}")
        print("Arranca el servidor antes de ejecutar la evaluacion:")
        print("  cd agentes_langgraph && python app_langgraph.py")
        return None

    print("Servidor OK.\n")

    # ── Cargar preguntas ──────────────────────────────────────────────
    with open(PREGUNTAS_FILE, encoding="utf-8") as f:
        preguntas = json.load(f)

    if cuaderno:
        prefijo = f"C{cuaderno}_"
        preguntas = [p for p in preguntas if p["id"].startswith(prefijo)]
    if ids_filtro:
        preguntas = [p for p in preguntas if p["id"] in ids_filtro]
    if omitir_descarga:
        preguntas = [p for p in preguntas if not p.get("requiere_descarga", False)]

    if not preguntas:
        print("No hay preguntas que evaluar con los filtros aplicados.")
        return

    print(f"\nEvaluando {len(preguntas)} pregunta(s)...\n")

    # ── LLM juez (para GoalAccuracy y TopicAdherence) ─────────────────
    print("Inicializando LLM juez...")
    llm_juez = obtener_llm_juez()
    print("LLM juez listo.\n")

    # ── Capturar trazas y construir samples ───────────────────────────
    samples   = []
    detalles  = []

    for pregunta_cfg in preguntas:
        pid      = pregunta_cfg["id"]
        pregunta = pregunta_cfg["pregunta"]
        print(f"[{pid}] {pregunta}")

        nodos_esperados = pregunta_cfg.get("nodos_esperados", [])
        timeout = 900 if len(nodos_esperados) > 5 else 600
        traza = capturar_traza(
            pregunta,
            notebook_id=pregunta_cfg.get("notebook_id", ""),
            tema_cuaderno=pregunta_cfg.get("cuaderno", ""),
            timeout=timeout,
        )

        print(f"  Nodos activados : {' → '.join(traza['nodos_activados'])}")
        print(f"  Nodos esperados : {' → '.join(pregunta_cfg['nodos_esperados'])}")
        print(f"  Respuesta       : {traza['respuesta'][:80]}{'...' if len(traza['respuesta']) > 80 else ''}")
        print()

        sample = construir_sample(pregunta_cfg, traza)
        samples.append(sample)
        detalles.append({
            "id":               pid,
            "pregunta":         pregunta,
            "nodos_activados":  traza["nodos_activados"],
            "nodos_esperados":  pregunta_cfg["nodos_esperados"],
            "intencion_detectada": traza["estado_final"].get("intencion", ""),
            "intencion_esperada":  pregunta_cfg["intencion_esperada"],
            "respuesta":        traza["respuesta"],
            "referencia":       pregunta_cfg["referencia"],
            "puntuacion_rag":   traza["estado_final"].get("puntuacion", 0),
            "num_reintentos":   traza["estado_final"].get("num_reintentos", 0),
            "busqueda_auto":    traza["estado_final"].get("busqueda_automatica", False),
        })

    # ── Construir dataset y evaluar ───────────────────────────────────
    print("Construyendo EvaluationDataset...")
    dataset = EvaluationDataset(samples=samples)

    metricas = [
        AgentGoalAccuracyWithReference(llm=llm_juez),
        TopicAdherenceScore(llm=llm_juez),
        ToolCallAccuracy(),
        ToolCallF1(),
    ]

    print("Ejecutando evaluacion RAGAS...\n")
    resultado_ragas = evaluate(
        dataset=dataset,
        metrics=metricas,
        llm=llm_juez,
        raise_exceptions=True,
        show_progress=True,
    )

    # ── Extraer puntuaciones por pregunta ─────────────────────────────
    df = resultado_ragas.to_pandas()
    puntuaciones_por_pregunta = df.to_dict(orient="records")

    # ── Calcular medias ───────────────────────────────────────────────
    # TopicAdherenceScore es un ModeMetric, por eso RAGAS la guarda como
    # "topic_adherence(mode=f1)" en lugar de "topic_adherence".
    columnas_metricas = [
        "agent_goal_accuracy",
        "topic_adherence(mode=f1)",
        "tool_call_accuracy",
        "tool_call_f1",
    ]
    medias = {}
    for col in columnas_metricas:
        if col in df.columns:
            valores = df[col].dropna()
            medias[col] = round(float(valores.mean()), 4) if len(valores) > 0 else None

    # ── Combinar resultados ───────────────────────────────────────────
    for i, detalle in enumerate(detalles):
        if i < len(puntuaciones_por_pregunta):
            fila = puntuaciones_por_pregunta[i]
            for col in columnas_metricas:
                detalle[col] = fila.get(col, None)

    # ── Guardar JSON ──────────────────────────────────────────────────
    resultados_file = _resultados_path(cuaderno)
    salida = {
        "fecha":           datetime.datetime.now().isoformat(),
        "num_preguntas":   len(preguntas),
        "medias":          medias,
        "por_pregunta":    detalles,
    }

    with open(resultados_file, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2, default=str)

    # ── Imprimir resumen ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTADOS DE EVALUACION")
    print("=" * 60)
    print(f"  Preguntas evaluadas : {len(preguntas)}")
    print()
    print("  Medias globales:")
    nombres_legibles = {
        "agent_goal_accuracy":    "Agent Goal Accuracy",
        "topic_adherence(mode=f1)": "Topic Adherence",
        "tool_call_accuracy":     "Tool Call Accuracy",
        "tool_call_f1":           "Tool Call F1",
    }
    for col, nombre in nombres_legibles.items():
        valor = medias.get(col)
        barra = _barra_progreso(valor) if valor is not None else "N/A"
        print(f"  {nombre:<25} {barra}  {valor if valor is not None else 'N/A'}")
    print()
    print(f"  Resultados guardados en: {resultados_file}")
    print("=" * 60)
    tracker.imprimir_resumen()

    return salida


def _barra_progreso(valor: float, ancho: int = 20) -> str:
    if valor is None:
        return " " * ancho
    llenos = round(valor * ancho)
    return "[" + "#" * llenos + "-" * (ancho - llenos) + "]"


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluacion RAGAS del sistema RAG")
    parser.add_argument(
        "--solo",
        nargs="+",
        metavar="ID",
        help="Evaluar solo las preguntas con estos IDs (ej: P01 P03)",
    )
    parser.add_argument(
        "--cuaderno",
        metavar="N",
        help="Evaluar solo el cuaderno N (1=Redes Neuronales, 2=Historia, 3=Economia)",
    )
    parser.add_argument(
        "--sin-descarga",
        action="store_true",
        help="Omitir preguntas que requieren descarga de YouTube",
    )
    args = parser.parse_args()

    ejecutar_evaluacion(
        ids_filtro=args.solo,
        omitir_descarga=args.sin_descarga,
        cuaderno=args.cuaderno,
    )
