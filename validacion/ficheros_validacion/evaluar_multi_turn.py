"""
evaluar_multi_turn.py — Evaluacion multi-turn del sistema RAG con RAGAS
======================================================================
Lee conversaciones de preguntas_test_multi_turn.json, ejecuta cada turno
en orden sobre el servidor (el cuaderno preserva el contexto entre turnos)
y evalua con 4 metricas:

  1. AgentGoalAccuracyWithReference — la conversacion completa cumple el objetivo
                                       (evaluado sobre el ultimo turno como meta final)
  2. TopicAdherenceScore            — la conversacion cubre todos los temas esperados
                                       (union de temas de todos los turnos)
  3. tool_call_accuracy             — media por turno (calculada manualmente:
                                       nodos activados vs esperados)
  4. tool_call_f1                   — F1 media por turno (calculada manualmente)

Para las metricas 3 y 4 se usa calculo directo en lugar de RAGAS porque
ToolCallAccuracy/ToolCallF1 de RAGAS solo evalua el ULTIMO AIMessage, mientras
que aqui queremos la media de todos los turnos de la conversacion.

Guarda resultados en:
  resultados_evaluacion_multi_turn.json          (sin --cuaderno)
  resultados_evaluacion_multi_turn_C1.json       (con --cuaderno 1)
  resultados_evaluacion_multi_turn_C2.json       (con --cuaderno 2)
  resultados_evaluacion_multi_turn_C3.json       (con --cuaderno 3)

Uso:
    python evaluacion/evaluar_multi_turn.py
    python evaluacion/evaluar_multi_turn.py --cuaderno 1
    python evaluacion/evaluar_multi_turn.py --sin-descarga
    python evaluacion/evaluar_multi_turn.py --solo C1_MT_C1 C3_MT_C1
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

from trace_capturer import capturar_traza, verificar_servidor, APP_URL
from ragas_wrapper import obtener_llm_juez, tracker


CONVERSACIONES_FILE = os.path.join(EVAL_DIR, "preguntas_test_multi_turn.json")


def _resultados_path(cuaderno: str = None) -> str:
    if cuaderno:
        return os.path.join(EVAL_DIR, f"resultados_evaluacion_multi_turn_C{cuaderno}.json")
    return os.path.join(EVAL_DIR, "resultados_evaluacion_multi_turn.json")


# ─── Calculo manual de tool-call metrics por turno ───────────────────────────

def _tool_call_accuracy(activados: list, esperados: list) -> float:
    """Proporcion de nodos esperados que aparecen en los activados."""
    if not esperados:
        return 1.0
    return round(sum(1 for n in esperados if n in activados) / len(esperados), 4)


def _tool_call_f1(activados: list, esperados: list) -> float:
    """F1 entre nodos activados y esperados."""
    if not esperados and not activados:
        return 1.0
    if not esperados or not activados:
        return 0.0
    precision = sum(1 for n in activados if n in esperados) / len(activados)
    recall    = sum(1 for n in activados if n in esperados) / len(esperados)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


# ─── Construccion del MultiTurnSample ────────────────────────────────────────

def construir_sample_multi_turn(conversacion: dict, trazas: list) -> MultiTurnSample:
    """
    Construye un MultiTurnSample con todos los turnos de la conversacion.

    user_input : alternancia HumanMessage/AIMessage para cada turno
    reference  : referencia del ultimo turno (objetivo final de la conversacion)
    reference_tool_calls : nodos esperados del ultimo turno
    reference_topics     : union de temas de todos los turnos
    """
    turns = conversacion["turns"]

    user_input = []
    for turno_cfg, traza in zip(turns, trazas):
        tool_calls = [ToolCall(name=n, args={}) for n in traza["nodos_activados"]]
        user_input.append(HumanMessage(content=turno_cfg["pregunta"]))
        user_input.append(AIMessage(content=traza["respuesta"], tool_calls=tool_calls))

    ultimo = turns[-1]
    reference_tool_calls = [ToolCall(name=n, args={}) for n in ultimo["nodos_esperados"]]

    # Union ordenada de temas de todos los turnos (sin duplicados)
    temas_vistos: set  = set()
    todos_temas:  list = []
    for t in turns:
        for tema in t["temas_referencia"]:
            if tema not in temas_vistos:
                todos_temas.append(tema)
                temas_vistos.add(tema)

    return MultiTurnSample(
        user_input=user_input,
        reference=ultimo["referencia"],
        reference_tool_calls=reference_tool_calls,
        reference_topics=todos_temas,
    )


# ─── Ejecucion principal ──────────────────────────────────────────────────────

def ejecutar_evaluacion_multi_turn(
    ids_filtro:      list = None,
    omitir_descarga: bool = False,
    cuaderno:        str  = None,
):
    # ── Verificar servidor ────────────────────────────────────────────
    print(f"Verificando servidor en {APP_URL}...")
    if not verificar_servidor():
        print(f"\nERROR: El servidor no responde en {APP_URL}")
        print("Arranca el servidor antes de ejecutar la evaluacion:")
        print("  cd agentes_langgraph && python app_langgraph.py")
        return None

    print("Servidor OK.\n")

    # ── Cargar conversaciones ─────────────────────────────────────────
    with open(CONVERSACIONES_FILE, encoding="utf-8") as f:
        conversaciones = json.load(f)

    if cuaderno:
        prefijo = f"C{cuaderno}_"
        conversaciones = [c for c in conversaciones if c["id"].startswith(prefijo)]
    if ids_filtro:
        conversaciones = [c for c in conversaciones if c["id"] in ids_filtro]
    if omitir_descarga:
        conversaciones = [c for c in conversaciones if c.get("tipo") != "con_descarga"]

    if not conversaciones:
        print("No hay conversaciones que evaluar con los filtros aplicados.")
        return

    print(f"Evaluando {len(conversaciones)} conversacion(es) multi-turn...\n")

    # ── LLM juez ──────────────────────────────────────────────────────
    print("Inicializando LLM juez...")
    llm_juez = obtener_llm_juez()
    print("LLM juez listo.\n")

    # ── Capturar trazas turno a turno ─────────────────────────────────
    samples  = []
    detalles = []

    for conv in conversaciones:
        cid           = conv["id"]
        notebook_id   = conv["notebook_id"]
        tema_cuaderno = conv["cuaderno"]
        turns         = conv["turns"]

        print(f"[{cid}] {conv['descripcion']}")
        print(f"  Cuaderno: {tema_cuaderno} ({notebook_id})")
        print(f"  Turnos  : {len(turns)}")

        # Calcular timeout: 900s si hay turnos de descarga, 600s si no
        tiene_descarga = any(t.get("requiere_descarga", False) for t in turns)
        timeout_turno  = 900 if tiene_descarga else 600

        trazas_conv   = []
        detalles_turn = []
        error_en_conv = False

        for turno_cfg in turns:
            tnum     = turno_cfg["turn"]
            pregunta = turno_cfg["pregunta"]
            print(f"  Turno {tnum}: {pregunta[:70]}{'...' if len(pregunta) > 70 else ''}")

            try:
                traza = capturar_traza(
                    pregunta,
                    notebook_id=notebook_id,
                    tema_cuaderno=tema_cuaderno,
                    timeout=timeout_turno,
                )
            except Exception as e:
                print(f"    ERROR capturando traza: {e}")
                error_en_conv = True
                break

            activados = traza["nodos_activados"]
            esperados = turno_cfg["nodos_esperados"]
            acc       = _tool_call_accuracy(activados, esperados)
            f1        = _tool_call_f1(activados, esperados)

            print(f"    Nodos activados : {' → '.join(activados)}")
            print(f"    Nodos esperados : {' → '.join(esperados)}")
            print(f"    Acc={acc}  F1={f1}")

            trazas_conv.append(traza)
            detalles_turn.append({
                "turn":                tnum,
                "funcionalidad":       turno_cfg["funcionalidad"],
                "descripcion":         turno_cfg["descripcion"],
                "pregunta":            pregunta,
                "nodos_activados":     activados,
                "nodos_esperados":     esperados,
                "intencion_detectada": traza["estado_final"].get("intencion", ""),
                "intencion_esperada":  turno_cfg["intencion_esperada"],
                "respuesta":           traza["respuesta"],
                "referencia":          turno_cfg["referencia"],
                "tool_call_accuracy":  acc,
                "tool_call_f1":        f1,
            })

        print()

        if error_en_conv or len(trazas_conv) != len(turns):
            print(f"  [AVISO] Conversacion {cid} incompleta, se omite del dataset RAGAS.\n")
            continue

        # Media de tool-call metrics en todos los turnos
        acc_media = round(
            sum(d["tool_call_accuracy"] for d in detalles_turn) / len(detalles_turn), 4
        )
        f1_media = round(
            sum(d["tool_call_f1"] for d in detalles_turn) / len(detalles_turn), 4
        )

        sample = construir_sample_multi_turn(conv, trazas_conv)
        samples.append(sample)

        detalles.append({
            "id":                   cid,
            "cuaderno":             tema_cuaderno,
            "notebook_id":          notebook_id,
            "tipo":                 conv.get("tipo", ""),
            "descripcion":          conv["descripcion"],
            "num_turnos":           len(turns),
            "tool_call_accuracy":   acc_media,
            "tool_call_f1":         f1_media,
            # agent_goal_accuracy y topic_adherence se rellenan tras RAGAS
            "turnos":               detalles_turn,
        })

    if not samples:
        print("No se pudo construir ningun sample. Revisa los errores anteriores.")
        return None

    # ── Evaluar con RAGAS (AgentGoalAccuracy + TopicAdherence) ────────
    print("Construyendo EvaluationDataset...")
    dataset = EvaluationDataset(samples=samples)

    metricas = [
        AgentGoalAccuracyWithReference(llm=llm_juez),
        TopicAdherenceScore(llm=llm_juez),
    ]

    print("Ejecutando evaluacion RAGAS...\n")
    resultado_ragas = evaluate(
        dataset=dataset,
        metrics=metricas,
        llm=llm_juez,
        raise_exceptions=True,
        show_progress=True,
    )

    # ── Mezclar resultados RAGAS con detalles ─────────────────────────
    df = resultado_ragas.to_pandas()
    columnas_ragas = ["agent_goal_accuracy", "topic_adherence(mode=f1)"]

    for i, detalle in enumerate(detalles):
        if i < len(df):
            fila = df.iloc[i].to_dict()
            for col in columnas_ragas:
                detalle[col] = fila.get(col, None)

    # ── Calcular medias globales ──────────────────────────────────────
    todas_metricas = columnas_ragas + ["tool_call_accuracy", "tool_call_f1"]
    medias: dict = {}
    for col in todas_metricas:
        valores = [d[col] for d in detalles if d.get(col) is not None]
        medias[col] = round(sum(valores) / len(valores), 4) if valores else None

    # ── Guardar JSON ──────────────────────────────────────────────────
    resultados_file = _resultados_path(cuaderno)
    salida = {
        "fecha":               datetime.datetime.now().isoformat(),
        "num_conversaciones":  len(detalles),
        "medias":              medias,
        "por_conversacion":    detalles,
    }

    with open(resultados_file, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2, default=str)

    # ── Imprimir resumen ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTADOS DE EVALUACION MULTI-TURN")
    print("=" * 60)
    print(f"  Conversaciones evaluadas : {len(detalles)}")
    print()
    print("  Medias globales:")
    nombres_legibles = {
        "agent_goal_accuracy":      "Agent Goal Accuracy",
        "topic_adherence(mode=f1)": "Topic Adherence",
        "tool_call_accuracy":       "Tool Call Accuracy (media)",
        "tool_call_f1":             "Tool Call F1     (media)",
    }
    for col, nombre in nombres_legibles.items():
        valor = medias.get(col)
        barra = _barra_progreso(valor) if valor is not None else " " * 20
        print(f"  {nombre:<30} {barra}  {valor if valor is not None else 'N/A'}")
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
    parser = argparse.ArgumentParser(
        description="Evaluacion RAGAS multi-turn del sistema RAG"
    )
    parser.add_argument(
        "--solo",
        nargs="+",
        metavar="ID",
        help="Evaluar solo las conversaciones con estos IDs (ej: C1_MT_C1 C3_MT_C1)",
    )
    parser.add_argument(
        "--cuaderno",
        metavar="N",
        help="Evaluar solo el cuaderno N (1=Redes Neuronales, 2=Historia, 3=Economia)",
    )
    parser.add_argument(
        "--sin-descarga",
        action="store_true",
        help="Omitir conversaciones que contienen turnos de descarga de YouTube",
    )
    args = parser.parse_args()

    ejecutar_evaluacion_multi_turn(
        ids_filtro=args.solo,
        omitir_descarga=args.sin_descarga,
        cuaderno=args.cuaderno,
    )
