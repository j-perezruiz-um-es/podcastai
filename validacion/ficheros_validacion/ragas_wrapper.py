"""
ragas_wrapper.py — Wrapper de LLM juez para RAGAS (DashScope / Qwen)
======================================================================
Crea un LangchainLLMWrapper envolviendo ChatOpenAI apuntando a
DashScope (modo compatible OpenAI) para que RAGAS pueda usarlo como
juez en las metricas que requieren LLM (AgentGoalAccuracyWithReference,
TopicAdherenceScore).

Requiere variable de entorno:
    DASHSCOPE_API_KEY=sk-...

Uso:
    from evaluacion.ragas_wrapper import obtener_llm_juez
    llm_juez = obtener_llm_juez()
"""

import os

from langchain_openai import ChatOpenAI
from langchain_core.callbacks import BaseCallbackHandler
from ragas.llms import LangchainLLMWrapper

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_API_KEY  = os.getenv("DASHSCOPE_API_KEY", "")
QWEN_MODEL         = "qwen-max"

# El SDK de OpenAI recoge estas variables en todos los contextos,
# incluyendo las llamadas asincronas internas de RAGAS.
os.environ["OPENAI_API_KEY"]  = DASHSCOPE_API_KEY
os.environ["OPENAI_BASE_URL"] = DASHSCOPE_BASE_URL


class TokenTracker(BaseCallbackHandler):
    """Acumula el uso de tokens de todas las llamadas al LLM juez."""

    prompt_tokens:     int = 0
    completion_tokens: int = 0
    llamadas:          int = 0

    def on_llm_start(self, serialized, prompts, **_):
        print(f"\n{'='*60}")
        print(f"[LLM juez] llamada → modelo: {serialized.get('kwargs', {}).get('model_name', '?')}")
        for i, p in enumerate(prompts):
            print(f"  --- prompt {i+1} ---\n{p[:500]}{'...' if len(p) > 500 else ''}")
        print('='*60)

    def on_llm_end(self, response, **_):
        usage = (response.llm_output or {}).get("token_usage", {})
        self.prompt_tokens     += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.llamadas          += 1
        try:
            texto = response.generations[0][0].text
            print(f"  → respuesta: {texto[:300]}{'...' if len(texto) > 300 else ''}")
        except Exception:
            pass

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def imprimir_resumen(self):
        print(
            f"\n[LLM juez] Modelo: {QWEN_MODEL} | "
            f"Llamadas: {self.llamadas} | "
            f"Tokens entrada: {self.prompt_tokens:,} | "
            f"Tokens salida: {self.completion_tokens:,} | "
            f"Total: {self.total_tokens:,}"
        )


tracker = TokenTracker()


def obtener_llm_juez(temperature: float = 0.0) -> LangchainLLMWrapper:
    """
    Devuelve un LangchainLLMWrapper listo para usar como juez en RAGAS.
    temperature=0 para evaluaciones deterministas y reproducibles.
    """
    if not DASHSCOPE_API_KEY:
        raise ValueError(
            "Falta DASHSCOPE_API_KEY. "
            "Exporta la variable antes de ejecutar: "
            "$env:DASHSCOPE_API_KEY='sk-...'"
        )

    print(f"[LLM juez] Usando modelo: {QWEN_MODEL} via DashScope")

    llm = ChatOpenAI(
        model=QWEN_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        temperature=temperature,
        callbacks=[tracker],
    )
    return LangchainLLMWrapper(llm)


# ─── Prueba rapida ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Modelo : {QWEN_MODEL}")
    print(f"API Key: {'*' * 8}{DASHSCOPE_API_KEY[-6:] if DASHSCOPE_API_KEY else 'NO CONFIGURADA'}")
    print("Creando LLM juez...")
    juez = obtener_llm_juez()
    print(f"Tipo: {type(juez)}")

    from langchain_core.messages import HumanMessage
    respuesta = juez.langchain_llm.invoke([HumanMessage(content="Di 'hola' en una palabra.")])
    print(f"Respuesta de prueba: {respuesta.content.strip()}")
    tracker.imprimir_resumen()
    print("LLM juez operativo.")
