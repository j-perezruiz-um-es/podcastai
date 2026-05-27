"""
notebooks_manager.py — Gestion de cuadernos de conversacion
============================================================
Cada cuaderno tiene:
  - Un ID unico (8 hex chars)
  - Un nombre (tema libre del usuario)
  - Un historial de mensajes  (notebooks/{id}/messages.json)
  - Un vectorstore local      (notebooks/{id}/vectorstore.pkl)
    creado al incorporar el primer episodio

Estructura en disco (relativa a la raiz del proyecto TFG/):
  notebooks/
    index.json
    {id}/
      messages.json
      vectorstore.pkl
"""

import os
import json
import uuid
import shutil
from datetime import datetime

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")


# ─── helpers de indice ────────────────────────────────────────────────────────

def _index_path() -> str:
    return os.path.join(NOTEBOOKS_DIR, "index.json")


def _leer_index() -> list:
    p = _index_path()
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _guardar_index(notebooks: list) -> None:
    os.makedirs(NOTEBOOKS_DIR, exist_ok=True)
    with open(_index_path(), "w", encoding="utf-8") as f:
        json.dump(notebooks, f, ensure_ascii=False, indent=2)


# ─── CRUD de cuadernos ────────────────────────────────────────────────────────

def listar() -> list:
    """Devuelve todos los cuadernos ordenados de mas reciente a mas antiguo."""
    nbs = _leer_index()
    return sorted(
        nbs,
        key=lambda x: x.get("ultima_actividad", x["creado_en"]),
        reverse=True,
    )


def crear(nombre: str) -> dict:
    """Crea un cuaderno vacio. Devuelve el dict del cuaderno creado."""
    os.makedirs(NOTEBOOKS_DIR, exist_ok=True)
    nid = uuid.uuid4().hex[:8]
    now = datetime.now().isoformat()
    nb  = {
        "id":               nid,
        "nombre":           nombre.strip(),
        "creado_en":        now,
        "ultima_actividad": now,
        "ultimo_mensaje":   "",
    }
    nb_dir = os.path.join(NOTEBOOKS_DIR, nid)
    os.makedirs(nb_dir, exist_ok=True)
    with open(os.path.join(nb_dir, "messages.json"), "w", encoding="utf-8") as f:
        json.dump([], f)
    nbs = _leer_index()
    nbs.append(nb)
    _guardar_index(nbs)
    return nb


def obtener(nid: str) -> dict | None:
    """Devuelve el cuaderno con ese ID o None si no existe."""
    for nb in _leer_index():
        if nb["id"] == nid:
            return nb
    return None


def eliminar(nid: str) -> bool:
    """Elimina el cuaderno y todos sus datos. Devuelve True si existia."""
    nbs = _leer_index()
    nuevo = [nb for nb in nbs if nb["id"] != nid]
    if len(nuevo) == len(nbs):
        return False
    _guardar_index(nuevo)
    nb_dir = os.path.join(NOTEBOOKS_DIR, nid)
    if os.path.exists(nb_dir):
        shutil.rmtree(nb_dir, ignore_errors=True)
    return True


# ─── Historial de mensajes ────────────────────────────────────────────────────

def get_messages(nid: str) -> list:
    """Devuelve el historial completo del cuaderno."""
    path = os.path.join(NOTEBOOKS_DIR, nid, "messages.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_message(nid: str, rol: str, contenido, tipo: str = "texto") -> None:
    """Agrega un mensaje al historial y actualiza el indice."""
    nb_dir = os.path.join(NOTEBOOKS_DIR, nid)
    path   = os.path.join(nb_dir, "messages.json")
    msgs   = get_messages(nid)
    msgs.append({
        "rol":       rol,
        "contenido": contenido,
        "tipo":      tipo,
        "timestamp": datetime.now().isoformat(),
    })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(msgs, f, ensure_ascii=False, indent=2)

    preview = contenido if isinstance(contenido, str) else f"[{tipo}]"
    now     = datetime.now().isoformat()
    nbs = _leer_index()
    for nb in nbs:
        if nb["id"] == nid:
            nb["ultima_actividad"] = now
            nb["ultimo_mensaje"]   = preview[:80]
    _guardar_index(nbs)


# ─── Ruta del vectorstore local ───────────────────────────────────────────────

def vectorstore_path(nid: str) -> str:
    """Devuelve la ruta al vectorstore.pkl del cuaderno (puede no existir aun)."""
    return os.path.join(NOTEBOOKS_DIR, nid, "vectorstore.pkl")
