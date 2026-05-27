"""
_transcribir_helper.py
Script auxiliar invocado como subproceso por AgenteIncorporador.
Corre en entorno_transcripcion (whisperx 3.1.1 + pyannote 3.1.1).

Uso interno: python _transcribir_helper.py <audio_path> <tematica> <salida.json>
"""

import sys
import json
import gc
import os

if len(sys.argv) != 4:
    print("Uso: python _transcribir_helper.py <audio_path> <tematica> <salida.json>", file=sys.stderr)
    sys.exit(1)

audio_path = sys.argv[1]
tematica   = sys.argv[2]
salida     = sys.argv[3]

import torch
import whisperx

import torch as _tm
_orig = _tm.load
def _patch(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig(*args, **kwargs)
_tm.load = _patch
import torch.serialization as _ts
_ts.load = _patch

device       = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
print(f"  [helper] Dispositivo: {device}", flush=True)

audio = whisperx.load_audio(audio_path)

print("  [helper] Transcribiendo...", flush=True)
modelo = whisperx.load_model("medium", device, compute_type=compute_type, language="es")
result = modelo.transcribe(audio, batch_size=16)

print("  [helper] Alineando...", flush=True)
modelo_align, align_metadata = whisperx.load_align_model(language_code="es", device=device)
result = whisperx.align(
    result["segments"], modelo_align, align_metadata,
    audio, device, return_char_alignments=False,
)

source = os.path.basename(audio_path)
segmentos = [
    {
        "source":   source,
        "tematica": tematica,
        "start":    round(seg["start"], 2),
        "end":      round(seg["end"], 2),
        "speaker":  "SPEAKER_00",
        "text":     seg["text"].strip(),
    }
    for seg in result["segments"]
    if seg.get("text", "").strip()
]

del modelo, modelo_align
gc.collect()

with open(salida, "w", encoding="utf-8") as f:
    json.dump(segmentos, f, ensure_ascii=False)

print(f"  [helper] {len(segmentos)} segmentos guardados en {salida}", flush=True)
