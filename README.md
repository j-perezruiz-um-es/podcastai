# PodcastAI

Asistente de chat que responde preguntas sobre episodios de podcast, genera tarjetas de estudio, tests y resúmenes, y descarga nuevos episodios de YouTube automáticamente cuando no tiene información sobre un tema.

---

## Requisitos previos

- Python 3.11 o 3.12
- [Ollama](https://ollama.com) instalado y en ejecución
- Token de Hugging Face con acceso a [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/podcastai.git
cd podcastai
```

### 2. Entorno principal

```bash
python -m venv entorno
# Windows:
.\entorno\Scripts\Activate.ps1
# Linux/Mac:
source entorno/bin/activate

pip install -r requirements.txt
```

### 3. Entorno de transcripción

La transcripción y diarización se ejecutan en un entorno separado por compatibilidad con torch:

```bash
python -m venv entorno_transcripcion
# Windows:
.\entorno_transcripcion\Scripts\Activate.ps1

pip install whisperx pyannote.audio torch torchaudio
```

### 4. Modelo de lenguaje

```bash
ollama pull llama3.1:8b
```

### 5. Variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y añade tu token de Hugging Face:

```
HF_TOKEN=hf_...
```

---

## Arrancar la aplicación

```bash
# 1. En una terminal, arrancar Ollama
ollama run llama3.1:8b

# 2. En otra terminal, arrancar la app
cd agentes_langgraph
python app_langgraph.py
```

Abre el navegador en **http://localhost:5002**

---

## Uso básico

1. Pulsa **Nueva conversación** e introduce un tema
2. Escribe tu pregunta en el chat
3. Para recursos de estudio: *"hazme unas tarjetas"*, *"quiero un test"*, *"dame un resumen"*
4. Para añadir vídeos: pega una URL de YouTube o escribe *"descarga vídeos sobre X"*
