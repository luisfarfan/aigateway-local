# 🛰️ aigateway-local

![python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![fastapi](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![postgres](https://img.shields.io/badge/Postgres-Alembic-4169E1?logo=postgresql&logoColor=white)
![redis](https://img.shields.io/badge/Redis-ARQ-DC382D?logo=redis&logoColor=white)
![tests](https://img.shields.io/badge/tests-347%20passing-success)
![openai-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991?logo=openai&logoColor=white)

A self-hosted multimodal AI gateway — runs on your Ubuntu machine and accepts inference requests from any HTTP client (MacBook, another server, etc.).

Think of it as a self-hosted OpenRouter: a unified API for LLMs, TTS, STT, image and video generation using locally installed models, with job queuing, real-time progress via SSE, and artifact storage.

| | |
|---|---|
| ⚡ **Dos planos** | `/v1/*` OpenAI-compatible para lo que se espera; `/api/v1/jobs` para lotes y archivos |
| 🔀 **Cadenas con fallback** | se agota una cuota y responde el siguiente; nunca en silencio |
| 🎚️ **Routing por intención** | `fast`, `cheap`, `smart` — política sobre el mapa de capacidades, no una lista |
| 💸 **Costo por proyecto** | quién gastó, cuánto, y si se pagó de verdad o fue suscripción |
| 🖼️ **Imagen y edición** | generar desde texto, o recontextualizar una foto de producto |
| 🧠 **Evaluación (Jev)** | estado + preguntas tipadas → probabilidades; TypeSafe directo, OpenRouter y Clef de Cloudflare |
| 🩺 **Se vigila solo** | circuit breaker, watchdog, prober de capacidades y aviso cuando algo necesita una mano |

---

## What it does

- **Unified API** — one endpoint for text generation (LLMs), TTS, STT, image generation (Diffusers), and video generation
- **Job queue** — requests are enqueued, never executed directly, preventing VRAM/RAM overload
- **Real-time progress** — subscribe to `GET /jobs/{id}/events` and receive SSE events as the model processes
- **Priority lanes** — jobs are queued as `high`, `normal`, or `low` priority
- **Modality concurrency limits** — configurable max concurrent jobs per type (e.g. only 1 image job at a time on GPU)
- **Artifact storage** — outputs saved to MinIO (S3-compatible), served via presigned URLs
- **Autonomous Orquestration** — powered by **CrewAI**, handles multi-step complex requests autonomously
- **Video Assembly** — stitch images and audio with hardcoded subtitles
- **Extensible** — adding a new AI engine = implementing one interface (`BaseProvider`)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  Client (MacBook / any HTTP client)                          │
│    POST /api/v1/jobs          →  create & enqueue job        │
│    GET  /api/v1/jobs/{id}/events  →  SSE real-time progress  │
│    GET  /api/v1/jobs/{id}     →  final result + artifacts    │
└─────────────────────────┬────────────────────────────────────┘
                          │ HTTP
┌─────────────────────────▼────────────────────────────────────┐
│  FastAPI (async)                                             │
│    Auth · Rate limiting · Validation · SSE endpoint          │
└──────┬────────────────────────────┬───────────────────────────┘
       │ persist job                │ enqueue to ARQ
┌──────▼──────┐            ┌────────▼────────┐
│ PostgreSQL  │            │  Redis          │
│  jobs       │            │  queue (ARQ)    │
│  artifacts  │            │  pub/sub (SSE)  │
│  events     │            └────────┬────────┘
└─────────────┘                     │ dequeue
                           ┌────────▼────────────────────────┐
                           │  ARQ Worker                     │
                           │    ModalityScheduler (semaphore) │
                           │    ProviderRegistry.resolve()    │
                           │    Provider.execute()            │
                           │    PUBLISH events → Redis        │
                           └────────┬────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
             ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
             │  Diffusers  │ │  Ollama/HF  │ │  XTTS/Piper │
             │  (images,   │ │  (LLMs)     │ │  (TTS)      │
             │   video)    │ └─────────────┘ └─────────────┘
             └─────────────┘
                           │ save artifacts
                    ┌──────▼──────┐
                    │   MinIO     │
                    │  (S3-compat)│
                    └─────────────┘
```

**Pattern:** Modular Monolith + Hexagonal Architecture (ports & adapters for providers).  
**Stack:** FastAPI · SQLModel · asyncpg · PostgreSQL · ARQ · Redis · MinIO · structlog · Prometheus

---

## Project structure

```
local-ai-gateway/
├── src/
│   ├── core/                   # shared kernel (config, db, redis, storage, metrics, exceptions)
│   ├── api/                    # FastAPI app factory, lifespan, middleware
│   └── modules/
│       ├── jobs/               # job domain: models, schemas, repository, service, router
│       ├── events/             # SSE: publisher, subscriber, router
│       ├── queue/              # dispatcher (ARQ), scheduler (modality semaphore)
│       ├── artifacts/          # artifact CRUD + presigned URL refresh
│       ├── uploads/            # multipart upload + presigned PUT URL
│       ├── status/             # GET /status — providers, job counts, GPU info
│       ├── auth/               # API key middleware
│       └── providers/          # hexagonal layer
│           ├── base.py         # Port: BaseProvider interface
│           ├── registry.py     # provider catalog
│           ├── stub/           # always-available test/dev adapter
│           ├── diffusers/      # HuggingFace Diffusers (image, video)
│           ├── local_llm/      # Ollama + HF Transformers (text)
│           ├── local_tts/      # XTTS / Kokoro / Piper (TTS)
│           └── local_stt/      # faster-whisper / openai-whisper (STT)
├── workers/
│   └── main.py                 # ARQ worker entrypoint
├── migrations/                 # Alembic migrations
├── grafana/
│   ├── provisioning/           # auto-provisioned datasource + dashboard loader
│   └── dashboards/             # local_ai_gateway.json — pre-built Grafana dashboard
├── prometheus.yml              # scrape config (targets host API at :8000/metrics)
├── docs/adr/                   # Architecture Decision Records
├── tests/
├── docker-compose.yml          # Postgres + Redis + MinIO + Prometheus + Grafana
├── .env.example
├── Makefile
└── pyproject.toml
```

---

## Quick start (development — Mac or Ubuntu without GPU)

### 1. Clone and install

```bash
git clone <repo-url> local-ai-gateway
cd local-ai-gateway

python3.12 -m venv .venv
source .venv/bin/activate

make dev-install
```

### 2. Configure System Dependencies

```bash
make sys-deps    # Installs ffmpeg and imagemagick (requires sudo)
```

### 3. Configure

```bash
make cp-env    # copies .env.example → .env
# No changes needed for local dev — defaults work out of the box
```

### 3. Start infrastructure

```bash
make up
# Starts: PostgreSQL 16 · Redis 7 · MinIO · Prometheus · Grafana
# MinIO console:  http://localhost:9001  (minioadmin / minioadmin123)
# Grafana:        http://localhost:3000  (admin / admin)
# Prometheus:     http://localhost:9090
```

### 4. Apply database migrations

```bash
make db-upgrade
```

Hay dos revisiones:

| Revisión | Qué hace |
|---|---|
| `7b8bb7dc02fa` | **Baseline** — crea las 7 tablas desde los modelos. Una base nueva queda lista con esto. |
| `29d01702ba9c` | **Reparación** — renombra `artifacts.extra_metadata` y `worker_runtimes.runtime_metadata` a `extra_data`. |

La segunda existe porque el esquema se creó durante meses con `create_all` y los
campos se renombraron en los modelos sin migración. El desajuste **no era
cosmético**: el INSERT de un artefacto fallaba con `UndefinedColumnError`, así
que el plano de jobs no podía guardar **ningún** artefacto — el job corría,
llamaba al proveedor, subía el archivo a MinIO, y reventaba al registrar la fila.

Es **condicional**: renombra sólo si la columna vieja existe y la nueva no. Tiene
que ser un no-op en dos casos que conviven — bases nuevas que ya nacen
correctas, y bases viejas ya reparadas a mano. Un `alter_column` incondicional
dejaría `upgrade head` roto justo donde no debía hacer nada.

**Si tu base ya existía y estaba correcta**, márcala sin re-ejecutar nada:

```bash
.venv/bin/python -m alembic stamp head
```

**Las dos vías nunca están activas a la vez.** En desarrollo el arranque crea las
tablas desde los modelos, que es cómodo; en producción **no las crea y sólo
comprueba** que la base esté en la última revisión:

| `ENVIRONMENT` | Al arrancar |
|---|---|
| `development` | `create_all` desde los modelos |
| `production` | verifica `alembic_version` contra la última revisión, y **no arranca** si no coincide |

Se apaga solo en producción, sin depender de que nadie lo configure — un default
peligroso que hay que acordarse de desactivar termina activo el día que se
despliega con prisa. Para forzarlo (una base efímera de pruebas de carga, por
ejemplo): `DB_AUTO_CREATE_TABLES=true`, explícito.

Si la base no está migrada, el arranque falla con las dos salidas posibles:

```
La base está en la revisión 7b8bb7dc02fa y el código espera 29d01702ba9c.
Correr `alembic upgrade head` antes de arrancar. Si la base ya tiene el esquema
correcto pero nunca se marcó, `alembic stamp head`.
```

Por qué no arrancar en vez de avisar: un esquema viejo no da un error limpio, da
fallos parciales y tardíos — un INSERT que revienta **cuando ya se llamó al
proveedor y se subió el archivo**. Eso se diagnostica mucho peor que un servicio
que no levanta. Es exactamente cómo se descubrió el desajuste de las columnas de
metadatos.

> `create_all` crea lo que falta pero **no altera lo que ya existe**. Por eso la
> doble vía era peligrosa: un campo renombrado en los modelos se quedaba con el
> nombre viejo en la base, en silencio, hasta que algo fallaba en caliente.

### 5. Start the API and worker

```bash
# Terminal 1
make api
# → http://localhost:8000/api/v1/docs

# Terminal 2
make worker
```

### 6. Test the full flow

```bash
# Create a job (uses the stub provider — no GPU needed)
curl -X POST http://localhost:8000/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "image_generation",
    "provider": "stub",
    "model": "stub-model",
    "input": {
      "prompt": "A cyberpunk motorcycle in the rain",
      "width": 1024,
      "height": 1024,
      "steps": 30
    }
  }'
# → {"id": "abc-123", "status": "queued", ...}

# Subscribe to SSE progress (in another terminal)
curl -N http://localhost:8000/api/v1/jobs/abc-123/events

# Check final result
curl http://localhost:8000/api/v1/jobs/abc-123
```

---

## Ubuntu setup (with real AI engines)

### 1. Clone and install base

```bash
git clone <repo-url> local-ai-gateway
cd local-ai-gateway

python3.12 -m venv .venv
source .venv/bin/activate
make dev-install
```

### 2. Configure for Ubuntu

```bash
make cp-env
nano .env   # or your editor of choice
```

Enable the providers you have installed:

```bash
# In .env:
ENABLE_PROVIDER_DIFFUSERS=true
ENABLE_PROVIDER_LOCAL_LLM=true
ENABLE_PROVIDER_LOCAL_TTS=true

# Point to your already-downloaded models:
DIFFUSERS_MODEL_PATH_STABLE_DIFFUSION_XL=/path/to/your/sdxl
LOCAL_LLM_BACKEND=ollama        # if Ollama is running
LOCAL_TTS_ENGINE=xtts
```

### 3. Diffusers models

The provider reads model paths from env vars. If a path isn't set, it downloads from HuggingFace Hub on first use.

```bash
# Env var convention: DIFFUSERS_MODEL_PATH_{MODEL_ID_UPPERCASED}
DIFFUSERS_MODEL_PATH_STABLE_DIFFUSION_XL=/data/models/sdxl
DIFFUSERS_MODEL_PATH_STABLE_DIFFUSION_V1_5=/data/models/sd15
DIFFUSERS_MODEL_PATH_SDXL_TURBO=/data/models/sdxl-turbo
```

Supported Diffusers models out of the box:

| model_id | Pipeline | Job type |
|---|---|---|
| `stable-diffusion-xl` | StableDiffusionXLPipeline | image_generation |
| `stable-diffusion-v1-5` | StableDiffusionPipeline | image_generation |
| `sdxl-turbo` | AutoPipelineForText2Image | image_generation |
| `stable-diffusion-inpaint` | StableDiffusionInpaintPipeline | image_edit |
| `stable-diffusion-xl-refiner` | StableDiffusionXLImg2ImgPipeline | image_edit |
| `zeroscope-v2` | TextToVideoSDPipeline | video_generation |
| `stable-video-diffusion` | StableVideoDiffusionPipeline | video_generation |

### 4. LLM models (Ollama)

```bash
ollama pull llama3.2
ollama pull mistral
ollama pull qwen2.5
# ...any model from ollama.com/library
```

Supported model IDs (add more in `src/modules/providers/local_llm/config.py`):
`llama3.2`, `llama3.2:3b`, `mistral`, `mixtral`, `qwen2.5`, `deepseek-r1`, `codellama`

### 5. Speech-to-text (Whisper)

```bash
pip install faster-whisper   # recommended — 4× faster than openai-whisper
# or: pip install openai-whisper  (fallback)
```

In `.env`:
```bash
ENABLE_PROVIDER_LOCAL_STT=true
STT_MODEL_SIZE=base          # tiny | base | small | medium | large-v3
STT_DEVICE=auto              # auto | cuda | cpu
STT_COMPUTE_TYPE=float16     # float16 (GPU) | int8 (CPU)
# STT_MODEL_PATH=/data/models/whisper   # optional local path
```

### 6. Start everything

```bash
make up          # infra services
make db-upgrade  # migrations

# Terminal 1
make api

# Terminal 2
make worker
```

---

## API reference

Interactive docs: `http://localhost:8000/api/v1/docs`

### Create a job

```
POST /api/v1/jobs
Authorization: Bearer <api-key>
```

```json
{
  "type": "image_generation",
  "priority": "normal",
  "provider": "diffusers",
  "model": "stable-diffusion-xl",
  "input": {
    "prompt": "A cinematic cyberpunk motorcycle in the rain",
    "negative_prompt": "blurry, distorted",
    "width": 1024,
    "height": 1024,
    "steps": 30,
    "guidance_scale": 7.5
  }
}
```

Returns `202 Accepted` with the job object.

### Subscribe to progress (SSE)

```
GET /api/v1/jobs/{job_id}/events
Authorization: Bearer <api-key>
```

Events stream:

```
event: job_created
data: {"event_type":"job_created","job_id":"...","status":"queued",...}

event: started
data: {"event_type":"started","job_id":"...","status":"running","progress_percent":0.0,...}

event: progress
data: {"event_type":"progress","job_id":"...","progress_percent":45.0,"message":"Denoising step 14/30",...}

event: artifact_ready
data: {"event_type":"artifact_ready","job_id":"...","artifact_url":"http://...","metadata":{"artifact_type":"image"},...}

event: completed
data: {"event_type":"completed","job_id":"...","status":"completed","progress_percent":100.0,...}
```

The connection closes automatically on terminal events (`completed`, `failed`, `cancelled`).  
On reconnect, send `Last-Event-ID` to replay missed events.

### Upload a file (input for STT / img2img)

```bash
# Direct multipart upload (max 500 MB)
curl -X POST http://localhost:8000/api/v1/uploads \
  -H "Authorization: Bearer your-key" \
  -F "file=@/path/to/audio.wav"
# → {"storage_key": "uploads/client-id/abc123/audio.wav"}

# Or get a presigned PUT URL and upload directly to MinIO
curl -X POST http://localhost:8000/api/v1/uploads/presigned \
  -H "Authorization: Bearer your-key" \
  -H "Content-Type: application/json" \
  -d '{"filename": "audio.wav", "content_type": "audio/wav"}'
# → {"upload_url": "http://...", "storage_key": "..."}
```

Use the `storage_key` as input when creating a job (e.g. STT transcription).

### Download artifacts

```bash
# Metadata + fresh presigned URL
GET /api/v1/artifacts/{id}

# 302 redirect → direct download (browser / curl friendly)
GET /api/v1/artifacts/{id}/download

# All artifacts for a job
GET /api/v1/jobs/{id}/artifacts
```

### System status

```bash
curl http://localhost:8000/api/v1/status
# → { "providers": [...], "jobs": {"queued": 2, "running": 1, ...}, "gpu": {...} }
```

### Other endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/jobs` | List jobs (filterable by status, type, priority, provider) |
| `GET` | `/api/v1/jobs/{id}` | Get job with artifacts |
| `DELETE` | `/api/v1/jobs/{id}` | Cancel a job |
| `GET` | `/api/v1/providers` | List registered providers and capabilities |
| `GET` | `/api/v1/status` | Providers, job counts, GPU/VRAM info |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (checks DB, Redis) |
| `GET` | `/metrics` | Prometheus metrics |

### Example payloads

**Text generation (Ollama):**
```json
{
  "type": "text_generation",
  "provider": "local_llm",
  "model": "llama3.2",
  "input": {
    "prompt": "Explain quantum entanglement in simple terms",
    "system_prompt": "You are a helpful assistant.",
    "max_tokens": 1024,
    "temperature": 0.7
  }
}
```

**Text to speech (XTTS):**
```json
{
  "type": "text_to_speech",
  "provider": "local_tts",
  "model": "xtts_v2",
  "input": {
    "text": "Hello, this is a test audio.",
    "voice": "es_male_01",
    "language": "es",
    "output_format": "wav"
  }
}
```

    ]
  }
}
```

**Autonomous Mission (CrewAI):**
```json
{
  "type": "autonomous_mission",
  "priority": "normal",
  "provider": "orchestrator",
  "input": {
    "prompt": "Genera un video de 3 escenas sobre la historia de Machu Picchu con voz y subtítulos"
  }
}
```
The orchestrator will plan the scenes, generate scripts, images, audio, and finally assemble the video.

---

## Observability

Prometheus + Grafana are included in `docker-compose.yml` — no extra setup needed.

```bash
make up   # starts everything including Prometheus and Grafana
```

| Service | URL | Credentials |
|---|---|---|
| **Grafana dashboard** | http://localhost:3000 | admin / admin |
| **Prometheus** | http://localhost:9090 | — |
| **Metrics endpoint** | http://localhost:8000/metrics | — |

Grafana opens directly on the pre-built **Local AI Gateway** dashboard with:

- **Jobs completed / Active / Queue depth / Success rate** — live stat panels
- **Job throughput** — rate per second by status (completed / failed / retried)
- **Active jobs by provider** — see when your GPU is busy
- **Inference duration p50 / p95 / p99** — latency percentiles per provider
- **Queue depth by priority** — high / normal / low lanes
- **Failed jobs over time** — spikes = provider problems

Custom metrics exposed (all prefixed `gateway_`):

| Metric | Type | Labels |
|---|---|---|
| `gateway_jobs_total` | Counter | `job_type`, `status`, `provider` |
| `gateway_active_jobs` | Gauge | `provider`, `job_type` |
| `gateway_queue_depth` | Gauge | `priority` |
| `gateway_inference_duration_seconds` | Histogram | `provider`, `job_type` |

---

## Authentication

Set `API_KEYS` in `.env` as a comma-separated list:

```bash
API_KEYS=your-key-here,optional-second-key
```

Generate a key:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Send with requests:
```bash
# Bearer token
curl -H "Authorization: Bearer your-key-here" ...

# Or API key header
curl -H "X-API-Key: your-key-here" ...
```

If `API_KEYS` is empty, auth is disabled (development mode).

---

## Adding a new provider

1. Create `src/modules/providers/{name}/provider.py` implementing `BaseProvider`
2. Add a feature flag to `.env.example`: `ENABLE_PROVIDER_{NAME}=false`
3. Register it in `src/api/lifespan.py` under the flag check
4. Add models to `WorkerSettings.functions` if needed

The rest of the system (API, queue, SSE, storage) requires zero changes.

---

## Development

```bash
make lint       # ruff linter
make format     # auto-format
make typecheck  # mypy
make test       # pytest with coverage

# Generate a new DB migration after changing models
make db-migrate m="add new field to jobs"
make db-upgrade
```

---

## Architecture decisions

See [`docs/adr/`](docs/adr/) for the full rationale behind every major decision:

- [001 — Stack selection](docs/adr/001-stack-selection.md)
- [002 — Modular + Hexagonal architecture](docs/adr/002-modular-hexagonal-pattern.md)
- [003 — ARQ over Celery/RQ](docs/adr/003-arq-over-celery-rq.md)
- [004 — MinIO for storage](docs/adr/004-minio-for-storage.md)
- [005 — SSE with Redis Pub/Sub](docs/adr/005-sse-with-redis-pubsub.md)

---

## Gateway de modelos (cloud + local)

Además del plano de jobs, este repo expone un **plano síncrono OpenAI-compatible**
para que cualquier proyecto llame a modelos sin instalar nada: ni CLIProxyAPI, ni
cuentas, ni Ollama, ni Langfuse. Todo eso vive acá una sola vez.

Un mismo endpoint cubre Gemini, Codex y Claude (por CLIProxyAPI, con OAuth) y los
modelos locales de Ollama. Si se agota la cuota cloud, la petición cae sola a la GPU
de esta máquina.

> Las secciones anteriores (en inglés) documentan el plano de jobs original y la
> arquitectura del repo. Esta y las siguientes cubren el gateway de modelos. Son el
> mismo servicio: dos puertas, no dos sistemas.

### Índice

- ▶️ [Arranque](#arranque)
- 🔀 [Los dos planos](#los-dos-planos)
- ⚡ [Plano síncrono `/v1/*`](#plano-síncrono-v1)
  - [Autenticación](#autenticación) · [Chat](#chat) · [Búsqueda web](#búsqueda-web)
  - [Visión](#visión) · [Salida estructurada](#salida-estructurada) · [Imágenes](#imágenes)
    · [Procedencia de las imágenes](#procedencia-generada-vs-encontrada-en-la-web)
  - [Streaming](#streaming) · [Function calling](#function-calling)
  - [Embeddings](#embeddings) · [Evaluación (Jev)](#evaluación-jev) · [Modelos locales](#modelos-locales)
  - [Errores](#errores-y-reintentos)
- 📦 [Plano de jobs `/api/v1/jobs`](#plano-de-jobs-apiv1jobs)
- ⚙️ [Configuración](#configuración)
  - [Cadenas y fallback](#cadenas-de-modelos-y-fallback) · [Circuit breaker](#circuit-breaker)
  - [Watchdog](#watchdog) · [Precios](#precios) · [Variables](#variables-de-entorno)
- 🐍 [SDK de Python](#sdk-de-python)
- 📈 [Observabilidad](#observabilidad)
- 🎚️ [Routing por intención (tiers)](#routing-por-intención-tiers) · [Descubrir el gateway](#descubrir-qué-ofrece-el-gateway-sin-leer-esto) · [Mapa de capacidades (prober)](#mapa-de-capacidades-prober)
- ⚖️ [Comparar modelos](#comparar-modelos-evals)
- 🤖 [Clientes agénticos](#clientes-agénticos) · [Servicio nativo](#servicio-nativo-que-funcione-siempre)
- 🧩 [Extender](#extender) · [Resolución de problemas](#resolución-de-problemas) · [Desarrollo](#desarrollo)
- ✅ [Qué está verificado y qué no](#qué-está-verificado-y-qué-no)

---

## Arranque

```bash
docker compose up -d          # cliproxy, postgres, redis, minio, clickhouse, langfuse
make serve                    # el gateway en 0.0.0.0:8000
make worker                   # el worker de jobs (sólo si vas a usar el plano async)
```

Eso sirve para trabajar. Para que quede sirviendo **siempre**, incluso tras reiniciar
la máquina, ver [Servicio nativo](#servicio-nativo-que-funcione-siempre).

Antes del primer uso hay que conectar las cuentas cloud una vez —
ver [CLIPROXY-AUTH.md](docs/CLIPROXY-AUTH.md).

Para usarlo desde otros dispositivos del WiFi, ver [RED-LOCAL.md](docs/RED-LOCAL.md).

---

## Los dos planos

| | `/v1/*` (síncrono) | `/api/v1/jobs` (asíncrono) |
|---|---|---|
| Respuesta | inmediata | encolada, con progreso por SSE |
| Para qué | chat, búsqueda, visión, JSON tipado, imagen | lotes, tareas largas, salidas que son archivos |
| Salidas | en el cuerpo de la respuesta | artefactos en MinIO, con URL firmada |
| Concurrencia | 16 simultáneas hacia cloud | semáforo por modalidad, para no reventar la VRAM |

Los dos comparten los mismos proveedores y la misma traducción. No son dos sistemas:
son dos puertas.

---

## Plano síncrono `/v1/*`

```
POST /v1/chat/completions     chat, búsqueda web, visión y salida estructurada
POST /v1/images/generations   generación de imagen (desde texto)
POST /v1/images/edits         edición de imagen (desde una foto, image-to-image)
POST /v1/embeddings           vectores para búsqueda semántica y RAG (apagado: sin modelos)
POST /v1/evaluate             evaluación: estado + preguntas tipadas → probabilidades (Jev)
POST /typesafe/v1/systemone   lo mismo, con la API de TypeSafe (para su SDK oficial)
GET  /v1/models               inventario (cloud + local + tiers)
GET  /v1/capabilities         qué sabe hacer cada modelo + a qué resuelve cada tier
GET  /admin/*                 cuentas, cuota, prioridad, modelos, tiers (ver «Cuentas»)
```

### `X-Proxima-Project` es obligatoria

**Cambio que rompe a los consumidores que no la manden.** Toda petición a `/v1/*`
tiene que declarar qué sistema la hace:

```bash
-H "X-Proxima-Project: tienda-fotos"
```

Sin ella, **400** con `type: invalid_project` y `retryable: false` — reintentar
no arregla una cabecera que falta.

Por qué se fuerza, con el número que lo motivó: sobre 3.386 peticiones reales el
**97,8 % cayó en un balde `default`** porque la cabecera era opcional. Con eso,
"quién gastó más" tenía una sola respuesta y era inútil. Un default silencioso es
peor que un error: parece que el dato existe.

**Forma:** kebab-case de 3 a 40 caracteres — `^[a-z][a-z0-9-]{2,39}$`. Sale de
los nombres que ya se usaban (`rag`, `demo-costos`, `desde-github`), así que no
obliga a renombrar nada. Se rechazan mayúsculas, espacios, acentos y guiones
bajos: `Tienda`, `tienda ` y `tienda-fotos` serían tres proyectos distintos en el
reporte, y un typo no puede partir la contabilidad en silencio.

`default` se rechaza explícitamente aunque venga declarado — era el balde de lo
no atribuido, y aceptarlo dejaría reproducir el mismo agujero con un valor que
*parece* declarado.

**Salida de emergencia**, si algún consumidor no se puede actualizar a tiempo:

```env
LLM_REQUIRE_PROJECT=false
```

Vuelve al comportamiento anterior sin desplegar código. La métrica
`gateway_llm_project_rejected_total{client}` dice **cuál** cliente está sin
migrar, que es lo único accionable cuando justamente falta el proyecto.

En el SDK `project` pasó a ser un argumento **obligatorio** y se valida al
construir el cliente, no en la primera llamada — así el servicio revienta al
arrancar y no de noche en producción:

```python
SyncGateway("http://192.168.1.12:8000", api_key=CLAVE, project="tienda-fotos")
```

### Autenticación

Todas las rutas exigen `Authorization: Bearer <clave>`, con las claves de `API_KEYS`
en el `.env` (varias separadas por coma, para poder revocar una sola).

**Con `API_KEYS` vacío el gateway queda abierto.** Es el modo cómodo para desarrollo
en local, y es exactamente lo que no debe usarse escuchando en la red.

### Chat

```bash
curl -X POST http://192.168.1.12:8000/v1/chat/completions \
  -H "Authorization: Bearer $CLAVE" \
  -H "Content-Type: application/json" \
  -H "X-Proxima-Project: mi-app" \
  -d '{
    "messages": [{"role": "user", "content": "¿Capital de Perú?"}],
    "max_tokens": 100
  }'
```

`model` es **opcional**: sin él manda la cadena de `routing.yaml`. Un consumidor no
debería tener que saber qué modelo está vivo hoy.

`X-Proxima-Project` no es decorativo: separa el costo y las trazas por consumidor.
Sin él, todo el gasto cae en un mismo balde y los reportes no sirven.

| Cabecera | Efecto |
|---|---|
| `X-Proxima-Project` | dimensiona costo y trazas |
| `X-Proxima-No-Cache` | salta el cache en esta llamada |
| `X-Proxima-Client` | etiqueta libre para el histórico |
| `X-Proxima-No-Fallback` | recorta la cadena a 1: falla en vez de degradar, tanto ante error como ante circuito abierto |

### Búsqueda web

Se pide con un bloque de tool, igual que en OpenAI:

```json
{
  "messages": [{"role": "user", "content": "Precio del Bitcoin hoy. Cita la URL."}],
  "tools": [{"type": "web_search"}],
  "max_tokens": 300
}
```

**Acá está buena parte del valor del gateway.** Cada proveedor expone la búsqueda de
una forma distinta e incompatible:

| Proveedor | Cómo se pide de verdad |
|---|---|
| Google | superficie nativa `/v1beta/models/{m}:generateContent` con `tools:[{googleSearch:{}}]` |
| OpenAI | otro endpoint entero, `/v1/responses` con `web_search_preview` |
| Anthropic | `web_search_20250305` + una cabecera beta |

Tú mandas **una sola forma** — cualquiera de las tres, el gateway las acepta todas — y
él traduce a la que corresponda al modelo que resuelva. Medido: el bloque de Gemini
sobre `/v1/chat/completions` lo **descarta** el proxy, y el modelo contesta "no tengo
acceso a información en tiempo real". Por eso hace falta la traducción.

La respuesta trae las fuentes ya extraídas:

```json
{
  "choices": [{"message": {"role": "assistant", "content": "..."}}],
  "proxima": {
    "searched": true,
    "sources": [
      {"uri": "https://binance.com/...", "title": "binance.com"},
      {"uri": "https://coinmarketcap.com/...", "title": "coinmarketcap.com"}
    ]
  }
}
```

`searched` y `sources` son señales **distintas**: un modelo puede buscar y luego citar
en prosa sin emitir la referencia estructurada. Deducir una de la otra da falsos
negativos.

**En la práctica:** cuando la sirve Gemini vienen 3-4 fuentes con `uri` y `title`.
Si Gemini está saturado y la cadena cae a Codex, `searched` sigue en `true` pero
`sources` puede volver **vacío** — Codex a menudo cita dentro del texto sin emitir la
anotación. Si tu caso depende de tener fuentes estructuradas, fuerza
`model: "gemini-3-flash"` en vez de dejar que decida la cadena, y maneja el error si
está caído.

### Visión

Contenido multimodal en la forma de OpenAI. El gateway lo pasa tal cual, así que
funciona con cualquier modelo que soporte imágenes:

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "¿De qué color es esta imagen?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KG..."}}
    ]
  }],
  "max_tokens": 100
}
```

En Python:

```python
import base64, pathlib
uri = "data:image/png;base64," + base64.b64encode(pathlib.Path("foto.png").read_bytes()).decode()

gw.chat([{"role": "user", "content": [
    {"type": "text", "text": "¿Qué hay en la foto?"},
    {"type": "image_url", "image_url": {"url": uri}},
]}])
```

Verificado con `gemini-3-flash` y `gpt-5.4-mini`. También acepta URLs públicas en vez
de data URIs, según lo que soporte el modelo de arriba.

### Salida estructurada

Se pide con el `response_format` estándar de OpenAI, y el gateway **hace que se
cumpla también en los proveedores que descartan ese campo**, que son la mayoría:

```json
{
  "messages": [{"role": "user", "content": "Extrae: 'iPhone 15 Pro Max de Apple'"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "Producto",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "nombre": {"type": "string"},
          "categoria": {"type": "string", "enum": ["telefono", "laptop", "otro"]}
        },
        "required": ["nombre", "categoria"]
      }
    }
  }
}
```

El objeto **ya validado** viene aparte, para no obligarte a re-parsear el texto:

```json
{
  "choices": [{"message": {"content": "{\"nombre\":\"iPhone 15 Pro Max\",...}"}}],
  "proxima": {"parsed": {"nombre": "iPhone 15 Pro Max", "categoria": "telefono"},
              "repairs": 0, "cache": "miss"}
}
```

Qué hace por dentro, y por qué (ver [F2-GUARD-EVIDENCE.md](docs/F2-GUARD-EVIDENCE.md)):

1. Manda el schema en `response_format` **y** dentro de la conversación, con los
   valores de cada enum escritos. Gemini y Claude no ven el primero; el segundo es el
   único sitio donde les llega el contrato.
2. Si la respuesta no valida, **repara**: cita el error exacto y vuelve a enunciar los
   campos.
3. Si sigue fallando, reintenta **sin la conversación original**: cuando el contexto es
   lo que descarriló al modelo, insistir sobre él lo vuelve a descarrilar.
4. Agotados los tres intentos, **levanta** con el detalle de cada uno. Nunca un objeto
   a medias ni defaults inventados.

Medido: con schema simple `response_format` basta; con unión discriminada y enums de
valores arbitrarios, el modelo escribe prosa donde va la constante — y con el guard
sale bien al primer intento.

Si el schema no se cumple, la respuesta es **422** (el upstream contestó, lo que no
cumple es el contenido) con los intentos detallados. No un 502.

El resultado se **cachea**: la misma petición con el mismo schema no se vuelve a pagar.
La clave incluye el proyecto, así que dos consumidores no comparten entrada.

### Imágenes

```bash
curl -X POST http://192.168.1.12:8000/v1/images/generations \
  -H "Authorization: Bearer $CLAVE" -H "Content-Type: application/json" \
  -d '{"prompt": "un cubo rojo sobre fondo blanco", "size": "1024x1024"}'
```

Respuesta, en la forma que pidas con `response_format` (default OpenAI: `b64_json`):

```json
// response_format: "b64_json" (default) → base64 pelado
{"model": "gemini-3.1-flash-image",
 "data": [{"b64_json": "/9j/4AAQ...", "proxima_origin": "generated"}]}
// response_format: "url" → data-URI
{"model": "gemini-3.1-flash-image",
 "data": [{"url": "data:image/jpeg;base64,/9j/4AAQ...", "proxima_origin": "generated"}]}
```

Por debajo hay dos vías incompatibles y el gateway las esconde: Gemini entrega la
imagen **dentro de un mensaje de chat**, mientras que los modelos de OpenAI usan
`/v1/images/generations` con base64 pelado.

**Un modelo de imagen también funciona por `/v1/chat/completions`.** Es lo que
hace un cliente que habla OpenAI y no distingue endpoints, así que el gateway lo
soporta: si el modelo pedido está en una cadena de imagen, la petición se enruta
a la cadena de imagen y la respuesta trae la imagen en `message.images[]`. Antes
caía en la cadena de chat —toda de texto— y el primer fallo la degradaba a un
modelo que contestaba "soy un modelo de lenguaje, no puedo generar imágenes".
Con `stream: true` devuelve 400: una imagen llega entera o no llega.

**La imagen tarda mucho más que el chat** — medido, entre 30 s y 148 s para la misma
petición según la carga de arriba. Por eso tiene su propio timeout
(`CLIPROXY_IMAGE_TIMEOUT_S`, 420 s por defecto): con el de chat se cancelaría a mitad,
gastando la cuota sin traer nada.

Para lotes o cuando no quieras esperar, usa el [plano de jobs](#plano-de-jobs-apiv1jobs):
la imagen queda como artefacto en MinIO con URL firmada.

#### Procedencia: generada vs. encontrada en la web

**Toda imagen que salga de este gateway dice de dónde vino.** No es un detalle
de contabilidad: decide si la podés publicar.

```json
"proxima_origin": "generated"   // la creó el modelo. Es tuya
"proxima_origin": "web"         // es una fotografía de un tercero
```

De dónde sale la segunda: `geminiweb/nano-banana-web` entra por la app web de
Gemini, y esa app, cuando no puede generar, **ofrece buscar imágenes en
internet**. Antes esas fotos llegaban por el mismo campo que las generadas, con
HTTP 200 y sin ninguna marca. Medido contra la instancia — pidiendo "fotos
reales de la torre Eiffel" con la cuota agotada:

| Origen | Qué es |
|---|---|
| `upload.wikimedia.org` | Wikimedia Commons: libre, **pero la licencia varía por archivo y casi siempre exige atribución** |
| `c8.alamy.com` | Agencia de stock **comercial**. Con marca de agua. Se paga |
| `quiltripping.com` | Blog personal. Copyright del autor, sin licencia declarada |

Publicar eso en una ficha de producto es un problema de licencia, no de calidad.

**Por eso el default es fallar.** Una respuesta sin ninguna imagen generada se
trata como fallo reintentable: la cadena salta al siguiente candidato
(`gpt-image-2`) en vez de entregar algo que no se pidió.

```json
{"error": {"message": "el modelo no generó ninguna imagen: devolvió 1 de una
  búsqueda web (upload.wikimedia.org), que son fotografías de terceros y no obra
  del modelo. Para recibirlas igualmente, mandá la cabecera
  X-Proxima-Allow-Web-Images: 1", "type": "upstream_unavailable"}}
```

Se eligió opt-in y no "etiquetar y seguir sirviendo" por una razón: etiquetar
sin cambiar el default sólo arregla al cliente que lee la etiqueta, y el que más
lo necesita es justamente el que no sabe que existe.

**El circuito se abre por capacidad, no por modelo.** Importa justo acá: cuando
la cuota diaria de generación se agota, el gateway apaga **la generación** de
ese modelo —no el modelo— hasta medianoche UTC. Si apagara el modelo entero
dejaría de preguntar exactamente en el estado en que la búsqueda es lo único que
responde, que es la situación para la que existe la cabecera.

En la práctica, con la cuota agotada:

```bash
# sin cabecera → el modelo se saltea, la cadena cae a gpt-image-2
# con cabecera → el modelo se intenta igual, y devuelve las de la web
```

En Redis se ve como una clave aparte, `breaker:open:<modelo>#generation`,
distinta de la global `breaker:open:<modelo>`. `/health` las reporta en
`open_scopes`: un modelo con `open: false` y una capacidad apagada **no está
sano**, y decir sólo lo primero escondía media verdad.

#### Pedirlas a propósito

Si tu pipeline las quiere —como candidatas a filtrar, no como entregables—:

```bash
curl -X POST http://192.168.1.12:8000/v1/images/generations \
  -H "Authorization: Bearer $CLAVE" -H "X-Proxima-Project: mi-pipeline" \
  -H "X-Proxima-Allow-Web-Images: 1" \
  -H "Content-Type: application/json" \
  -d '{"model": "geminiweb/nano-banana-web", "prompt": "Muéstrame fotos reales de la torre Eiffel"}'
```

Cada item trae entonces con qué auditarla:

```json
{ "b64_json": "...",
  "proxima_origin": "web",
  "proxima_source_url": "https://upload.wikimedia.org/.../Eiffel_Tower_Paris_01.JPG",
  "proxima_title": "[Image 1]",
  "proxima_alt": "real photos Eiffel Tower Paris France" }
```

`proxima_source_url` es **la URL del sitio de origen**, no un proxy de Google —
verificado. Es lo que permite filtrar por dominio antes de mirar la imagen:
`alamy.com`, `shutterstock.com` y compañía se descartan sin más. `title` viene
genérico (`[Image N]`) y `alt` es un eco de la consulta; el campo con valor es
la URL.

Las generadas llevan `proxima_origin: "generated"` y **ninguna URL**: la que
tienen apunta al almacenamiento interno del proveedor y no identifica
procedencia alguna, así que no se inventa un campo que no significaría nada.

Tres límites antes de construir sobre esto:

1. **No es una API de búsqueda.** Es un efecto colateral de la app de chat.
   Aparece sólo si el prompt le da pie —"muéstrame fotos reales de X" buscó,
   "genera una imagen de X" no— y no controlás cuántas devuelve, ni el tamaño,
   ni hay paginación.
2. **No es determinista.** El mismo prompt puede generar un día y buscar al
   otro, según cómo esté la cuota. Tu pipeline no puede depender de adivinar
   cuál le tocó: por eso el default falla en vez de entregar lo que sea.
3. **Es ingeniería inversa.** Sin contrato de API, se rompe cuando Google
   cambie la app web.

Sirven como **fuente de referencias**; no como entregable publicable. Quién
puede usar qué es una decisión de política que la procedencia hace auditable,
pero no resuelve.

### Edición de imagen (image-to-image)

Generar y editar no son lo mismo y ninguna reemplaza a la otra. Generar inventa
desde el prompt; **editar parte de una foto real y preserva la identidad de lo que
hay en ella** — que es lo único que sirve cuando la imagen tiene que ser del
producto que de verdad vendes, no de uno que se le parece.

Es `multipart/form-data`, no JSON, porque la foto sube como archivo:

```bash
curl -X POST http://192.168.1.12:8000/v1/images/edits \
  -H "Authorization: Bearer $CLAVE" \
  -H "X-Proxima-Project: mi-tienda" \
  -F "image=@producto.png" \
  -F "prompt=Coloca esta taza sobre una mesa de madera rústica, luz de mañana, foto lifestyle de ecommerce. Mantén la taza idéntica."
```

La respuesta tiene la misma forma que `/v1/images/generations` y respeta
`response_format` igual (default `b64_json`).

`image` se puede repetir para dar varias referencias en una sola petición
(producto + fondo de marca, por ejemplo):

```bash
  -F "image=@producto.png" -F "image=@fondo-marca.png"
```

**No mandes `size`.** Medido contra `gpt-image-2`: omitiéndolo, la salida hereda la
proporción de la foto de entrada (1254x1254 → 1254x1254), que es casi siempre lo
que quieres. Pidiendo `1024x1024` sobre esa misma foto devolvió **1402x1122** — ni
cumple lo pedido ni conserva el original. Si necesitas una proporción exacta para
una ficha de producto, recorta después: no hay forma de exigirla acá.

Cadena por defecto (`config/routing.yaml`, ruta `image_edit`):

| Modelo | Vía | Estado |
|---|---|---|
| `gpt-image-2` | `/v1/images/edits` (multipart) | **verificado** contra la instancia |
| `gemini-3.1-flash-image` | bloque `image_url` dentro del chat | implementado, **sin verificar** — su cuota estaba agotada al cablearlo (429, reset 2026-09-05) |
| `geminiweb/nano-banana-web` | app web de Gemini, por cookie | **verificado**, pero APAGADO por defecto — ver abajo |

El orden es ese por eso mismo, no por preferencia: encabeza la cadena lo que está
medido. Si Gemini falla al probarse, el breaker lo saca solo.

`gpt-image-2` y `gpt-image-1.5` necesitan una cuenta **Codex Plus**; con una free
responden `auth_not_found` y la cadena salta al siguiente.

#### Último recurso: la app web de Gemini (`geminiweb/`)

Apagado por defecto. Existe para que la ruta de imagen tenga fondo: la cuota de
`gemini-3.1-flash-image` por antigravity choca contra un tope **semanal**
(medido: 429 con reset a ~116 h) y `gpt-image-2` depende de que la suscripción
Codex Plus siga viva. Si las dos caen, sin esto la cadena se queda sin nada.

No es una API: es la app web de Gemini manejada por
[`gemini_webapi`](https://github.com/HanaokaYuzu/Gemini-API), con la cookie de
sesión del navegador. Verificado end-to-end por este gateway — devolvió un JPEG
de 2048x2048 editando desde una foto.

**Su cuota de imagen es DIARIA y se repone a medianoche UTC.** No llega como un
429 ni como una cabecera: la app lo dice en prosa, y cambiando el verbo entre
respuestas — *"hoy no puedo **crear** más imágenes"*, *"hoy no puedo **generar**
más imágenes"*, ambas capturadas con horas de diferencia. El gateway lo
reconoce y abre el circuito **hasta medianoche UTC** en vez de reintentar cada
dos minutos algo que vuelve mañana.

Cuántas imágenes aguanta: **no es un número fijo y no se puede planificar**. Del
histórico de este gateway, imágenes servidas por día: 96, 95, 63, 60, 38, 33,
25, 18. Google estrangula según carga y según cómo vea la cuenta. Tratalo como
capacidad oportunista, nunca como cuota comprometida. Y ojo: ese histórico
cuenta *respuestas con imagen*, que hasta hace poco incluían las de la web —
ver [Procedencia](#procedencia-generada-vs-encontrada-en-la-web).

Para encenderlo:

```bash
pip install -e ".[geminiweb]"
```

```env
ENABLE_BACKEND_GEMINI_WEB=true
GEMINI_WEB_SECURE_1PSID="..."      # cookie de gemini.google.com
GEMINI_WEB_SECURE_1PSIDTS="..."
```

Las cookies salen del navegador (DevTools → Application → Cookies →
`gemini.google.com`), o automáticamente con `browser-cookie3` si el llavero del
escritorio está desbloqueado.

**Va último en las cadenas por tres razones medidas, no estéticas:**

1. **Fidelidad menor al producto.** Editando la MISMA foto, `gpt-image-2`
   conservó la taza original; esta vía la reinterpretó —asa distinta,
   proporción más alta—. Para un catálogo eso es el fallo que no se puede
   tener: el cliente compra lo que ve.
2. **Es ingeniería inversa.** No hay contrato de API. Cuando Google cambie la
   app web, se rompe sin aviso ni changelog.
3. **La credencial es la sesión ENTERA de una cuenta de Google**, no una API
   key revocable. Si algo sale mal, el alcance es la cuenta completa. Conviene
   una cuenta secundaria, no la principal.

Además: `gemini_webapi` es **AGPL-3.0**, por eso es dependencia opcional y este
repo se distribuye sin ella. Para uso privado en red local no dispara
obligaciones; antes de distribuir el gateway o exponerlo a terceros con esto
activo, revisar la §13 (el uso en red cuenta como distribución).

Lo que este backend **no** hace, y lo declara con `BackendCapabilityError` para
que el routing salte al siguiente: websearch, embeddings, streaming, function
calling y salida estructurada. Y si la app web contesta texto en vez de imagen
—un rechazo, o "no puedo editar"— se levanta un error reintentable en vez de
devolver un 200 con `data: []`.

#### Vigilancia de la sesión y aviso cuando expira

La cookie no es una API key: **expira, y no se recupera sola.** La librería rota
`__Secure-1PSIDTS` en segundo plano, así que el vencimiento corto está cubierto;
pero cuando la sesión muere de verdad —cerraste sesión, cambiaste la contraseña,
Google la invalidó— hace falta un navegador.

Sin vigilancia el fallo es silencioso: la cookie muere, el breaker saca el
backend, y la ruta de imagen se queda sin su último recurso durante días sin que
nadie lo note. Justo hasta el día que además caigan los otros dos.

Por eso hay un monitor propio, aparte del watchdog de routing (que abre
circuitos pero no avisa a nadie):

- Comprueba la sesión cada `GEMINI_WEB_SESSION_CHECK_INTERVAL_S` (30 min por
  defecto) con una sonda barata que **no** gasta cuota de imagen.
- Publica `gateway_gemini_web_session_valid` (1/0) y
  `gateway_gemini_web_session_checks_total{outcome}` para Grafana.
- Avisa **por flanco**: al pasar de viva a muerta, y otra vez al recuperarse.
  Nunca en cada barrido — una alerta repetida se ignora, y una alerta ignorada
  es peor que ninguna. El estado del flanco vive en Redis para que API y worker
  no avisen dos veces de lo mismo.

Canal de aviso (opcional; sin configurar, sólo queda el log y la métrica).
Se configura solo — pide el token sin eco, descubre el chat id y manda una
prueba antes de escribir nada:

```bash
python scripts/telegram_setup.py           # interactivo, una sola vez
python scripts/telegram_setup.py --check   # probar el canal ya configurado
```

Antes hay que crear el bot en **@BotFather** (`/newbot`) y mandarle `/start`:
sin ese primer mensaje tuyo la Bot API no te deja escribir, y el chat id todavía
no existe. Lo que termina en el `.env` es esto:

```env
TELEGRAM_BOT_TOKEN="123456:ABC..."   # de @BotFather
TELEGRAM_CHAT_ID="123456789"         # lo descubre el script por getUpdates
```

El script existe para no tener que abrir
`https://api.telegram.org/bot<token>/getUpdates` en el navegador, que es la
forma más fácil de dejar el token en el historial.

Es un puerto (`src/modules/notifications/`), no una llamada suelta a Telegram:
cambiar a ntfy, un webhook o correo es escribir otro adaptador, sin tocar nada
de lo que detecta el problema.

**Rehacer la sesión** cuando llega el aviso:

```bash
python scripts/gemini_web_login.py           # extrae del navegador y valida
python scripts/gemini_web_login.py --check   # sólo comprobar la actual
```

**Ojo: puede devolver imágenes que NO generó.** Cuando agota su cuota diaria,
la app web ofrece buscar en internet, y esas fotos llegaban mezcladas con las
generadas y sin forma de distinguirlas — medido: pedir "fotos reales de la torre
Eiffel" devolvió 4 archivos de Wikimedia, Alamy y un blog, con HTTP 200. Son
fotografías de terceros: publicarlas en una ficha de producto es un problema de
licencia, no sólo de calidad.

Desde entonces cada imagen viaja con su procedencia, y una respuesta **sin
ninguna imagen generada** es un fallo: la cadena salta al siguiente candidato en
vez de entregar algo que no se pidió. Para recibirlas igualmente hay que pedirlo:

```bash
curl ... -H 'X-Proxima-Allow-Web-Images: 1'
```

Y entonces cada item de `data[]` trae de dónde salió:

```json
{ "b64_json": "...",
  "proxima_origin": "web",
  "proxima_source_url": "https://upload.wikimedia.org/.../Eiffel_Tower_Paris_01.JPG",
  "proxima_alt": "real photos Eiffel Tower Paris France" }
```

Las generadas traen `"proxima_origin": "generated"` y ninguna URL: la que tienen
apunta al almacenamiento interno de Google y no identifica procedencia alguna.

**Mejor que esperar el aviso: renovarla sola.** Hay un timer que corre eso una
vez al día y reinicia el gateway sólo si la cookie cambió — ver
[Servicio nativo](#servicio-nativo-que-funcione-siempre):

```bash
systemctl --user enable --now gemini-web-refresh.timer
```

Ataca el modo de fallo real, que no es que Google te eche: es que **la copia del
gateway se queda quieta**. La librería rota `__Secure-1PSIDTS` sola, pero sólo
mientras hay tráfico, y este backend es el último recurso de la cadena de
imagen — puede pasar días sin una sola petición. Mientras tanto, en Chrome la
misma sesión sigue sana porque vos sí usás `gemini.google.com`. El timer copia
la sana sobre la podrida antes de que la diferencia importe.

**Una vez al día, y ni una más.** Cada corrida abre una sesión autenticada nueva
contra Google al validar; acumularlas invalida la cuenta (el detalle, medido,
está en `gemini_web.py::check_session`). No subas la frecuencia sin leer eso.

Dos cosas pueden dejar el timer sin efecto, y ninguna da error claro:

- **Necesita sesión gráfica iniciada.** El llavero tiene que estar desbloqueado
  para descifrar el store de Chrome. La unidad cuelga de `graphical-session.target`,
  pero si tenés `loginctl enable-linger` y la máquina arranca sin que entres,
  el timer dispara contra un llavero cerrado y no encuentra nada.
- **Lee el disco, no la memoria de Chrome** (ver el aviso de abajo). Con Chrome
  abierto obtiene la última copia volcada, no la del momento. Para el timer
  alcanza — de horas a días de diferencia, contra la semana que tarda en
  pudrirse—, pero explica que la cookie que escribe no sea idéntica a la del
  navegador en ese instante.

**Ojo con el perfil del navegador.** Chrome guarda un almacén de cookies por
perfil (`Default`, `Profile 1`, `Profile 2`…), y `browser-cookie3` lee `Default`
salvo que se le diga otra cosa. Si iniciaste sesión en otro perfil, la
extracción devuelve una cookie vieja de una cuenta distinta — que valida a medias
y confunde el diagnóstico. Para saber cuál perfil tiene la sesión buena, mirá
cuál archivo de cookies se escribió recién:

```bash
ls -la ~/.config/google-chrome/*/Cookies
```

**Antes de extraer, el navegador tiene que volcar sus cookies a disco.** Chrome
las mantiene en memoria y las escribe cada tanto, así que con Chrome abierto se
lee una copia vieja — que es de dónde salen las cookies "muertas" que en
realidad sólo estaban desactualizadas. La secuencia que funciona: abrir
`gemini.google.com`, esperar a que cargue, **cerrar el navegador por completo**,
y recién entonces correr el script. No hace falta mantenerlo cerrado después.

Entrá antes a `gemini.google.com` en el navegador. El script extrae las cookies,
**las valida contra Google antes de escribir nada**, y sólo entonces actualiza
el `.env` (chmod 600). Los valores nunca se imprimen. Después:
`systemctl --user restart aigateway`.

En Chrome bajo Linux hay que correrlo desde la terminal del escritorio, con el
llavero desbloqueado — por SSH no puede descifrar las cookies.

> **Dos trampas más, aprendidas rompiéndolo.**
>
> **1. Cada `init()` abre una sesión nueva contra Google.** La primera versión
> de la sonda forzaba cliente nuevo en cada chequeo, para que uno viejo no diera
> por buena una sesión muerta. Resultado medido en el caché de la librería: **11
> sesiones autenticadas en hora y media**, misma cuenta, desde un servidor — y
> la cuenta terminó invalidada. La sonda que vigilaba la sesión la estaba
> matando. Ahora reutiliza el cliente vivo y refresca el estado con
> `_fetch_user_status()`. Hay test de regresión.
>
> **2. El caché de cookies rotadas iba a `/tmp`.** Ahí es donde la librería
> guarda las cookies YA refrescadas, y `systemd-tmpfiles` vacía `/tmp` en cada
> arranque. El ciclo se cierra solo: reiniciás la máquina, se pierden las
> cookies frescas, se vuelve a la semilla del `.env` —que lleva días
> envejeciendo— y la sesión muere. Se persiste vía
> `GEMINI_WEB_COOKIE_CACHE_DIR` (por defecto
> `~/.proxima-gateway/gemini-web-cache`, chmod 700).
>
> **Cuidado con una trampa de la librería.** `GeminiClient.init()` **no falla**
> con cookies inválidas: intenta, en orden, su caché en disco, las cookies que
> le pasás, y las del navegador local. Con dos cookies basura devolvió éxito.
> Por eso tanto el backend como la sonda exigen además que `access_token` no
> esté vacío: sin eso, el chequeo diría "viva" para siempre y el aviso de
> expiración no llegaría nunca. Hay test de regresión.

#### Cuánta cuota aguanta una Codex Plus

Medido, no estimado. La cuota se lee en los `X-Codex-*` que el panel de
CLIProxyAPI guarda por credencial (`model_quotas` en
`GET /v0/management/auth-files`):

- La ventana es de **300 minutos** (5 h) y es **rolling**, no diaria.
- El pool es **compartido entre modelos**: `gpt-5.4-mini`, `gpt-image-2` y
  `gpt-image-1.5` se movieron juntos. Gastar en texto reduce lo que queda para
  imagen.
- **3 ediciones consecutivas subieron el uso 1 punto** (19% → 20%). Como el
  porcentaje es entero, una llamada cuesta entre 0.17% y 0.67%: la capacidad de
  una ventana está entre **~150 y ~600 imágenes**.

Con el extremo pesimista (150 por ventana ≈ 700/día) sobra para volúmenes de
500–5.000 imágenes/mes, que son ~35 por ventana. El límite que importa no es el
mensual sino la **ráfaga**: un lote grande de golpe puede agotar la ventana y
dejar sin texto al resto del gateway durante horas.

Estos números salen de UNA cuenta y de una tanda corta. Vuelve a medirlos antes
de comprometer un pipeline de producción — el procedimiento es el de arriba:
leer el porcentaje, hacer N llamadas, volver a leerlo.

Desde el SDK:

```python
from proxima_llm import SyncGateway

with SyncGateway("http://192.168.1.12:8000", api_key=CLAVE, project="mi-tienda") as gw:
    out = gw.image_edit("sobre mesa de madera, luz de mañana", "producto.png")
    print(out.model, len(out.images))   # out.images[0].url es un data URI
```

`image_edit` acepta una ruta, bytes, o `(nombre, bytes)` — y una lista de
cualquiera de las tres para varias referencias.

### Streaming

```json
{"messages": [{"role": "user", "content": "..."}], "stream": true}
```

Devuelve SSE estándar (`text/event-stream`) con los chunks **del upstream, sin
reserializar**: cada proveedor mete campos propios (`native_finish_reason`,
`system_fingerprint`) y reconstruir el JSON sólo podría perderlos. La cabecera
`X-Proxima-Served-By` dice qué modelo respondió, porque en streaming el cuerpo no es
nuestro.

Es un camino más estrecho que el normal, por razones que no son pereza:

| | por qué |
|---|---|
| **Fallback sólo hasta el primer byte** | después, cambiar de modelo cosería una respuesta de dos modelos distintos. La cadena se recorre al abrir el stream; a partir de ahí, lo que salga sale |
| **`response_format` no se acepta** → 400 | no se puede validar contra un schema lo que aún no terminó de llegar |
| **Búsqueda web no se acepta** → 501 | usa superficies que no emiten SSE (la nativa de Gemini, `/v1/responses`) |
| **Sin cache** | guardar exigiría acumular la respuesta entera, lo contrario de lo pedido |

Los tokens **sí** se contabilizan: el gateway manda `stream_options.include_usage` y
lee el `usage` del último chunk. Se cuenta incluso si el cliente corta a mitad — quien
abandona el turno igual consumió.

El fallback en streaming **tampoco es silencioso**: cada modelo saltado (circuito
abierto) o fallido queda en `llm_attempts` con su propio nombre y su error, no con el
del modelo que acabó respondiendo. Así se puede ver *por qué* una petición degradó.

### Function calling

Las herramientas de función viajan **verbatim**, en la forma estándar de OpenAI:

```json
{
  "messages": [{"role": "user", "content": "¿Qué tiempo hace en Lima?"}],
  "tools": [{"type": "function", "function": {
      "name": "get_weather",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"]}}}],
  "tool_choice": "auto"
}
```

La respuesta trae `tool_calls` y, sobre todo, `finish_reason: "tool_calls"` — que es
el campo por el que un agente decide si ejecutar herramientas o dar el turno por
cerrado:

```json
{"choices": [{"finish_reason": "tool_calls",
  "message": {"role": "assistant", "content": null, "tool_calls": [
    {"id": "call_1", "type": "function",
     "function": {"name": "get_weather", "arguments": "{\"city\":\"Lima\"}"}}]}}]}
```

El round-trip multi-turno funciona: se devuelve el mensaje del asistente más uno con
`role: "tool"` y su `tool_call_id`, y el modelo cierra con la respuesta final.

**Búsqueda web y function calling se distinguen por el contenido de `tools`.** Si
todas las entradas son de búsqueda, va por la superficie nativa del proveedor. Si hay
al menos una función, va por el camino de chat con todo reenviado — la superficie
nativa de búsqueda de Gemini no acepta funciones y las perdería en silencio.

### Embeddings

> **Apagado desde el 2026-11-13:** la ruta sólo tenía modelos de Ollama, que salió del
> gateway. `POST /v1/embeddings` responde error hasta que haya un modelo de embeddings
> en `routes.embeddings`. Lo de abajo describe cómo funcionaba.

```bash
curl -X POST http://192.168.1.12:8000/v1/embeddings \
  -H "Authorization: Bearer $CLAVE" -H "Content-Type: application/json" \
  -d '{"input": ["el gato duerme", "the cat sleeps"]}'
```

```json
{"object": "list", "model": "bge-m3",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.031, ...]}]}
```

`input` acepta un texto suelto o una lista. Los vectores vuelven **ordenados por
índice**, en el mismo orden que los textos: la API permite entregarlos desordenados,
y un RAG que asocie el vector equivocado al texto equivocado falla en silencio.

**Los sirve siempre un modelo local.** CLIProxyAPI no expone esta superficie
(comprobado: devuelve vacío), y es además donde más sentido tiene — un reindexado son
decenas de miles de llamadas, y localmente no cuestan cuota ni salen de la máquina.

**El modelo por defecto salió de medir, no de elegir el primero de la lista.**
Similitud coseno entre "el gato duerme en el sofá" y su traducción al inglés, contra
una frase sin relación:

| modelo | par que debe parecerse | par que no | |
|---|---|---|---|
| `bge-m3` (por defecto) | **0.849** | 0.294 | ✅ 1024 dims |
| `qwen3-embedding:0.6b` | 0.796 | 0.266 | ✅ 1024 dims |
| `nomic-embed-text` | 0.355 | **0.601** | ❌ invertido |

`nomic-embed-text` es monolingüe inglés y espera prefijos de tarea
(`search_document:`, `search_query:`). Sin ellos y con español da un resultado que
**parece** funcionar y no funciona — por eso quedó fuera de la cadena.

### Evaluación (Jev)

Un modelo de **decisión**, no de texto: le pasás un estado (texto, objeto o lista) y
preguntas tipadas, y devuelve una probabilidad por pregunta, sin generar prosa. Sirve
para clasificar, rutear, moderar o aprobar sin parsear lo que escribe un LLM.
Hoy lo sirve **Jev** de TypeSafe AI.

```bash
curl -X POST http://192.168.1.12:8000/v1/evaluate \
  -H "Authorization: Bearer $CLAVE" -H "X-Proxima-Project: soporte" \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Me cobraron dos veces la suscripción y quiero mi dinero YA.",
    "questions": {
      "refund":  {"type": "boolean", "instructions": "¿Pide un reembolso?"},
      "team":    {"type": "choice", "instructions": "¿Qué equipo lo atiende?",
                  "criteria": {"billing": "cobros y reembolsos", "technical": "errores"}},
      "urgency": {"type": "score", "instructions": "¿Qué tan urgente?",
                  "criteria": ["baja", "media", "alta"]}
    }
  }'
```

```json
{"model": "typesafe-ai/jev",
 "answers": {
   "refund":  {"type": "boolean", "probability": 0.98},
   "team":    {"type": "choice", "choice": "billing", "probabilities": {"billing": 1, "technical": 0}},
   "urgency": {"type": "score", "score": 2, "probabilities": {"0": 0, "1": 0, "2": 1}}},
 "usage": {"inputTokens": 393, "outputTokens": 62}}
```

| tipo | `criteria` | responde |
|---|---|---|
| `boolean` | opcional: `{"true": "...", "false": "..."}` | `probability` de que sea cierto |
| `choice` | obligatorio: `{opción: descripción}`, hasta 255 | `choice` + `probabilities` de cada opción |
| `score` | obligatorio: lista de 2 a 10 niveles, de menor a mayor | `score` (nivel esperado) + `probabilities` |

Todas las preguntas se responden en paralelo en un solo viaje. Una pregunta mal
formada se rechaza con **400** antes de llegar a ningún proveedor.

**Dos dialectos, un solo camino.** `POST /v1/evaluate` usa la forma nativa de Vercel
(`boolean` → `probability`). `POST /typesafe/v1/systemone` usa la de TypeSafe
(`noul` → `noul`, `usage` en snake_case, `legend` en los `score`). Un sistema que ya
usa el SDK oficial de TypeSafe sólo cambia su base URL a
`http://192.168.1.12:8000/typesafe`. Los errores de esa ruta también salen en forma
TypeSafe (`{"message", "error_type"}`).

**Clef primero y dos vías a Jev de respaldo** (`routes.evaluate` en `routing.yaml`):

```yaml
evaluate:
  - cloudflare/clef                # Cloudflare Workers AI (CLOUDFLARE_*), créditos de Startups
  - typesafe-api/jev-latest        # TypeSafe directo (TYPESAFE_API_KEY)
  - openrouter/typesafe/jev-1.13   # OpenRouter (OPENROUTER_API_KEY)
```

Si una vía falla, se queda sin saldo o no tiene key, responde la siguiente, y la
respuesta lo dice en `proxima: {"fell_back_from", "served_by"}`. Una vía sin key no
tiene backend y se saltea al instante, sin llamar a nada. Una petición inválida
**no** salta (el otro la rechazaría igual) y `X-Proxima-No-Fallback` recorta la
cadena al primero.

Para pedir una vía concreta, `"model"` acepta `typesafe-api/jev-latest`,
`typesafe/jev-1.13` (OpenRouter), `jev` o `typesafe-ai/jev` (Vercel), y `clef` o
`clef-flash`.

**Clef no es Jev.** [Clef y Clef-flash](https://developers.cloudflare.com/workers-ai/models/clef-flash/)
son modelos de decisión de Cloudflare (2026-10-01, 27B y 9B sobre Qwen) que aceptan
la misma petición que Jev, pero salen de otra calibración: un umbral afinado contra
Jev no tiene por qué valer con Clef. Va primero porque lo cubren los créditos de
Cloudflare for Startups (2026-10-19); quien dependa de umbrales de Jev puede pedir
`model: "typesafe-api/jev-latest"`. Contexto
de 64K (Jev, ~32K). Precio: $0.24 (Clef) y $0.09 (Clef-flash) por millón de tokens
de entrada, sin cobrar la salida; el plan gratis de Workers AI cubre 10.000
neuronas por día por cuenta.

**Vercel quedó fuera de la cadena.** Fue primero mientras su promoción era gratis;
desde el 2026-09-27 todas sus llamadas daban `no_credential` y cada evaluación
gastaba un intento en descubrirlo. Sigue disponible pidiéndolo por nombre con
`ENABLE_BACKEND_VERCEL=true`.

**Costo.** OpenRouter y Vercel informan lo que cobraron en cada respuesta, y eso es lo
que se registra por proyecto. TypeSafe directo y Cloudflare no lo informan: para esos
decide `pricing.yaml` (`jev-latest`, `cloudflare/clef`, `cloudflare/clef-flash`).

**Zero Data Retention** (`VERCEL_ZERO_DATA_RETENTION=true`) sólo existe en los planes
Pro/Enterprise de Vercel. Con Hobby, Vercel rechaza la petición **entera** con 403;
por eso está apagado.

**Timeouts del lado del cliente:** cada vía espera hasta 20 s. Con los picos medidos,
un cliente con timeout de 1-2 s va a cortar llamadas que habrían respondido.

### Modelos locales

> **Apagado desde el 2026-11-13** (`ENABLE_BACKEND_OLLAMA=false`): no está en ninguna
> cadena. El backend sigue en el código por si vuelve.

Prefijo `ollama/`:

```json
{"model": "ollama/qwen2.5:7b", "messages": [{"role": "user", "content": "Di PONG"}]}
```

Es un prefijo explícito y no una heurística a propósito: adivinar por el nombre —"si
dice qwen es local"— se rompe el día que un proveedor cloud sirva un Qwen. Ya pasa:
`gpt-oss-120b` lo sirve antigravity y no es de OpenAI.

Ollama no hace búsqueda web ni genera imágenes. Si un modelo local sale como candidato
para eso, el gateway lo salta y prueba el siguiente en vez de fallar.

### Errores y reintentos

Todos los errores traen `retryable`, que **lo decide el gateway**: sólo él sabe si ya
agotó la cadena de modelos o si el problema es transitorio.

```json
{"error": {"message": "...", "type": "upstream_unavailable", "retryable": true}}
```

| HTTP | `type` | Qué pasó | ¿Reintentar? |
|---|---|---|---|
| 400 | `invalid_request` | petición mal formada | no, arregla la petición |
| 401 | — | falta la API key o es inválida | no |
| 422 | `invalid_structured_output` | no cumplió el schema en 3 intentos | no, cambia prompt o schema |
| 501 | `unsupported_capability` | ningún backend puede hacer eso | no |
| 502 | `no_credential` | ninguna cuenta cubre ese modelo | no, conecta la cuenta |
| 503 | `upstream_unavailable` | cuota, 5xx, cooldown | **sí** |
| 504 | `upstream_timeout` | se agotó la espera | **sí** |

Un `no_credential` sale **502 y no 503** a propósito: esperar no lo arregla, y un
cliente que dedujera "5xx → reintento" quedaría reintentando para siempre.

---

## Plano de jobs `/api/v1/jobs`

Para lo que no cabe en una respuesta HTTP: lotes, tareas largas, salidas que son
archivos.

```bash
# 1. crear
curl -X POST http://localhost:8000/api/v1/jobs \
  -H "Authorization: Bearer $CLAVE" -H "Content-Type: application/json" \
  -d '{
    "type": "image_generation",
    "provider": "cliproxy",
    "model": "gemini-3.1-flash-image",
    "input": {"prompt": "un cubo rojo sobre fondo blanco"}
  }'
# → 202 {"id": "6b0686cd-...", "status": "queued"}

# 2. seguir el progreso en vivo (SSE)
curl -N -H "Authorization: Bearer $CLAVE" \
  http://localhost:8000/api/v1/jobs/6b0686cd-.../events

# 3. resultado y artefactos
curl -H "Authorization: Bearer $CLAVE" http://localhost:8000/api/v1/jobs/6b0686cd-...
curl -H "Authorization: Bearer $CLAVE" http://localhost:8000/api/v1/jobs/6b0686cd-.../artifacts
```

Los artefactos se sirven con URL firmada de MinIO. El job de arriba deja un
`image/jpeg` de ~440 KB.

Para **editar desde una foto** en lote, sube primero la imagen y referencia su
clave — no viaja en el payload:

```bash
# 1. subir la foto → devuelve {"storage_key": "uploads/<cliente>/<id>/producto.png", ...}
curl -X POST http://localhost:8000/api/v1/uploads \
  -H "Authorization: Bearer $CLAVE" -F "file=@producto.png"

# 2. encolar la edición con esa storage_key
curl -X POST http://localhost:8000/api/v1/jobs \
  -H "Authorization: Bearer $CLAVE" -H "Content-Type: application/json" \
  -d '{
    "type": "image_edit",
    "provider": "cliproxy",
    "model": "gpt-image-2",
    "input": {
      "prompt": "sobre una mesa de madera rústica, luz de mañana",
      "image_key": "uploads/<cliente>/<id>/producto.png"
    }
  }'
```

El `storage_key` que devuelve el upload es lo que va en `image_key` — la misma
clave que usa el provider local para img2img, a
propósito: el mismo payload sirve lo sirva quien lo sirva. Para varias
referencias en una petición, añade `image_keys: ["uploads/fondo.png", ...]`.

### Tipos de job y qué está disponible hoy

| Tipo | Provider | Estado |
|---|---|---|
| `text_generation` | `cliproxy` (cloud) · `local_llm` (Ollama) | ✅ verificado |
| `image_generation` | `cliproxy` | ✅ verificado, con artefacto en MinIO |
| `image_edit` | `cliproxy` (cloud) · `diffusers` (local) | ✅ verificado por `cliproxy`; la vía local necesita torch y VRAM |
| `text_embedding` | `local_llm` (Ollama) | disponible, sin verificar — para embeddings usa mejor `POST /v1/embeddings` |
| `video_assembly` | `video_editor` (moviepy) | disponible, sin verificar |
| `autonomous_mission` | `orchestrator` (CrewAI) | disponible, sin verificar |
| `text_to_speech` | `local_tts` | ⚠️ falta instalar `pip install -e ".[tts]"` |
| `speech_to_text` | `local_stt` | ⚠️ falta instalar `pip install -e ".[stt]"` |
| generación de imagen/video **local** | `diffusers` | ⚠️ falta `pip install -e ".[diffusers]"` (torch) |

### Video

Hay dos cosas distintas y conviene no confundirlas:

- **Montaje de video** (`video_assembly`, con moviepy): **instalado**. Une imágenes y
  audio que ya estén en MinIO, con subtítulos incrustados.
- **Generación de video** (Diffusers): **no instalado** — requiere torch y GPU.

Montaje, a partir de claves de MinIO:

```json
{
  "type": "video_assembly",
  "provider": "video_editor",
  "model": "moviepy-v1",
  "input": {
    "fps": 24,
    "scenes": [
      {"image_key": "uploads/escena1.png", "audio_key": "uploads/voz1.mp3",
       "subtitle": "Primera escena"},
      {"image_key": "uploads/escena2.png", "audio_key": "uploads/voz2.mp3"}
    ]
  }
}
```

La duración de cada escena la marca su audio. Los archivos se suben antes por
`POST /api/v1/uploads`.

### Concurrencia

Un semáforo por modalidad evita reventar la VRAM: por defecto 1 job de imagen a la
vez, 4 de texto (`QUEUE_IMAGE_CONCURRENCY`, `QUEUE_TEXT_CONCURRENCY`, …).

**Limitación conocida:** el semáforo mira el *tipo de job*, no quién lo ejecuta. Un
`image_generation` servido por `cliproxy` no toca la GPU y aun así ocupa el único
carril de imagen. Documentado en [PROXIMA_GATEWAY_PLAN.md](docs/PROXIMA_GATEWAY_PLAN.md#riesgos)
con tres salidas posibles; sin resolver porque afecta un camino compartido con los
providers locales.

---

## Configuración

### Cadenas de modelos y fallback

`config/routing.yaml`. Una cadena por capacidad: se prueba el primero, y si falla por
algo que otro modelo podría resolver, se prueba el siguiente.

```yaml
routes:
  chat:
    - gemini-3-flash
    - gpt-5.6-sol
    - claude-sonnet-5-5-high
    - anthropic/claude-sonnet-5-5  # Claude oficial por key directa (de pago)
    - groq/gpt-oss-120b      # gratis por API oficial; no depende de cuentas OAuth
  websearch:
    - gemini-3-flash         # primero por las FUENTES: devuelve grounding consistente
    - gpt-5.6-sol
  structured:
    - gemini-3-flash
    - gpt-5.6-sol
    - groq/gpt-oss-120b
    - mistral/ministral-14b  # extrae y clasifica bien; falla en aritmética
  image:
    - gemini-3.1-flash-image
    - geminiweb/nano-banana-web
    - gpt-image-2
  evaluate:                    # ver «Evaluación (Jev)»
    - cloudflare/clef
    - typesafe-api/jev-latest
    - openrouter/typesafe/jev-1.13

aliases:                       # nombre retirado → sucesor vivo
  gpt-5.4-mini: gpt-5.6-sol
  claude-sonnet-4-6: claude-sonnet-5-5-high
  # ...
```

Ollama salió de todas las cadenas el 2026-11-13 (no se usa) y con él la ruta
`embeddings`: CLIProxyAPI no expone embeddings, así que `POST /v1/embeddings` hoy
no tiene modelos.

**Un modelo retirado no tira la petición.** Cuando un upstream deja de publicar un id,
CLIProxyAPI responde `unknown provider for model X` (u OpenAI `model_not_found`). Eso
se clasifica `no_credential` —ninguna cuenta lo sirve— y no `invalid_request`, así que
la petición salta a la cadena de la ruta en vez de fallar. Para que responda el
**equivalente** y no la cabeza de la cadena, `aliases` en `routing.yaml` manda el nombre
viejo a su sucesor (`gpt-5.4-mini` → `gpt-5.6-sol`). La alarma de deriva del prober
vigila también los destinos de los alias.

#### Cuentas: orden de uso, cuota y modelos (`/admin`)

Las cuentas OAuth de CLIProxyAPI (Codex, Antigravity...) se gastan en el orden de
`config/accounts.yaml`, **estricto por cuenta**: una petición sin modelo prueba todo lo
que sirve la primera cuenta, después la segunda, y así. Cada cadena de arriba se reparte
en `cuenta/modelo` (`laida/gpt-5.6-sol`), el prefijo con el que CLIProxyAPI fija la
credencial. Un modelo pedido por nombre va primero, por las cuentas que lo tienen; un
tier conserva su orden de modelos. Necesita `CLIPROXY_MANAGEMENT_KEY` en `.env`; sin ella
todo funciona como antes, sin orden de cuentas.

Se maneja con `scripts/proxima_admin.py` (sólo biblioteca estándar: se copia a la Mac y
corre con su `python3`) o directo contra `/admin/*` con cualquier key de `API_KEYS`:

```bash
export PROXIMA_URL=http://192.168.1.12:8000 PROXIMA_KEY=<key>
python3 proxima_admin.py accounts                      # cuentas en orden de uso
python3 proxima_admin.py usage                         # cuota en vivo (% y reinicio)
python3 proxima_admin.py priority laida ag-lucho lucho # cambiar el orden
python3 proxima_admin.py disable lucho                 # / enable
python3 proxima_admin.py model-off gpt-6-luna --account lucho   # sin --account: todo el gateway
python3 proxima_admin.py tiers                         # cheap / fast / smart resueltos
python3 proxima_admin.py routes                        # cadena efectiva de cada ruta
```

Una credencial nueva en CLIProxyAPI entra sola al final de la prioridad, con un nombre
sugerido (`codex-ana`); `rename` lo cambia.

#### Proveedores gratis por API oficial (Groq, Mistral)

Cargados en CLIProxyAPI como `openai-compatibility` (en `docker/cliproxy/config.yaml`,
que no se versiona) y pedidos con prefijo, `groq/…` y `mistral/…`, para no chocar con
ids iguales de antigravity. Entran **al final** de las cadenas por sus topes:

| | Modelos | Tope del plan gratis |
|---|---|---|
| Groq | `groq/gpt-oss-120b`, `groq/gpt-oss-20b`, `groq/qwen3.8-27b` | 1.000 req/día y **8.000 tokens/min** por modelo |
| Mistral (Experiment) | `mistral/ministral-14b`, `mistral/ministral-8b`, `mistral/nemo` | 30–188 req/min; medium, small y magistral tienen tope **0** |

Con 8.000 tokens/min, un request de agente grande no entra en Groq y cae al siguiente:
sirven de desborde y para requests chicos, no para cargas tipo `proxima-qa`. El tier
`fast` los pone primero solo, porque ordena por latencia (0,4–0,6 s medidos).

Eval del 2026-10-07 (12 casos: JSON, tool calling, clasificación, cuentas): los tres de
Groq 12/12, igual que `gemini-3-flash` y `gpt-5.6-sol`; los de Mistral 10–11/12, todos
los fallos en aritmética. Precio 0 en `pricing.yaml`. **El plan gratis de Mistral puede
usar lo que se le manda para entrenar**: no mandarle datos de clientes sin revisarlo.

#### Claude oficial por key directa (`anthropic/…` y `/anthropic/v1/*`)

La API de Claude con una key propia, **sin pasar por CLIProxyAPI**. Es la vía oficial:
los Claude de antigravity entran por OAuth de consumo, cuyo ToS prohíbe el acceso por
proxy. Se enciende con tres variables (ver `.env.example`):

```bash
ENABLE_BACKEND_ANTHROPIC=true
ANTHROPIC_API_KEY=sk-ant-usr-…          # key de usuario
ANTHROPIC_WORKSPACE_ID=wrkspc_…         # consola → Settings → Workspaces → ID
```

Una key `sk-ant-usr-` no está atada a un workspace: sin `ANTHROPIC_WORKSPACE_ID` la API
responde 400 a todo. No tiene permisos de Admin API (403), así que el ID no se puede
descubrir por programa. Si algún día responde 401, la key venció.

Tiene **dos puertas**, para dos usos distintos:

| | Para qué | Formato | Fallback |
|---|---|---|---|
| `model: "anthropic/claude-sonnet-5-5"` en `/v1/chat/completions` | entrar en las cadenas como desborde, o pedir Claude con el mismo cliente OpenAI de siempre | OpenAI | sí, el de la ruta |
| `/anthropic/v1/*` | **llamar a Claude solo**, con todas sus capacidades | nativo de Anthropic | no: responde Claude o falla |

**Desborde.** Entra al final de `chat` (`anthropic/claude-sonnet-5-5`), `structured` y
`websearch` (`anthropic/claude-haiku-5-5`), detrás de lo incluido en suscripción y antes
de lo gratis-pero-chico, porque cada token se descuenta del saldo de la cuenta. Sin la
key, el candidato se saltea solo. En `structured` usa `json_schema` nativo: la salida
queda garantizada contra el schema en vez de validada con reintentos.

**Claude solo.** `/anthropic/v1/messages` (y `count_tokens`, `batches`, `models`, `files`,
`skills`) reenvía la API sin tocarla, así que el SDK oficial funciona cambiando `base_url`;
la key de Anthropic y su workspace no salen de esta máquina. Hace falta la key del gateway
y `X-Proxima-Project`, igual que en el resto:

```bash
curl http://localhost:8000/anthropic/v1/messages \
  -H "Authorization: Bearer $GATEWAY_KEY" -H "X-Proxima-Project: mi-proyecto" \
  -H "content-type: application/json" \
  -d '{"model":"claude-haiku-5-5","max_tokens":200,"messages":[{"role":"user","content":"hola"}]}'
```

```python
Anthropic(base_url="http://localhost:8000/anthropic", api_key=GATEWAY_KEY,
          default_headers={"X-Proxima-Project": "mi-proyecto"})
```

`v1/organizations/*` (Admin API) **no** se reenvía. Sólo `v1/messages` queda contabilizado
por proyecto; `batches` y `files` pasan sin contabilidad.

Qué trae, medido contra la API el 2026-10-13 (workspace Default, 1.000 req/min y 2 M
tokens de entrada/min):

| Capacidad | Por `anthropic/…` (OpenAI) | Por `/anthropic/v1/*` (nativo) |
|---|---|---|
| Chat, streaming, tools, visión, `json_schema`, PDF | sí | sí |
| Búsqueda web con fuentes | sí (se fuerza en Haiku 5.5) | sí |
| Citas sobre documentos (`char_location`, `page_location`) | no | **sí** |
| Ejecución de código (sandbox, `code_execution_20250825`) | no | **sí** |
| Prompt caching explícito (`cache_control`), batches, files, skills | no | **sí** |
| Generar o editar imágenes, embeddings | **no existe en Claude** | no existe |

Contexto de 1 M de tokens y salida de hasta 128 k en los 5.x. Precios por millón de
tokens (entrada/salida): Haiku 5.5 $0,10/$0,50 · Sonnet 5.5 $2/$10 · Opus 5.5 $4/$20 ·
Fable 5.1 $10/$50; la búsqueda web suma $10 por 1.000, y no entra en `cost_usd`. El costo
se registra como **pagado** (`cost_usd`) porque el prefijo `anthropic/` está en
`api_key_prefixes` de `pricing.yaml`.

Particularidades que el backend ya maneja, y que importan si se llama a mano:

- **Thinking.** Cada familia lo apaga distinto, y la forma equivocada es un 400: Haiku 5.5
  y los 4.x aceptan `disabled`; Sonnet 5.5 pide `between_tools`; Opus 5.5 y Fable 5.x no
  se pueden apagar (`adaptive` + `effort: low`). Haiku 5.5 piensa por defecto y se come
  `max_tokens` antes de responder si no se lo apaga. Los 5.x rechazan `thinking.type:
  enabled`.
- **Búsqueda web.** Si Claude decide no buscar, la ruta `websearch` se queda sin fuentes;
  por eso se fuerza `tool_choice`, y eso sólo es posible sin thinking: **en `websearch`
  usar Haiku 5.5**. Sonnet 5.5 puede responder de memoria.
- **El watchdog** sondea cada candidato `anthropic/…` de las cadenas (5 tokens, cada 15
  min): unos centavos al mes.

Si el cliente nombra un modelo, ese va **primero** y la cadena queda detrás como red.
El fallback **nunca es silencioso**:

```json
"proxima": {"fell_back_from": "gemini-3-flash", "served_by": "ollama/qwen2.5:7b"}
```

Qué justifica saltar al siguiente:

```yaml
fallback_on:
  - upstream_unavailable    # 429, 5xx, cooldown
  - upstream_timeout
  - no_credential           # ninguna cuenta cubre ese modelo
  - invalid_output          # el guard agotó los intentos; otro modelo puede acertar
  - unsupported_capability  # ese backend no puede hacer eso
```

**`invalid_request` no está, a propósito.** Si la petición está mal formada, el
siguiente modelo la rechaza igual: reintentar sólo gasta cuota y latencia para llegar
al mismo 400.

### Circuit breaker

Corta el tráfico hacia un modelo que viene fallando, para no pagar la latencia de
descubrirlo en cada petición.

```yaml
circuit_breaker:
  window_s: 60           # ventana en la que se cuentan los fallos
  failure_threshold: 5   # fallos en la ventana que abren el circuito
  open_for_s: 120        # cuánto se salta el modelo antes de reintentarlo
```

El estado vive en **Redis**, no en memoria: la API y los workers son procesos
distintos, y un breaker por proceso obliga a cada uno a quemarse por su cuenta.

Degrada hacia **dejar pasar**: sin Redis, nada se bloquea. Bloquear por no poder
consultar el estado sería inventarse una caída.

#### Se le cree al upstream cuando dice cuánto tarda en volver

Esos tres valores son el camino por defecto. Cuando el upstream declara una
espera, se usa **esa**: un 429 de Google trae `RetryInfo.retryDelay` y
`quotaResetDelay`, y el circuito se abre por el tiempo real en vez de por 120 s.
Topado a 24 h, para que un valor absurdo no saque un modelo de la cadena para
siempre.

Por qué hizo falta, medido: el 429 de la cuota de imagen decía *"reset after
116h29m"* y el gateway reintentaba cada dos minutos algo muerto por cuatro días.

Y hay un punto ciego que el contador de fallos no cubre solo:

> **5 fallos en 60 s está pensado para chat.** Una ruta de imagen tarda 20-90 s
> por llamada y se consume de a una, esperando cada resultado. Entre fallo y
> fallo pasa más que la ventana, el contador se resetea, y **el circuito de un
> modelo de imagen no se abre nunca por esta vía.** Verificado en producción:
> tras una tarde entera de 429, los tres modelos de imagen seguían con
> `failures: 0`.

Leer el `retry_after` es lo que cubre ese hueco: **un solo** 429 con espera
declarada abre el circuito, sin necesidad de juntar cinco.

En la práctica el salto hacia un modelo muerto es barato de todos modos —medido,
7 ms— porque CLIProxyAPI tiene su propio cooldown y rechaza al instante. El valor
real de esto no es la latencia sino **dejar de golpear** un upstream que ya dijo
que no.

#### El caso especial: credenciales que no se curan solas

`geminiweb/` se autentica con una cookie de sesión. Cuando muere, ninguna espera
la revive: hace falta que una persona abra el navegador. Peor todavía, **cada
reintento abre una sesión nueva contra Google**, y ese churn es lo que invalidó
la cuenta la primera vez (11 sesiones en hora y media).

Por eso un fallo de autenticación ahí abre el circuito **6 horas** de una vez, y
el monitor de sesión lo **cierra en cuanto detecta que volvió** — así arreglarlo
en cinco minutos no obliga a esperar las seis horas restantes.

### Watchdog

Comprueba periódicamente qué modelos responden **de verdad** y abre el circuito de los
que no.

```yaml
watchdog:
  skip_routes:
    - image        # la sonda es una llamada de chat: un modelo de sólo imagen la
                   # rechaza aunque esté vivo
```

```bash
WATCHDOG_ENABLED=true
WATCHDOG_INTERVAL_S=900
```

Existe por un hallazgo concreto: **`GET /v1/models` no es prueba de vida**. Una
instancia llegó a anunciar 62 modelos de los cuales 32 devolvían `token revoked` o
`403`. Un selector que filtre por esa lista elige con confianza un modelo muerto.

Cuesta una llamada de pocos tokens por modelo y barrido. Bastante menos que descubrir
un modelo caído en medio del tráfico real, una petición a la vez.

### Precios

`config/pricing.yaml`, en USD por millón de tokens. **Ningún upstream devuelve el
costo**, así que se calcula acá o no se calcula.

```yaml
models:
  gemini-3-flash: {input: 0.30, output: 2.50}
families:
  openai: {input: 1.25, output: 10.00}
  local: {input: 0, output: 0}      # explícito, no omitido: ver abajo
images:
  gpt-image-2: {per_image: 0.04}
billing:
  oauth: {charged: false}    # suscripción: el costo marginal es cero
  api_key: {charged: true}
```

Tres estados, no dos — y la distinción importa:

| | `priced` | `cost_usd` | `cost_equivalent_usd` |
|---|---|---|---|
| Con tarifa, pagado por API | `true` | el costo real | igual |
| Con tarifa, vía suscripción OAuth | `true` | `0.0` | precio de lista |
| **Sin tarifa en la tabla** | `false` | `null` | `null` |

El tercero incrementa `gateway_llm_unpriced_total`. **Un costo desconocido no es un
costo cero**: un panel que suma ceros por modelos sin tarifa muestra un gasto que
nadie paga y esconde la parte que sí. Por eso los modelos locales se listan con cero
explícito en vez de omitirse.

#### Cómo se sabe si una llamada se paga de verdad

**El upstream no lo dice.** CLIProxyAPI devuelve un `X-Cpa-Trace-Id` y nada sobre
qué credencial sirvió. La única señal disponible es el **id del modelo**: una
credencial de pago se declara allá con `prefix:`, así que se pide como
`paid/gemini-3.1-flash-image`.

```yaml
billing:
  api_key_prefixes:
    - "paid/"
```

Todo lo que empiece con uno de esos prefijos se contabiliza como pagado de
verdad (`cost_usd`); el resto va contra una suscripción y sólo deja
`cost_usd_equivalent`. **Si cargas una key de pago con otro prefijo, añádelo ahí
o su gasto se registrará como cero.**

Decide el modelo que **realmente respondió**, no el que se pidió: una cadena
puede empezar en una credencial de pago y terminar sirviendo por suscripción, y
cobrar por el primero inventaría un gasto que no ocurrió.

El precio se busca con el id completo y, si no está, sin su prefijo —
`paid/gpt-image-2` cuesta lo mismo que `gpt-image-2`, porque el prefijo dice por
dónde entra la llamada, no qué modelo es.

> Esto estuvo roto hasta el 2026-09-01: `auth_mode` estaba fijo en `"oauth"` y
> nadie lo cambiaba nunca, así que **`cost_usd` salía `0.00` en todas las
> llamadas**. Mientras todo va por suscripción es correcto por accidente; el día
> que se cargue una credencial de pago, el gasto real habría desaparecido del
> reporte sin que nada lo señalara.

> Los precios del repo son **estimados, sin verificar contra las tarifas oficiales**.
> Sirven para que el mecanismo funcione; revísalos antes de tomar decisiones con esas
> cifras.

### Variables de entorno

Todas en `.env` (no se versiona).

```bash
# Seguridad — sin esto el gateway queda abierto a la red
API_KEYS=pxg-...                       # varias separadas por coma

# CLIProxyAPI
CLIPROXY_BASE_URL=http://localhost:8417
CLIPROXY_API_KEY=...                   # el de docker/cliproxy/config.yaml
CLIPROXY_TIMEOUT_S=120
CLIPROXY_IMAGE_TIMEOUT_S=420           # la imagen tarda mucho más que el chat
CLIPROXY_DEFAULT_MODEL=gemini-3-flash

# Backend local
ENABLE_BACKEND_OLLAMA=true
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TIMEOUT_S=300

# Claude oficial por key directa (backend `anthropic/` y `/anthropic/v1/*`)
ENABLE_BACKEND_ANTHROPIC=true
ANTHROPIC_API_KEY=sk-ant-usr-...
ANTHROPIC_WORKSPACE_ID=wrkspc_...      # obligatorio con una key de usuario
ANTHROPIC_TIMEOUT_S=120

# Cache
LLM_CACHE_ENABLED=true
LLM_CACHE_TTL_S=3600
LLM_DEFAULT_PROJECT=default

# Observabilidad
LANGFUSE_OTLP_ENDPOINT=http://localhost:3778/api/public/otel/v1/traces
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LLM_HISTORY_ENABLED=true               # escribir el histórico en Postgres

# Routing
WATCHDOG_ENABLED=true
WATCHDOG_INTERVAL_S=900

# Evaluación (Jev) — cada vía se apaga sola si falta su key
ENABLE_BACKEND_VERCEL=false               # sin crédito desde 2026-09-27
AI_GATEWAY_API_KEY=vck_...
VERCEL_ZERO_DATA_RETENTION=false       # sólo planes Pro/Enterprise
ENABLE_BACKEND_OPENROUTER=true
OPENROUTER_API_KEY=sk-or-v1-...
ENABLE_BACKEND_TYPESAFE=true
TYPESAFE_API_KEY=...
ENABLE_BACKEND_CLOUDFLARE_AI=true
CLOUDFLARE_ACCOUNT_ID=...
CLOUDFLARE_API_TOKEN=...                # permiso Workers AI

# Puertos remapeados: los de siempre están ocupados en esta máquina
POSTGRES_PORT=5442
MINIO_ENDPOINT=http://localhost:9010
```

---

## SDK de Python

```bash
pip install "proxima-llm @ git+ssh://git@github.com/luisfarfan/aigateway-local.git#subdirectory=sdk/python"
```

Dos superficies, porque los proyectos que lo consumen usan una cada uno:

```python
from proxima_llm import Gateway, SyncGateway, ProximaError

gw = SyncGateway("http://192.168.1.12:8000", api_key="pxg-...", project="tienda")

gw.chat("¿Capital de Perú?").text
gw.search("Precio del Bitcoin hoy").sources        # [Source(uri=..., title=...)]
gw.structured("clasifica esto", schema=SCHEMA).parsed
gw.image("un cubo rojo").images[0].url             # data URI
gw.embed(["texto uno", "texto dos"]).vectors      # para RAG; acepta un str suelto
ev = gw.evaluate("Me cobraron dos veces",          # Jev: probabilidades, no texto
                 {"refund": {"type": "boolean", "instructions": "¿Pide reembolso?"}})
ev.probability("refund")                           # también .choice(k), .score(k)
gw.models()

# visión
gw.chat([{"role": "user", "content": [
    {"type": "text", "text": "¿Qué hay acá?"},
    {"type": "image_url", "image_url": {"url": data_uri}},
]}])

# forzar un modelo, o uno local
gw.chat("hola", model="ollama/qwen2.5:7b")
```

Async, la misma API con `await`:

```python
async with Gateway("http://192.168.1.12:8000", api_key="pxg-...", project="tienda") as gw:
    r = await gw.chat("hola")
```

`SyncGateway` es síncrono **de verdad** (`httpx.Client`), no un `asyncio.run`
envolviendo al async: envolver rompe dentro de un bucle ya corriendo.

Errores:

```python
try:
    r = gw.structured("...", schema=SCHEMA)
except ProximaError as e:
    e.kind        # "upstream_unavailable" | "no_credential" | "invalid_structured_output" | ...
    e.retryable   # lo dice el gateway, no se deduce del status
    e.attempts    # qué pasó en cada intento, si falló la salida estructurada
```

Lo que devuelve:

```python
r.text · r.model · r.parsed · r.sources · r.images
# embed() devuelve Embeddings: .vectors · .dimensions · .model · len(e)
r.prompt_tokens · r.completion_tokens · r.total_tokens
r.searched · r.cache · r.fell_back · r.fell_back_from
r.raw                     # la respuesta cruda, por si hace falta algo no expuesto
```

---

## Observabilidad

Tres capas, y ninguna puede tumbar una petición: si Postgres o Langfuse no están, se
registra un aviso y la respuesta sale igual.

**Dónde se mira cada cosa** (estado al 2026-10-14):

| Qué | Dónde | Interfaz |
|---|---|---|
| Uso, modelos, errores, fallbacks, costo y latencia de todo lo servido | **Grafana** `http://<servidor>:3000` → *AI Gateway — Uso, modelos y errores* | sí, es la pantalla de inicio |
| Qué se procesa, con prompt y respuesta (48 h) | Langfuse `http://localhost:3778` | sí, es la UI de trazas |
| Histórico crudo | Postgres `llm_requests` / `llm_attempts` | SQL |
| Cola de jobs (imagen, video, audio) | `/dashboard` y el dashboard *Local AI Gateway* de Grafana | sí, pero es el plano de **jobs** |
| Métricas `gateway_llm_*` | `/metrics` | las expone la API, pero Prometheus no está corriendo |

#### Dashboard de Grafana

Lee `llm_requests` y `llm_attempts` de Postgres con un usuario de **sólo lectura**
(`grafana_ro`). Filtros por proyecto y ruta, rango de tiempo libre (7 días por defecto,
refresco cada minuto). Secciones: resumen (peticiones, éxito, fallbacks, cadena agotada,
gasto, tokens, p95), uso por ruta/proyecto/modelo, errores (por tipo, por modelo, últimos),
fallbacks (pedido → respondió), costo, latencia y Claude oficial.

Alta, una sola vez (crea el usuario y guarda su clave en `.env` como `GRAFANA_PG_PASSWORD`;
vuelve a correrse sin riesgo, y con `--rotate` cambia la clave):

```bash
ops/grafana-db-setup.sh
docker compose up -d --no-deps grafana     # lee el datasource y el dashboard
```

Se provisiona desde `grafana/provisioning/datasources/postgres.yaml` y
`grafana/dashboards/llm_usage.json`. Los paneles se pueden editar en la UI, pero el JSON
es la fuente: lo editado a mano se pierde al reprovisionar si no se exporta de vuelta.
Ojo con dos cosas: el contenido de los prompts **no** está en Postgres (sólo en Langfuse,
48 h), y `llm_attempts` sólo tiene filas de las peticiones que pasaron por una cadena con
fallback, no de todas.

Las llamadas a Claude por `/anthropic/v1/messages` se ven como `route=anthropic_native`,
y las de desborde como `route=chat|structured|websearch` con `response_model` de la forma
`anthropic/<modelo>`.

### Trazas — Langfuse (`http://localhost:3778`)

Una traza por petición: proyecto, ruta, modelo pedido y modelo que respondió, tokens,
costo, caché, intentos del guard como eventos y el error si lo hubo.

**Con `TRACE_CONTENT_ENABLED=true` lleva además el prompt y la respuesta**, para armar
evals con tráfico real. Sólo en Langfuse, nunca en Postgres:

| | Qué se guarda |
|---|---|
| chat (con y sin streaming) | los `messages` (y `tools` si hay) → el mensaje de respuesta, con `tool_calls` |
| `/v1/evaluate` | `state` + `questions` → `answers` |
| embeddings | el texto de entrada (los vectores no) |
| imagen y edición | el prompt y los parámetros (la imagen no) |

Una imagen embebida en base64 se reemplaza por una marca con su tamaño, y cada campo
se recorta en `TRACE_CONTENT_MAX_CHARS` (50.000). `TRACE_CONTENT_PROJECTS` limita la
captura a una lista de proyectos; vacío, a todos.

**Se borra a las 48 h.** El timer `aigateway-langfuse-purge` corre
`ops/langfuse-purge.sh` cada hora y borra todo lo de Langfuse con más de
`LANGFUSE_RETENTION_HOURS` (48): trazas, observaciones y scores en ClickHouse, y los
eventos crudos en MinIO (`langfuse/events/`), que son otra copia del contenido. Los
**datasets no se tocan**: un caso que guardás a mano para evaluar se queda. El historial
de uso y costo tampoco se pierde: está completo en Postgres (`llm_requests`). La
retención propia de Langfuse es función de pago y en el self-hosted no está.

La UI escucha sólo en `127.0.0.1` del servidor, así que desde otra máquina se abre
con un túnel (y tiene que ser `localhost`: es la URL con la que Langfuse arma el login):

```bash
ssh -N -L 3778:127.0.0.1:3778 lucho@192.168.1.12   # luego http://localhost:3778
```

Instrumentado con **OpenTelemetry y convención GenAI**, no con el SDK de Langfuse: el
mismo span sirve para Phoenix o Tempo cambiando un endpoint. Langfuse los clasifica
como `GENERATION` con modelo y tokens sin configuración adicional.

### Métricas — Prometheus (`/metrics`)

```
gateway_llm_requests_total{project,route,model,outcome}
gateway_llm_tokens_total{project,model,direction}
gateway_llm_cost_usd_total{project,model}              # lo cobrado de verdad
gateway_llm_cost_equivalent_usd_total{project,model}   # el precio de lista
gateway_llm_unpriced_total{model}                      # huecos en pricing.yaml
gateway_llm_fallback_total{route,from_model,to_model,reason}
gateway_llm_cache_total{project,result}
gateway_llm_guard_attempts_total{model,outcome}
gateway_llm_duration_seconds{route,model}
```

### Histórico — Postgres

- `llm_requests` — una fila por petición **lógica**. Unidad de facturación.
- `llm_attempts` — una fila por llamada **física**. Unidad de diagnóstico.

Dos tablas y no una porque con una habría que elegir entre contar el costo dos veces
o perder el detalle de por qué una petición necesitó tres llamadas.

```sql
SELECT project, count(*), sum(cost_equivalent_usd) AS equivalente
FROM llm_requests WHERE created_at > now() - interval '7 days'
GROUP BY project ORDER BY equivalente DESC;
```

---

## Routing por intención (tiers)

Pide un modelo por **lo que quieres**, no por su nombre:

```json
{"model": "smart",  "messages": [...]}   // el más capaz
{"model": "cheap",  "messages": [...]}   // el más barato
{"model": "fast",   "messages": [...]}   // el de menor latencia
```

Un tier **no es una lista de nombres — es una política** sobre el
[mapa de capacidades](#mapa-de-capacidades-prober), en `config/tiers.yaml`. Por eso
aguanta el cambio de modelos: sale opus-7, entra solo en el próximo barrido del
prober; una lista fija se pudriría.

| Tier | Cómo se ordena | ¿Se auto-actualiza? |
|---|---|---|
| `cheap` | por costo medido (`pricing.yaml`) | **sí, solo** |
| `fast` | por latencia medida (prober) | **sí, solo** |
| `smart` | orden **curado** (juicio/evals) | **no** — un modelo nuevo entra como candidato, su lugar espera un eval |

**Preserva capacidad en el fallback** — que es el problema que motivó todo esto. Si
pides `smart` y el primero (opus) tiene el circuito abierto, cae al **siguiente
smart** (hoy `gpt-5.6-sol`), no a un modelo rápido y débil. Verificado (con los ids
de entonces, ya retirados):

```
model=smart, opus caído → respondió gpt-5.5, fell_back_from=claude-opus-4-6-thinking
model=smart + X-Proxima-No-Fallback → 503 (falla en vez de degradar)
```

La ruta añade su capacidad: `cheap` en búsqueda web = barato **Y** con websearch. Si el
mapa no cubre esa capacidad (no se sondeó), el tier cae a la cadena normal de la ruta en
vez de fallar — la intención se respeta hasta donde el mapa alcanza.

Por eso los tiers **no repiten** la capacidad de la ruta en su `require`. Lo hacían
(`require: [chat]`) y eso los dejaba inservibles fuera de las rutas de texto: un
modelo de imagen tiene `chat: False` y quedaba filtrado de `fast` y de `cheap`.

### Tiers en imagen: un gateway, varios flujos

Cada sistema que consume tiene un flujo distinto y ninguno es "el correcto". El
tier es cómo cada uno declara el suyo sin cablear nombres de modelo:

| Flujo del sistema | Qué manda | Qué obtiene |
|---|---|---|
| Genera de a una y **espera** el resultado | `{"model": "fast"}` | el de menor latencia medida en imagen |
| Lote o segundo plano | `{"model": "cheap"}` | el de menor precio **por imagen** |
| Sin preferencia | nada | la cadena por defecto de `routing.yaml` |
| Necesita uno concreto | `{"model": "gpt-image-2"}` | ese primero, **con la cadena detrás como red** |

Las rutas de imagen se ordenan con **sus propias cifras**: la latencia medida
generando una imagen (15-90 s) y el precio por unidad de `pricing.images`.
Mezclarlas con las de chat ordenaría por algo que no aplica — una generación
tarda dos órdenes de magnitud más que un turno de chat, y `gpt-image-2` no tiene
tarifa por token, así que heredaría la de su familia y quedaría último por una
cifra irrelevante.

Un efecto que sale solo, sin cablearlo: `cheap` ordenado por precio da
`gemini-3.1-flash-image` (0.03) → `nano-banana-web` (0.039) → `gpt-image-2`
(0.04) — que es exactamente el orden que **preserva la ventana de la Codex
Plus**, compartida con todo el texto del gateway. La política sale de los
precios, no de una lista.

`smart` no tiene orden curado para imagen todavía: la calidad no sale de una
sonda. En rutas de imagen resuelve vacío y cae a la cadena normal, que es el
comportamiento correcto mientras nadie haya hecho ese juicio.

> **Los ids del mapa llevan su prefijo de backend.** Un tier resuelve a
> `ollama/qwen2.5:7b` o `geminiweb/nano-banana-web`, no al nombre pelado: el
> prefijo es lo que decide a qué backend va el candidato, y un id sin él se
> rutea al cloud por defecto. El prober sondea con el id que el backend entiende
> y guarda la ficha con el ruteable.

Lo honesto: `cheap`/`fast` salen de medición pura y no envejecen. `smart` (y un futuro
`coder`) dependen de un juicio de **calidad** que una sonda no da — se curan a mano o con
[evals](#comparar-modelos-evals), y el prober sólo avisa cuando aparece un modelo sin
clasificar.

### Un sistema descubre esto por API, no leyendo el README

```bash
curl -H "Authorization: Bearer $CLAVE" http://192.168.1.12:8000/v1/capabilities
```

```json
{
  "routes": {
    "image":      {"requires": "image", "endpoint": "POST /v1/images/generations"},
    "image_edit": {"requires": "image", "endpoint": "POST /v1/images/edits"}
  },
  "tiers": {
    "fast":  {"image": ["gpt-image-2", ...], "image_edit": ["gpt-image-2", ...]},
    "cheap": {"image": [...], "image_edit": [...]}
  }
}
```

`routes` existe porque `image_edit` es un nombre interno del routing: lo que un
consumidor necesita es **a qué endpoint mandar la petición**. Y los tiers se
anuncian por ruta, no sólo para `chat` — estaban cableados a chat, y con eso un
sistema que preguntaba "¿qué me das para imagen?" no veía nada aunque `fast` y
`cheap` ya resolvieran cadenas de imagen.

Una ruta que devuelve `[]` en un tier también es información: significa "acá ese
tier cae a la cadena por defecto de `routing.yaml`".

## Descubrir qué ofrece el gateway (sin leer esto)

El README es para quien monta el sistema. Un **sistema que consume** no lo lee — pregunta
por HTTP. Dos endpoints para eso:

```bash
GET /v1/models        # incluye los tiers (owned_by: "proxima-tier") junto a los modelos
GET /v1/capabilities  # qué sabe hacer cada modelo + a qué resuelve cada tier ahora
```

`/v1/capabilities` devuelve el mapa vivo:

```json
{
  "models": {
    "gemini-3-flash": {"family": "google",
      "capabilities": ["chat", "tools", "vision", "websearch", "image"]}
  },
  "tiers": {
    "smart": {"chat": ["claude-opus-5-5-high", "gpt-5.6-sol", ...], "unclassified": []}
  }
}
```

Así un consumidor elige por programa —"dame uno con visión y websearch"— sin cablear
nombres ni depender de que alguien leyó el README. Y como el prober regenera el mapa,
lo que devuelve está siempre al día.

**Los modelos de decisión (Jev, Clef) van aparte**, en `evaluation`, y no en
`/v1/models`: sólo hablan `POST /v1/evaluate`, y pedirlos por chat da
`unknown provider`.

```json
"evaluation": {
  "endpoint": "POST /v1/evaluate",
  "typesafe_endpoint": "POST /typesafe/v1/systemone",
  "chain": ["cloudflare/clef", "typesafe-api/jev-latest", "openrouter/typesafe/jev-1.13"],
  "models": {"cloudflare/clef-flash": {"available": true}, ...},
  "aliases": {"jev": "vercel/typesafe-ai/jev", "clef": "cloudflare/clef", ...}
}
```

En el SDK:

```python
from proxima_llm import SyncGateway, SMART, CHEAP, FAST

gw.chat("...", model=SMART)      # constante, un typo es error de import y no un 502
caps = gw.capabilities()         # el mapa, para elegir por capacidad
gw.models()                      # incluye los tiers
```

## Mapa de capacidades (prober)

Antes de cualquier tier hay que saber qué sabe hacer cada modelo — **medido, no
supuesto**. El prober recorre los modelos vivos y prueba cada capacidad con la
llamada más barata posible:

```bash
python scripts/probe_models.py                 # chat, tools, visión, embeddings
python scripts/probe_models.py --websearch     # + búsqueda (1 llamada por modelo)
python scripts/probe_models.py --images        # + imagen (LENTO: 30-150 s c/u)
```

Sale `config/capabilities.generated.yaml` con lo que cada modelo hace, su latencia y
su costo (de `pricing.yaml`), más una **alarma de deriva**: avisa lo que está
vivo-pero-sin-mapear, para que un modelo nuevo (sonnet-6, gemini-3.9) nunca se cuele
en silencio.

**Verifica, no adivina.** Una capacidad sólo se marca `true` cuando se comprueba el
resultado: visión exige acertar el color de una imagen de prueba (un modelo que la
ignora y responde igual NO tiene visión); tools exige que emita el `tool_call`. Esto
atrapó falsos positivos reales — modelos de texto que "respondían" a una imagen.

La sonda de **imagen** es la menos fiable: la generación es lenta y se rate-limitea
(429/cooldown). Exige que vuelvan bytes de imagen —no sólo un 200— y, si no se puede
probar por cooldown, **conserva la etiqueta previa** en vez de marcar el modelo como
incapaz. Aun así, los tiers de imagen no dependen de que la sonda acierte: si ningún
modelo figura como generador, el tier cae a la cadena de imagen de `routing.yaml`
(`gemini-3.1-flash-image`), que es la fuente de verdad para esa ruta.

Lo que el prober **no** mide: la **calidad**. "El más listo" o "mejor programador" son
juicios que salen de los [evals](#comparar-modelos-evals), no de una sonda. El prober
da el roster y las capacidades; el ranking de calidad es otra capa.

### Se regenera solo (no se mantiene a mano)

Un timer de systemd corre el prober **cada 6 h** — el roster no cambia por minuto, y
4 barridos al día detectan un modelo nuevo el mismo día sin gastar cuota de gusto.

```bash
cp ops/aigateway-prober.service ops/aigateway-prober.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now aigateway-prober.timer
systemctl --user list-timers aigateway-prober.timer    # ver el próximo barrido
```

El barrido programado usa `--websearch` pero **no** `--images` (imagen tarda 30-150 s
por modelo). Para no perder la capacidad de imagen que fijó un barrido completo, el
prober **fusiona**: lo que un barrido no sondea, lo hereda del mapa anterior; lo que sí
sondea, manda. Así un barrido barato nunca degrada lo que otro midió.

**El gateway recoge el mapa nuevo sin reiniciar.** El resolvedor de tiers relee el
archivo cuando cambia su `mtime`, así que un re-barrido surte efecto en la siguiente
petición. Corre `--images` a mano cada tanto (o cuando aparezca un modelo de imagen
nuevo) para refrescar esa capacidad:

```bash
python scripts/probe_models.py --websearch --images   # barrido completo, manual
# Sólo los modelos nuevos: el resto conserva su etiqueta de imagen y no gasta cuota.
python scripts/probe_models.py --websearch --images --image-models gpt-image-2.5,gpt-image-2.5-flare
```

`tools` y `vision` se sondean con 256 tokens de salida: con menos, un modelo con
razonamiento (gpt-oss, qwen3) los gasta pensando y sale como que no sabe hacerlo.

## Comparar modelos (evals)

Convierte "¿este modelo sirve?" en un número que puedes mirar **antes** de cambiar
`routing.yaml`, y volver a correr después para ver si algo empeoró.

```bash
python evals/run.py --models gemini-3-flash gpt-5.4-mini ollama/qwen2.5:7b
```

```
modelo                         acierto  reparac.   mediana    tokens
gemini-3-flash               4/4  100%        0      1.4s      1116
gpt-5.4-mini                 4/4  100%        0      2.5s      1468
ollama/qwen2.5:7b            4/4  100%        0      3.2s      1191
```

Los casos de `evals/datasets/structured.yaml` no son ejemplos bonitos: cada uno
reproduce un modo de fallo observado. Añadir uno es editar ese YAML.

Ya sirvieron: en su primera corrida encontraron un HTTP 400 de OpenAI que ningún test
unitario veía, porque el schema estricto no llevaba `type` en los nodos `const`.

---

## Clientes agénticos

Un agente con bucle de herramientas (tipo Strix) pide cosas que un chat simple no.
Lo que conviene saber antes de apuntarlo aquí:

**1. Nombra el modelo y usa `X-Proxima-No-Fallback`.** La cadena de `chat` está
ordenada rápido/barato primero (`gemini-3-flash`), así que **el fallback no preserva
capacidad**: si pides `claude-sonnet-5-5-high` —el modelo más potente de la cadena— y no
está disponible, caes a `gemini-3-flash`, que es el #1 genérico. No hay un modelo más
potente al que caer: claude ya es el techo. Para un agente eso es peor que fallar —
recibe respuestas de un modelo más débil que no sostiene el bucle.

```
X-Proxima-No-Fallback: 1
```

Con esa cabecera la cadena se recorta a un solo candidato: si el modelo pedido falla
**o tiene el circuito abierto**, la petición devuelve 503 en vez de degradar. El agente
reintenta, que es lo correcto.

Ojo con el circuit breaker: 5 fallos en 60 s abren el circuito de un modelo 120 s
(`config/routing.yaml`). Un scan agéntico largo que satura a claude lo abre en bucle, y
sin la cabecera cada request de esa ventana salta a gemini-flash. Con la cabecera,
falla claro. Si el breaker te resulta agresivo para tu carga, sube `failure_threshold`.

**2. Comprueba quién respondió.** En JSON está en `model`, y si hubo salto,
`proxima.fell_back_from`. En streaming, la cabecera `X-Proxima-Served-By`.

**3. Desde un contenedor, `localhost` no es esta máquina.** Si el agente corre en su
propio Docker, apunta a la IP de la LAN (`http://192.168.1.12:8000`), no a
`localhost` ni a `127.0.0.1`.

**4. Streaming y salida estructurada son excluyentes.** Ver [Streaming](#streaming).

---

## Servicio nativo (que funcione siempre)

Los contenedores llevan `restart: unless-stopped`, así que vuelven solos al reiniciar
la máquina. El gateway y el worker no, porque no están containerizados: si los lanzas
a mano en un terminal, mueren al cerrarlo. Resultado: reinicias y todo vuelve **menos
la puerta de entrada**.

Se arregla con servicios de usuario de systemd — con tu cuenta, tu venv y tu `.env`,
sin root. Son cuatro: la API, el worker de jobs, el timer del prober, y —si usás el
backend `geminiweb/`— el que renueva su cookie:

```bash
mkdir -p ~/.config/systemd/user
cp ops/aigateway.service ops/aigateway-worker.service \
   ops/aigateway-prober.service ops/aigateway-prober.timer \
   ops/aigateway-prober-images.service ops/aigateway-prober-images.timer \
   ops/gemini-web-refresh.service ops/gemini-web-refresh.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now aigateway aigateway-worker aigateway-prober.timer \
  aigateway-prober-images.timer

# Sólo si usás el backend geminiweb/ (ver "La app web de Gemini").
systemctl --user enable --now gemini-web-refresh.timer

# Sin esto systemd los mata al cerrar sesión, y no arrancan hasta que entres.
sudo loginctl enable-linger $USER
```

| Unidad | Qué hace |
|---|---|
| `aigateway` | la API en `0.0.0.0:8000` |
| `aigateway-worker` | ejecuta la cola de jobs (`/api/v1/jobs`) |
| `aigateway-prober.timer` | regenera el [mapa de capacidades](#mapa-de-capacidades-prober) cada 6 h |
| `gemini-web-refresh.timer` | renueva a diario la cookie de [la app web de Gemini](#la-app-web-de-gemini) desde el navegador |
| `aigateway-prober-images.timer` | sondea la capacidad de IMAGEN, semanal tras el reset de cuota UTC |

Comprobar y operar:

```bash
systemctl --user status aigateway
journalctl --user -u aigateway -f          # logs en vivo
systemctl --user restart aigateway         # tras tocar .env o config/*.yaml
systemctl --user disable --now aigateway aigateway-worker
```

`Restart=always` los levanta si se caen. Verificado con un `kill -9`: vuelve solo en
~10 s. `StartLimitIntervalSec=0` evita que systemd se rinda si Postgres tarda en
arrancar tras un reinicio.

**El worker es opcional pero conviene:** sin él, los jobs de `/api/v1/jobs` se encolan
y nadie los ejecuta — se quedan en `queued` para siempre. El plano `/v1/*` funciona
sin worker.

### Dos trampas del `.env` que sólo aparecen bajo systemd

**1. systemd no quita los comentarios de la misma línea.** Bash sí. Con un `.env`
que trae:

```bash
LOG_JSON=false                   # true in production
```

`EnvironmentFile=` le pasaría a la app el string `false                   # true in
production` y pydantic falla al arrancar. Por eso los units **no** usan
`EnvironmentFile`: hacen que bash lea el archivo.

```ini
ExecStart=/bin/bash -c 'set -a; . ./.env; set +a; exec .venv/bin/uvicorn ...'
```

**2. Todo lo que el servicio necesita tiene que estar EN el `.env`.** Lanzándolo a
mano es fácil escribir `POSTGRES_PORT=5442 make serve` y no notar que la variable
falta del archivo. El servicio no tiene esa línea de comandos.

Pasó tres veces al instalarlo, y cada una se veía distinta:

| Falta | Síntoma |
|---|---|
| `POSTGRES_PORT` apuntaba a 5432 | `password authentication failed for user "gateway"` — se conectaba al PostgreSQL del sistema, no al nuestro |
| `MINIO_ENDPOINT` apuntaba a otro MinIO | arranca, pero los artefactos irían al servidor equivocado |
| `CLIPROXY_API_KEY` no estaba | `Illegal header value b'Bearer '` |

Ninguna se veía en las pruebas manuales, porque en todas yo pasaba el valor correcto
por línea de comandos. Si cambias algo del entorno, **pruébalo reiniciando el
servicio**, no lanzándolo a mano.

---

## Extender

### Añadir un modelo a una cadena

Editar `config/routing.yaml` y reiniciar. Nada más: no hay lista de modelos en el
código, a propósito — fijarla obligaría a un despliegue cada vez que un proveedor
renombra algo.

```yaml
routes:
  chat:
    - gemini-3-flash
    - mi-modelo-nuevo      # cloud, servido por CLIProxyAPI
    - ollama/mistral       # local, servido por Ollama
```

Antes de ponerlo primero, **mídelo**:

```bash
python evals/run.py --models gemini-3-flash mi-modelo-nuevo
```

### Añadir un backend nuevo

Un backend es cualquier cosa que sirva modelos: otro proxy, un proveedor con API
propia, un servidor de inferencia. Implementar el protocolo de
`src/modules/backends/base.py` — `chat`, `search`, `image`, `embed`, `family_of`,
`name` — y registrarlo en `BackendRegistry`.

Lo que no pueda hacer se declara con `BackendCapabilityError`, no con una excepción
genérica: así el routing lo trata como candidato inservible y prueba el siguiente, en
vez de dar por muerta la petición.

Hay un test que comprueba las implementaciones **reales** contra el protocolo. No es
decorativo: `CliproxyClient` llegó a producción sin el atributo `name`, y como los
dobles de test sí lo tenían, nadie lo vio hasta probarlo contra la red.

### Añadir un caso a los evals

Editar `evals/datasets/structured.yaml`. Cada caso lleva `prompt`, `schema`, y
`expect` con afirmaciones sobre el contenido — no sólo sobre si valida. Un JSON que
cumple el schema puede traer el dato equivocado, y eso es justo lo que interesa medir.

---

## Resolución de problemas

Fallos reales que salieron construyendo esto, con su síntoma exacto.

### `503 no_candidates: todos los modelos tienen el circuito abierto`

El breaker cerró el paso a toda la cadena. Ver el estado y limpiarlo:

```bash
docker exec agl_redis redis-cli --scan --pattern 'breaker:*'
docker exec agl_redis redis-cli --scan --pattern 'breaker:*' | xargs -r docker exec -i agl_redis redis-cli DEL
```

Causa habitual: **el watchdog sondeando un modelo que no hace chat**. La sonda es una
llamada de chat, y un modelo de sólo imagen o de embeddings la rechaza aunque esté
perfectamente vivo. Si añades una ruta con modelos así, exclúyela:

```yaml
watchdog:
  skip_routes: [image, embeddings]
```

Pasó dos veces: con `gpt-image-2` y con los modelos de embeddings. Los circuitos
abiertos **sobreviven al arreglo** — hay que limpiarlos a mano.

### `504 upstream_timeout` en imagen

La generación de imagen tarda mucho más que el chat: medido, entre 30 s y 148 s para
la misma petición según la carga de arriba. Tiene su propio timeout:

```bash
CLIPROXY_IMAGE_TIMEOUT_S=420
```

Si aun así se corta, súbelo. Cancelar a mitad gasta la cuota sin traer nada.

### `502 no_credential: auth_not_found`

Ninguna cuenta conectada cubre ese modelo. **No se arregla esperando ni reintentando**
— hay que conectar la cuenta ([CLIPROXY-AUTH.md](docs/CLIPROXY-AUTH.md)) o quitar el
modelo de la cadena.

Ojo: `GET /v1/models` lo lista igual. Listar no es prueba de vida.

### Las trazas no llegan a Langfuse

Si el log dice `tracing.exporter_ready` pero Langfuse está vacío, casi seguro otra
librería instaló su propio `TracerProvider` primero — CrewAI lo hace al importarse.
OpenTelemetry **no permite reemplazarlo** y lo rechaza con un warning que nadie mira;
los spans se crean contra un proveedor sin salida y todo parece funcionar.

`configure_tracing` va lo primero en el lifespan y, si ya hay uno instalado, le
**añade** el exportador en vez de intentar reemplazarlo. Si tocas ese orden, esto
vuelve.

### Puertos ocupados al levantar el compose

Tres puertos habituales estaban tomados por otros servicios de la máquina, y se
remapearon. Dentro de la red de compose nada cambia:

| | estándar | acá |
|---|---|---|
| Postgres | 5432 | `127.0.0.1:5442` |
| MinIO API | 9000 | `127.0.0.1:9010` |
| MinIO consola | 9001 | `127.0.0.1:9011` |
| Langfuse | 3000/3777 | `127.0.0.1:3778` |

Procesos que corras en el host necesitan `POSTGRES_PORT=5442` y
`MINIO_ENDPOINT=http://localhost:9010`.

### Un job se queda en `running` para siempre

Mira el semáforo de modalidad: puede estar esperando un carril que nadie libera.

```bash
docker exec agl_redis redis-cli --scan --pattern 'sema:*'
docker exec agl_redis redis-cli DEL sema:modality:image
```

### `401` desde otro dispositivo

Falta la cabecera `Authorization: Bearer <clave de API_KEYS>`. Si `API_KEYS` está
vacío el gateway queda **abierto**, que es peor.

---

## Desarrollo

```bash
pytest tests/ -q                    # 150 tests, sin red, ~9s
ruff check src/ tests/ sdk/ evals/
ruff format src/ tests/ sdk/ evals/

CLIPROXY_API_KEY=... pytest tests/e2e -v      # e2e real; se salta sin la clave
```

Los tests no tocan la red: releen `tests/fixtures/cliproxy/*.json`, grabados contra
una instancia real. Para re-grabarlos tras un cambio de comportamiento de arriba:

```bash
CLIPROXY_BASE_URL=http://127.0.0.1:8417 CLIPROXY_API_KEY=... python scripts/record_fixtures.py
```

El grabador compara lo observado con lo esperado y avisa si un caso cambió de
resultado: un fixture que pasa de `ok` a `error` es una señal, no un re-grabado
silencioso.

---

## Qué está verificado y qué no

Probado end-to-end contra el gateway expuesto en la red, con modelos reales:

| | |
|---|---|
| chat, búsqueda con fuentes, visión, salida estructurada | ✅ |
| streaming SSE, con tokens contabilizados | ✅ |
| function calling multi-turno (`tool_calls` → `role: tool` → respuesta) | ✅ |
| imagen por `/v1/*` y por jobs (con artefacto en MinIO) | ✅ |
| embeddings (`bge-m3`, 1024 dims) | ✅ |
| routing por intención (`smart`/`cheap`/`fast`), con fallback que preserva capacidad | ✅ |
| prober de capacidades (36 modelos mapeados) + timer cada 6 h + recarga en caliente | ✅ |
| modelos locales de Ollama, y fallback cloud → local | ✅ |
| autenticación (401 sin clave, 200 con clave, desde la LAN) | ✅ |
| cache, fallback declarado en la respuesta, watchdog | ✅ |
| histórico en Postgres, métricas, trazas en Langfuse | ✅ |
| SDK sync y async | ✅ |
| procedencia de imagen (`generated` vs `web`), con la URL de origen real | ✅ |
| un modelo de imagen pedido por `/v1/chat/completions` se enruta a la cadena de imagen | ✅ |
| cuota diaria de la app web de Gemini: detectada y circuito abierto hasta medianoche UTC | ✅ |
| evaluación con Jev por Vercel y por OpenRouter, en los dos dialectos (nativo y TypeSafe) | ✅ |
| fallback Vercel → OpenRouter (forzado con una key de Vercel inválida) y costo informado por proyecto | ✅ |

Sin verificar por mí: `video_assembly`, `autonomous_mission` y `text_embedding` —
están instalados y registrados, pero no los he ejercitado.

**Sin verificar, y conviene saberlo:** si la búsqueda de imágenes web de
`geminiweb/` está disponible *siempre* o sólo cuando la cuota de generación se
agotó. Todas las capturas se hicieron con la cuota ya agotada. La librería no
expone ninguna perilla para elegir —`generate_content()` no tiene un
`search_images=`— así que lo decide Gemini leyendo el prompt; lo que no se midió
es si la decisión cambia con cuota disponible.

No instalados: `diffusers`/torch (imagen y video locales), `TTS`, `faster-whisper`.

Sin cuenta conectada: `gpt-image-2` (la cuenta Codex es de plan gratuito). Anthropic
nativo sí, desde el 2026-10-13: ver «Claude oficial por key directa».

### Documentación

| | |
|---|---|
| [PROXIMA_GATEWAY_PLAN.md](docs/PROXIMA_GATEWAY_PLAN.md) | el plan y su estado |
| [RED-LOCAL.md](docs/RED-LOCAL.md) | usarlo desde cualquier dispositivo del WiFi |
| [CLIPROXY-AUTH.md](docs/CLIPROXY-AUTH.md) | conectar cuentas cloud |
| [F0-AUDIT-ADAPTERS.md](docs/F0-AUDIT-ADAPTERS.md) | auditoría que sirvió de especificación |
| [F0-VANILLA-CAPABILITIES.md](docs/F0-VANILLA-CAPABILITIES.md) | qué hace CLIProxyAPI vanilla, medido |
| [F2-GUARD-EVIDENCE.md](docs/F2-GUARD-EVIDENCE.md) | por qué hace falta el guard |
| [F3-OBSERVABILITY.md](docs/F3-OBSERVABILITY.md) | costo, métricas, trazas |
| [F4-ROUTING.md](docs/F4-ROUTING.md) | fallback, breaker, watchdog |
| [F5-LOCAL-FALLBACK.md](docs/F5-LOCAL-FALLBACK.md) | cloud → local |
| [F6-SDK-Y-EVALS.md](docs/F6-SDK-Y-EVALS.md) | el cliente y cómo comparar modelos |
