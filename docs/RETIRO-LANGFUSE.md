# Retiro del Langfuse propio (trazas de IA a PostHog)

> Estado: **runbook, nada ejecutado**. Lo corre el dueño en el servidor (la Lenovo);
> ningún agente lo hace. Cada bloque de comandos es independiente y se pega a mano.

## Por qué

El gateway ya emite spans OpenTelemetry (convención GenAI). Hasta ahora iban sólo al
Langfuse de este compose. La plataforma pasa la observabilidad de IA a PostHog Cloud
(LLM analytics) y ese Langfuse sobra. Medido el 2026-12-07 en la Lenovo (informe
`00-baseline-live.md` de la misión `observability-cloud`): `agl_clickhouse`,
`agl_langfuse_web`, `agl_langfuse_worker` (más Grafana y MinIO, que **se quedan**)
suman ≈ 2 GiB de RAM y ≈ 28 GB de disco por 64 trazas de 8 días. Esas cifras son de esa
fecha, no se volvieron a medir aquí.

## Qué se exporta a PostHog (y qué no)

- Destino por entorno: `AI_TRACES_DESTINATION` = `langfuse` (hoy, defecto) | `posthog` |
  `both` (doble envío). Con el defecto el comportamiento es el de siempre.
- Token: `POSTHOG_PROJECT_TOKEN` (el `phc_…` del proyecto). Sin token el destino se omite.
  Otros: `POSTHOG_AI_OTLP_ENDPOINT` (defecto `https://us.i.posthog.com/i/v0/ai/otel`),
  `TRACE_EXPORT_PROJECTS` (servicios que salen con su nombre, separados por coma; el resto
  sale como `other`, y vacío = todos como `other`). Los eventos son anónimos: no se fija
  ningún `posthog.distinct_id`, que sería una sola persona para todo el gateway.
- Todo destino que no sea el Langfuse local pasa por una **lista de atributos permitidos**
  (`src/modules/observability/export_filter.py`): modelo, proveedor, tokens, costo,
  intentos, caché, ruta y servicio llamador (`proxima.project`, sólo si está en
  `TRACE_EXPORT_PROJECTS`). Los modelos salen sólo si están en `pricing.yaml`; si no,
  `other`. Los textos deben ser tokens ASCII cortos, sin 7 o más dígitos seguidos ni
  prefijos de clave (`sk-`, `phc_`, `phx_`, `Bearer`). Fuera quedan prompts,
  respuestas, argumentos de herramientas, textos de error, eventos `exception` y la
  descripción del estado. `TRACE_EXPORT_STRIP_CONTENT=true` es el defecto; apagarlo es
  decisión del dueño y aun así se quitan credenciales y cabeceras.
- Ojo: `proxima.project` es la cabecera `X-Proxima-Project` (el servicio, no el comercio).
  El gateway no recibe el id de negocio, así que PostHog no podrá agrupar por comercio.

- Detección de «local»: `_is_local_endpoint` sólo trata como local `localhost`, loopback,
  rangos privados y nombres sin punto (servicios del compose). Un host con punto o una
  dirección Tailscale 100.64/10 cuentan como remotos: un Langfuse alcanzado así también
  recibe la forma sin contenido (dirección segura, pero sorprende).

## Dependencias de esa pila (qué NO se puede parar)

| Pieza | Quién más la usa | Decisión |
|---|---|---|
| `agl_postgres`, `agl_redis`, `agl_minio` | el gateway (jobs, histórico `llm_requests`, artefactos) | **no se tocan** |
| Base `langfuse` dentro de `agl_postgres` | sólo Langfuse (la crea `postgres_init`) | se borra al final, aparte |
| Bucket `langfuse` en MinIO (lo crea `minio_init`) | sólo Langfuse | se borra al final, aparte |
| `agl_clickhouse` | sólo Langfuse (comentario del compose: «sólo lo usa Langfuse») | se puede parar |
| `agl_langfuse_web`, `agl_langfuse_worker` | sólo la exportación de trazas | se pueden parar |
| `agl_grafana`, `agl_prometheus` | tableros de uso/costo; leen Postgres y `/metrics`, **no** Langfuse | se quedan |
| Enlace «Langfuse (trazas con prompt, 48 h)» en `grafana/dashboards/llm_usage.json` | sólo un link a `localhost:3778` | quedará roto; se quita en el cambio de limpieza |
| `aigateway-langfuse-purge.timer` | ejecuta `docker compose exec clickhouse/minio`: **falla si se paran** | se desactiva **antes** |
| `docker-compose.yml` | exige `LANGFUSE_SALT`, `LANGFUSE_ENCRYPTION_KEY`, `LANGFUSE_NEXTAUTH_SECRET`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_INIT_USER_PASSWORD` (`:?`) al interpolar | **no borrar esas variables del `.env`** hasta quitar los servicios del compose, o cualquier `docker compose …` falla |

Lo que el gateway hace con Langfuse caído: el exportador de trazas es por lotes y en
segundo plano; un destino inalcanzable registra un aviso y la petición sale igual. Ningún
`depends_on` del gateway ni de Grafana apunta a Langfuse. Esto se leyó en el código y el
compose; **no se probó parando los contenedores**.

El histórico de uso y costo **no** vive en Langfuse: está completo en Postgres
(`llm_requests`, `llm_attempts`). Parar Langfuse no lo toca.

## Qué se pierde

Las trazas del Langfuse (con prompt y respuesta si `TRACE_CONTENT_ENABLED` estuvo
encendido) y sus datasets/evals guardados a mano. La purga horaria ya borra todo lo de
más de 48 h, salvo los datasets. Si no quieres perder nada, exporta antes (paso 0).

## Orden

### Paso 0 — antes de nada (lectura y verificación)

1. Pon `AI_TRACES_DESTINATION=both` y `POSTHOG_PROJECT_TOKEN` en el `.env` del gateway y
   reinicia: `systemctl --user restart aigateway`. Revisa el log: debe aparecer
   `tracing.exporter_ready destination=posthog`.
2. Haz algunas llamadas reales. En PostHog (LLM analytics) comprueba: llegan
   `$ai_generation` con modelo, tokens y `proxima.project`; **no** hay `$ai_input` ni
   `$ai_output_choices`. Cuadra el conteo contra Postgres:
   `docker compose exec -T postgres psql -U gateway -d local_ai_gateway -c "select count(*) from llm_requests where created_at > now() - interval '1 day'"`
   (`created_at` existe en el modelo `LLMRequest`; la consulta no se ejecutó).
3. Espera los días que quieras de doble envío. Mientras, Langfuse sigue funcionando.
4. (Opcional) Exportar el histórico de Langfuse. Guárdalo en un directorio privado
   (puede contener prompts de clientes):
   ```bash
   umask 077; mkdir -p ~/Backups/langfuse-export && cd ~/projects/aigateway-local
   docker compose exec -T clickhouse clickhouse-client --query "SELECT * FROM traces FORMAT JSONEachRow" > ~/Backups/langfuse-export/traces.jsonl
   docker compose exec -T clickhouse clickhouse-client --query "SELECT * FROM observations FORMAT JSONEachRow" > ~/Backups/langfuse-export/observations.jsonl
   ```
   Datasets y scores: `scores` igual que arriba; los datasets viven en la base Postgres
   `langfuse` (`pg_dump -U gateway langfuse > …/langfuse.sql` dentro de `agl_postgres`).

### Paso 1 — cortar el destino local y parar (reversible)

```bash
cd ~/projects/aigateway-local
# 1a. El gateway deja de enviar a Langfuse: AI_TRACES_DESTINATION=posthog en .env
systemctl --user restart aigateway
# 1b. Desactivar la purga ANTES de parar contenedores (si no, falla cada hora)
systemctl --user disable --now aigateway-langfuse-purge.timer
# 1c. Parar, sin borrar nada
docker compose stop langfuse-web langfuse-worker
docker compose stop clickhouse
```

`stop` no borra volúmenes ni contenedores. Verifica: `docker compose ps` (el gateway,
Postgres, Redis, MinIO y Grafana siguen `healthy`), una llamada real al gateway y que
Grafana siga mostrando datos. Deja pasar unos días parado.

### Paso 2 — rollback (mientras no se borre nada)

```bash
cd ~/projects/aigateway-local
docker compose up -d clickhouse langfuse-worker langfuse-web
systemctl --user enable --now aigateway-langfuse-purge.timer
# .env: AI_TRACES_DESTINATION=langfuse   (o both)
systemctl --user restart aigateway
```

### Paso 3 — borrar (SEPARADO, sólo con tu confirmación explícita)

Irreversible. No lo combines con el paso 1. **Nunca `docker compose down -v`**: borraría
también `postgres_data` (histórico y jobs), `redis_data` y `minio_data`.

```bash
cd ~/projects/aigateway-local
docker compose rm -f langfuse-web langfuse-worker clickhouse
docker volume ls | grep -E 'clickhouse'     # confirma los nombres exactos
docker volume rm <proyecto>_clickhouse_data <proyecto>_clickhouse_logs
```

Y, también por separado y tras confirmar:

```bash
docker compose exec -T postgres psql -U gateway -d local_ai_gateway -c 'DROP DATABASE langfuse'
docker compose exec -T minio sh -c 'mc alias set x http://localhost:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null && mc rm --recursive --force x/langfuse'
```

Los volúmenes `langfuse_*` huérfanos (≈ 10,4 GB en el baseline) son de otro PoC, no de este
compose: no se tocan aquí.

### Paso 4 — limpieza del repo (cambio aparte, después del paso 3)

Quitar del compose `langfuse-web`, `langfuse-worker`, `clickhouse`, `postgres_init`, el
bucket `langfuse` de `minio_init` y sus volúmenes; borrar `ops/aigateway-langfuse-purge.*`
y `ops/langfuse-purge.sh`; quitar el enlace del dashboard y las variables `LANGFUSE_*`
(y `TRACE_CONTENT_*`). Hasta entonces, el compose necesita esas variables.
