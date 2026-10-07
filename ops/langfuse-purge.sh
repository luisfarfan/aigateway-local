#!/usr/bin/env bash
# Borra de Langfuse todo lo que tenga más de LANGFUSE_RETENTION_HOURS (48 h).
#
# Por qué existe: las trazas llevan prompt y respuesta (`TRACE_CONTENT_ENABLED`)
# para armar evals con tráfico real. Es contenido de clientes y pesa; se guarda
# lo justo para evaluar y se tira. El historial de uso y costo NO se pierde: vive
# completo en Postgres (`llm_requests`), que esto no toca.
#
# Langfuse trae su propia retención, pero es función de pago (`data-retention`,
# sólo planes cloud pro/team/enterprise): en el self-hosted no está.
#
# Qué borra:
#   - ClickHouse: traces, observations, scores, blob_storage_file_log, event_log.
#   - MinIO: los eventos crudos que Langfuse sube a `langfuse/events/`, que son
#     una copia completa de cada traza (también con el contenido).
# Qué NO borra: datasets ni sus corridas. Un caso que se guarda a mano en un
# dataset es justamente el que se quiere conservar para evaluar.
set -euo pipefail
cd "$(dirname "$0")/.."

HOURS="${LANGFUSE_RETENTION_HOURS:-48}"

ch() { docker compose exec -T clickhouse clickhouse-client --query "$1"; }

# DELETE liviano: marca las filas y las saca de las consultas al instante; el
# espacio se recupera en el siguiente merge. Sirve en ReplacingMergeTree.
for spec in "traces timestamp" "observations start_time" "scores timestamp" \
            "blob_storage_file_log created_at" "event_log created_at"; do
  set -- $spec
  antes=$(ch "SELECT count() FROM $1 WHERE $2 < now() - INTERVAL $HOURS HOUR")
  if [ "$antes" -gt 0 ]; then
    ch "DELETE FROM $1 WHERE $2 < now() - INTERVAL $HOURS HOUR"
  fi
  echo "clickhouse $1: $antes filas borradas (> ${HOURS} h)"
done

# Eventos crudos en MinIO. `mc` viene en la imagen; el alias se arma en cada
# corrida para no dejar credenciales configuradas dentro del contenedor.
docker compose exec -T minio sh -c "
  mc alias set purge http://localhost:9000 \"\$MINIO_ROOT_USER\" \"\$MINIO_ROOT_PASSWORD\" >/dev/null &&
  n=\$(mc find purge/langfuse/events --older-than ${HOURS}h 2>/dev/null | wc -l) &&
  if [ \"\$n\" -gt 0 ]; then mc rm --recursive --force --older-than ${HOURS}h purge/langfuse/events >/dev/null; fi &&
  echo \"minio langfuse/events: \$n objetos borrados (> ${HOURS} h)\" &&
  mc alias remove purge >/dev/null
"
