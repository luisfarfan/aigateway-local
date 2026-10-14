#!/usr/bin/env bash
# Crea (o rota) el usuario de SOLO LECTURA con el que Grafana lee el histórico de
# llamadas (`llm_requests`, `llm_attempts`) para el dashboard "AI Gateway — Uso LLM".
#
# Por qué un usuario aparte y no el del gateway: Grafana queda expuesto en la red
# (:3000) y el usuario `gateway` es superusuario. Con éste, lo peor que puede pasar
# es que alguien lea el histórico — y ni siquiera el contenido de los prompts, que
# nunca se guarda en Postgres. Además fuerza sólo lectura y corta consultas largas
# para que un panel mal escrito no se coma la base.
#
# Idempotente: se puede correr de nuevo para rotar la contraseña. Guarda la clave en
# `.env` como GRAFANA_PG_PASSWORD (docker-compose se la pasa al contenedor y la
# provisión del datasource la lee de ahí; no queda en ningún archivo versionado).
#
# Uso:  ops/grafana-db-setup.sh [--rotate]
set -euo pipefail
cd "$(dirname "$0")/.."

ROLE=grafana_ro
DB="${POSTGRES_DB:-local_ai_gateway}"
ADMIN="${POSTGRES_USER:-gateway}"

actual=$(grep -E '^GRAFANA_PG_PASSWORD=' .env 2>/dev/null | cut -d= -f2- || true)
if [[ -z "$actual" || "${1:-}" == "--rotate" ]]; then
  # Alfanumérica: va dentro de un SQL y de una URL de conexión sin escapar nada.
  pass=$(python3 -c "import secrets,string;print(''.join(secrets.choice(string.ascii_letters+string.digits) for _ in range(32)))")
  sed -i '/^GRAFANA_PG_PASSWORD=/d' .env
  printf 'GRAFANA_PG_PASSWORD=%s\n' "$pass" >> .env
  chmod 600 .env
else
  pass="$actual"
fi

docker compose exec -T postgres psql -U "$ADMIN" -d "$DB" -v ON_ERROR_STOP=1 <<SQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '$ROLE') THEN
    CREATE ROLE $ROLE LOGIN;
  END IF;
END
\$\$;
ALTER ROLE $ROLE WITH LOGIN PASSWORD '$pass' NOSUPERUSER NOCREATEDB NOCREATEROLE;
ALTER ROLE $ROLE SET default_transaction_read_only = on;
ALTER ROLE $ROLE SET statement_timeout = '20s';
GRANT CONNECT ON DATABASE $DB TO $ROLE;
GRANT USAGE ON SCHEMA public TO $ROLE;
GRANT SELECT ON llm_requests, llm_attempts TO $ROLE;
SQL
echo "✓ $ROLE listo (sólo lectura sobre llm_requests y llm_attempts)"
