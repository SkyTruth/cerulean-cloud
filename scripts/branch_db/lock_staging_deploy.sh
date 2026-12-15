#!/usr/bin/env bash
# Keep a connection to postgres (never the live DB being swapped) until the
# deploy's final step closes it. Runner cleanup also closes it on cancellation.
set -euo pipefail
lock_dir="$(mktemp -d "$RUNNER_TEMP/staging-deploy.XXXXXX")"
psql -X -w -v ON_ERROR_STOP=1 -h 127.0.0.1 -p "${PGPORT:?}" -U "${PGUSER:?}" -d postgres \
    -v ready="$lock_dir/ready" > /dev/null 2>"$lock_dir/log" <<'SQL' &
SET lock_timeout = '350min';
SELECT pg_advisory_lock(hashtext('staging-deploy')) \g :ready
SELECT 1;
\watch 5
SQL
pid=$!
until [[ -s "$lock_dir/ready" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
        cat "$lock_dir/log" >&2
        exit 1
    fi
    sleep 1
done
kill -0 "$pid"
echo "STAGING_LOCK_PID=$pid" >> "$GITHUB_ENV"
