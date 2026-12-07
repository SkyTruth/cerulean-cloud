
# M1 MacBooks
set `DOCKER_DEFAULT_PLATFORM=linux/amd64` in M1 macbooks

# Build image

```shell
docker build -f Dockerfiles/Dockerfile.cloud_run_tipg -t gcr.io/cerulean-338116/cr-tipg .
```

# Debug image

```shell
PORT=8080 && docker run --rm -p 8080:${PORT} -e UVICORN_PORT=${PORT} -e DATABASE_URL=${DB_URL} --name cloud_run_tipg gcr.io/cerulean-338116/cr-tipg
```

# Extract the SBOM

Start the container as described in [Debug image](#debug-image) and in another shell execute

```shell
docker cp cloud_run_tipg:/app/sbom.xml .
```

# Public collections

Only tables, views, and functions listed in `TIPG_DB_TABLES` and
`TIPG_DB_FUNCTIONS` (deployed values in `stack/cloud_run_tipg.py`) are served.
An unset or empty allowlist serves nothing, so set both for local development:

```shell
export TIPG_DB_TABLES='["public.slick_plus", "public.source_plus", "public.sentinel1_grd"]'
export TIPG_DB_FUNCTIONS='[]'
```

## Staff API

The opt-in staff service uses the same image and Cloud SQL database as the public service. Send a bearer key to the staff URL to read the base tables directly, including inactive and not-oil detections in `public.slick`.

| Purpose | Staff collections in the `public` schema |
| --- | --- |
| Detections, reviews and associations | `slick`, `hitl_slick`, `slick_to_source`, `slick_to_aoi` |
| Candidate sources | `source`, `source_vessel`, `source_infra`, `source_dark`, `source_natural` |
| Processing history | `orchestrator_run`, `historical_run`, `trigger` |

One [allowlist](../../stack/tipg_staff_access.py) controls discovery and the reader's table grants. Excluded user and activity tables are `users`, `accounts`, `sessions`, `verifications`, `subscription`, `filter`, `aoi_user` and `hitl_request`. Each approved table includes all its columns, including future additions. Staff can read reviewer IDs, notes, vessel tracks, processing logs, historical-run commands and any slick associations with user-defined AOIs. Use the public URL for the original public catalog.

### Enable a stack

1. In the stack's Google Cloud project, create two Secret Manager secrets named `cerulean-cloud-<stack>-tipg-staff-db-password` and `cerulean-cloud-<stack>-tipg-staff-key`. Generate independent random values per stack. Store a printable ASCII bearer token and a database password without trailing newlines. Give the deployment identity access to both secret versions. Pulumi grants the staff service account access to these two secrets.
2. Set `tipg-staff:password-version` to the numeric database secret version. Run the normal deployment with the service disabled (the default). After Alembic, the deploy action provisions the `cerulean_tipg_staff` login and reconciles its table grants. This first pass also works on a new database.
3. Set `tipg-staff:key-version` to the numeric bearer secret version and `tipg-staff:enabled` to `true`. Run the deployment again. The staff Cloud Run service starts with the reader credential. The deploy action checks that anonymous requests receive `401` and that the staff key returns exactly the approved collections. Start with the manual test-stack workflow, then use the usual staging and production releases.

For example, to configure the first pass on the test stack, run `pulumi config set tipg-staff:password-version 1 --stack test`. For the second pass, set `tipg-staff:key-version` and `tipg-staff:enabled` the same way. Substitute the actual secret versions. Only version numbers belong in stack configuration.

### Query, rotate and disable

Distribute the bearer key through SkyTruth's staff secret-sharing process. With the key in `TIPG_STAFF_KEY`, a staff user can fetch a detection sample with:

```sh
TIPG_STAFF_URL="$(pulumi stack output cloud_run_tipg_staff_url --stack test)"
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${TIPG_STAFF_KEY}" \
  "${TIPG_STAFF_URL}/collections/public.slick/items?limit=1"
```

To rotate the bearer key, create a new key version, update `tipg-staff:key-version` and deploy. Distribute the new value for the new revision. For a database password change, disable the staff service and deploy with the new password version, then re-enable it after the reader is provisioned.

To withdraw access, set `tipg-staff:enabled` to `false` and deploy. For decommissioning, also remove `tipg-staff:password-version` so future deployments stop provisioning the reader. Disable the database login and revoke its table grants as a database administrator.

The [TiPG integration tests](../../test/test_cerulean_cloud/test_cloud_run_tipg.py) exercise the bearer gate and read-only grants against PostgreSQL with PostGIS. The [Pulumi tests](../../test/test_stack/test_cloud_run_tipg.py) cover public and staff revision configuration.
