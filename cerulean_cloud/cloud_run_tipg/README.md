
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

Set `tipg-staff:enabled` to `"true"` in the stack's configuration. The test stack already enables it. Push the change and run **Test and Deploy** on the feature branch to deploy to test.

The workflow prepares the infrastructure, runs database migrations, provisions the read-only `cerulean_tipg_staff` login, then deploys the staff endpoint. It checks that anonymous access receives `401` and the staff key returns exactly the approved collections. During a repeat deploy the previous revision keeps serving while the database is prepared.

Pulumi initializes two Google Secret Manager credentials per stack. The staff key is `cerulean-cloud-<stack>-tipg-staff-key`. The database login uses `cerulean-cloud-<stack>-tipg-staff-db-password`. Each empty secret receives an independent random value. Pulumi records only version references, and subsequent deploys reuse them. If a secret already has a version, initial setup uses the newest version and requires it to be enabled. The GitHub deployment identity needs permission to create secrets and versions, inspect version metadata, and manage their access policies. Pulumi grants the deployment and runtime identities read access on these two secrets.

### Query, rotate and disable

Distribute the bearer key through SkyTruth's staff secret-sharing process. With the key in `TIPG_STAFF_KEY`, a staff user can fetch a detection sample with:

```sh
TIPG_STAFF_URL="$(pulumi stack output cloud_run_tipg_staff_url --stack test)"
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${TIPG_STAFF_KEY}" \
  "${TIPG_STAFF_URL}/collections/public.slick/items?limit=1"
```

To rotate a credential, add a new version in Secret Manager and select its numeric version using `tipg-staff:key-version` or `tipg-staff:password-version`. Run the workflow once. For a database password rotation, an older revision can fail to open new connections between the reader update and the new revision becoming ready. Distribute the new bearer key when its revision is ready.

To withdraw endpoint access, set `tipg-staff:enabled` to `"false"` and deploy. Secret Manager retains the versions for a later re-enable. For permanent decommissioning, remove any version settings, disable the database login, revoke its grants, and retire the secrets.

The [TiPG integration tests](../../test/test_cerulean_cloud/test_cloud_run_tipg.py) exercise the bearer gate and read-only grants against PostgreSQL with PostGIS. The [Pulumi tests](../../test/test_stack/test_cloud_run_tipg.py) cover public and staff revision configuration.
