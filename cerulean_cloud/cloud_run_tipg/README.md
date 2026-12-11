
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

The opt-in staff service uses the public TiPG service account, image and Postgres login. Any SkyTruth Google account can read the base tables directly, including inactive and not-oil detections in `public.slick`. Cloud Run checks the caller's Google identity token before a request reaches TiPG.

| Purpose | Staff collections in the `public` schema |
| --- | --- |
| Detections, reviews and associations | `slick`, `hitl_slick`, `slick_to_source`, `slick_to_aoi` |
| Candidate sources | `source`, `source_vessel`, `source_infra`, `source_dark`, `source_natural` |
| Processing history | `orchestrator_run`, `historical_run`, `trigger` |

The staff [collection allowlist](../../stack/tipg_staff_access.py) controls what TiPG publishes. The shared database login has broader privileges and also runs migrations. The API excludes user and activity tables including `users`, `accounts`, `sessions`, `verifications`, `subscription`, `filter`, `aoi_user` and `hitl_request`. Each approved table includes all its columns, including future additions. Staff can read reviewer IDs, notes, vessel tracks, processing logs, historical-run commands and any slick associations with user-defined AOIs. Use the public URL for the original public catalog.

### Enable a stack

Set `tipg-staff:enabled` to `"true"` and list the allowed callers in `tipg-staff:readers` as IAM members. The test, staging and `prod20240903` stacks enable it with `domain:skytruth.org`, which admits every account in SkyTruth's Google Workspace. Add `user:` or `group:` entries for people outside the domain. Push the change and run **Test and Deploy** on the feature branch to deploy to test.

Pulumi grants `roles/run.invoker` on the staff service to the readers and the GitHub deployment account. That policy replaces other grants on the service; project-level roles that include `run.routes.invoke` still apply. Pulumi refuses `allUsers` and `allAuthenticatedUsers` as readers. The workflow deploys the staff service with the rest of the stack and runs database migrations. The smoke check verifies that a request without a token is rejected, then uses an identity token for the deployment account to call `/register` and check that the catalog lists exactly the approved collections.

### Query and revoke

Sign in with `gcloud auth login` using a SkyTruth account, then fetch a detection sample:

```sh
TIPG_STAFF_URL=https://cerulean-cloud-test-cr-tipg-staff-734798842681.europe-west1.run.app
curl --fail --silent --show-error \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  "${TIPG_STAFF_URL}/collections/public.slick/items?limit=1"
```

Identity tokens expire after an hour. Browsers do not attach them, so use `curl`, Python or the [staff notebook](../../notebooks/Staff%20TiPG%20Query.ipynb), which gets a token from `gcloud`.

`public.slick_to_aoi` has no single-column key, so its feature IDs repeat. Query its `/items` endpoint with `?slick=<id>` or `?aoi=<id>` to filter the associations.

Access follows the Google account. Suspending or deleting a SkyTruth account ends its access when its current token expires, within an hour. To withdraw access for everyone, set `tipg-staff:enabled` to `"false"` and deploy.

The [TiPG integration tests](../../test/test_cerulean_cloud/test_cloud_run_tipg.py) exercise the collection allowlist and private caching using a Postgres login that can read the excluded tables. The [Pulumi tests](../../test/test_stack/test_cloud_run_tipg.py) cover public and staff revision configuration and the staff invoker policy.
