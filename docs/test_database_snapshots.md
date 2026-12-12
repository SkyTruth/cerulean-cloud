# Sanitized TEST and STAGING databases

TEST uses a small archive for migration branches. STAGING keeps one long-lived,
full-history database and upgrades it on pushes to main. The separate
[STAGING refresh](#refresh-staging) streams sanitized rows directly to a replacement
on the same instance. Neither path downgrades a database or creates another stack.

**Existing raw STAGING copies remain sensitive.** Before the first refresh, restrict
access to the instance, services, exports and backups to approved operators. Check
effective IAM, database grants, logs, external clients and notification settings.
Review potential exposure of live sessions, tokens and credentials and revoke any
affected credentials. Deploying this code alone leaves that data untouched.

## Deploy a branch

Use **Test and Deploy → Run workflow** on a branch containing this workflow. Sync it
with current `main` first. A new revision or any difference under `alembic/` or in
`alembic.ini` automatically selects isolation. Edits or deletions of existing main
revisions stop the deployment. Use a new Alembic revision for changes to deployed
objects. Check **isolated_database** to rehearse any other branch against sampled data.

Each isolated attempt creates `ceru_test_<run ID>_<attempt>` on the existing TEST
instance. The deployment restores a fresh sample, validates the data and recorded
revision, runs `alembic upgrade head`, checks the new head, core tables and API views,
and only then switches the TEST services. The starting point is the exported PROD
revision. Pending main migrations run too. There is no downgrade or stamp.

TEST still has one set of services, queues and endpoints. Coordinate with other
testers. Daily and backlog ASA jobs and alert jobs are paused during isolation.
Scene relevancy, ASA and alerts use dry-run settings. This does not drain old
Cloud Tasks, isolate other cloud resources or stop manually submitted jobs.
Check queues before switching if work is in flight. The existing public TiPG
allowlist still applies. Treat anything returned there as public, including test
results. Staff TiPG still requires authentication.

To return to normal, dispatch `main` with the checkbox off. This restores the shared
connection and applies ordinary main migrations. Dispatching main does not deploy
STAGING. Pushes to main deploy STAGING and tag pushes deploy PROD as before.
A branch predating this workflow must pick up the change before use. Direct
`pulumi up` bypasses the workflow.

## One-time setup

Use a trusted administrator for setup. The jobs do not create grants on PROD.
No credentials or dump files belong in this repository.

1. Create a dedicated private Cloud Storage bucket with uniform bucket-level access,
   enforced public access prevention and no object versioning. Check soft-delete,
   retention and backup policies when budgeting space. Use a region appropriate
   for the data. Set **repository variable**
   `TEST_SNAPSHOT_BUCKET` to its name without `gs://`. Archives have unique names.
   Restrict writes to the snapshot publisher. Grant the existing TEST deployer
   object read access only. Check inherited project access too. A separate project
   is appropriate if the deployer already has broad storage permissions.
2. Create a **production-snapshot** GitHub environment restricted to the protected
   `main` branch. Configure a dedicated Workload Identity Federation binding to the
   snapshot service account, limited to this repo, that branch, the environment and
   `.github/workflows/generate_test_snapshot.yml`. It needs Cloud SQL Client for
   the approved source and bucket metadata read plus object get, list, create
   and delete on the dedicated snapshot bucket. Do not give this identity to
   branch deploy jobs.
   Set environment variables `SNAPSHOT_WIF_PROVIDER`, `SNAPSHOT_SERVICE_ACCOUNT`
   and `SNAPSHOT_SOURCE_INSTANCE` (the PROD stack's `database_instance_name`).
   The source must be reachable from a hosted runner via the Cloud SQL Auth Proxy.
3. On the PROD database `cerulean-cloud-prod20240903-database`, create a dedicated
   SQL login using psql and apply [the reviewed reader grants](../scripts/branch_db/reader.sql)
   from the repository root. Store its password in the **production-snapshot**
   environment secret `SNAPSHOT_READER_PASSWORD`. Use a unique random password.

   ```sql
   CREATE ROLE cerulean_snapshot_reader LOGIN NOINHERIT NOCREATEDB NOCREATEROLE;
   \password cerulean_snapshot_reader
   \i scripts/branch_db/reader.sql
   ```

   The reader must be trusted. Even schema-only pg_dump needs table-level access
   for locks, so it can read sensitive tables. Only reviewed main code should use
   it. It has no write grants. Check privileges inherited from PUBLIC and grants on
   new public tables before enabling a refresh. No row data from authentication
   tables is exported.
4. On the TEST instance, create the following role **with SQL**. Use 32 to 128
   URL-safe characters (letters, digits, underscore or hyphen, e.g. 32 random
   bytes encoded as hex). Store that password in the **test** environment secret
   `TEST_BRANCH_PASSWORD`.

   ```sql
   CREATE ROLE cerulean_test_branch LOGIN NOINHERIT NOCREATEDB NOCREATEROLE;
   \password cerulean_test_branch
   ```

   Give this login no role memberships or shared database grants. The existing TEST
   Pulumi database owner needs access to the maintenance database `postgres`,
   CREATEDB and permission to install PostGIS on databases it creates. Only that
   owner creates and expires databases. The restricted login restores the application
   schema, runs branch migrations and serves branch traffic. It is shared across
   disposable databases. Limit TEST deployment permission to trusted code. This
   feature does not sandbox arbitrary code running with the existing deploy credentials.
5. Review the PROD public schema for embedded secrets, sensitive functions, defaults,
   foreign data access and unexpected objects. Review the selected fields and data
   distribution rights, including geographic and source data. Approve the schema
   by setting `APPROVED_SCHEMA_SHA256` on **production-snapshot**. The first manual
   **Generate TEST Database Snapshot** run without this variable reports the hash
   and stops before copying rows. To reproduce it, use PostgreSQL 18 clients from
   a trusted environment connected through the proxy with the reader's libpq
   settings. Review the SQL locally, never upload it or paste it into CI logs.

   ```bash
   umask 077
   work="$(mktemp -d)"
   pg_dump -Fc -n public --schema-only --no-comments --no-acl --no-security-labels \
     --no-publications --no-subscriptions -f "$work/production.schema"
   pg_restore --schema=public --no-owner --no-acl --no-tablespaces --schema-only \
     --file="$work/review.sql" "$work/production.schema"
   python -c 'from scripts.branch_db.snapshot import ddl_digest; import sys; print(ddl_digest(sys.argv[1]))' "$work/production.schema"
   ```

   Dispose of the temporary review files securely. After review, run the generator
   on main again. Confirm the revision and counts, then try manual isolation on main.
   Verify `pulumi stack output active_database --stack test` and a known data query.
   Return to shared TEST and check the same output says `shared`.

## TEST size and refresh

Run **Generate TEST Database Snapshot** on main to initialize or refresh the
archive. It also runs after successful release-tag deployments. The job runs
independently of branch deployments. No weekly copy is made. If the latest
archive is over 14 days old, rerun the generator before deploying an isolated
branch. Ordinary TEST deploys skip snapshot preparation and restoration.

The [sampler](../scripts/branch_db/sample.py) picks up to **1,000 distinct
orchestrator runs**. It prioritizes historic and recent cases, reviews, source
matches, inactive and multipart slicks, then fills the remaining slots with
recent runs. Smaller histories use all available runs. It includes the related
slicks, scenes, sources, reviews and linked public areas, with their chunks and
translations. Zero AOIs is valid. A single run may have many slicks.

The generator builds a PostgreSQL 18/PostGIS database on a temporary runner.
The initial safety limits are **4 GiB of database storage** and **1 GiB compressed**.
Oversized builds fail before publication. Check the counts and geometry sizes
before changing the budgets in [snapshot.py](../scripts/branch_db/snapshot.py).
After successful publication, the publisher keeps the latest and previous
successful dumps under `cerulean/v1/`. It removes older recognized dumps and
abandoned uploads using generation checks. A failed build or upload leaves
the old pointer intact. If pruning fails, the new pointer may already be live.
The next successful publication retries cleanup. Storage-level retention policies
can retain deleted bytes separately.

For the first cloud rehearsal, compare shared and isolated dispatches on the
same main commit. Record archive bytes, restored database bytes, run, slick
and chunk counts, download plus restore time and total preparation time from
the job log. Compare elapsed workflow times as well, including client setup.
Under one minute of additional time is a target to measure on the real instance.
Migration costs are workload dependent.

## Data selection and privacy

Both loaders use a read-only repeatable-read snapshot for schema and rows.
The approved public schema is restored in two parts. Explicit column projections
stream through a bounded pipe, followed by sequence repair, indexes, foreign keys
and triggers. This avoids running insert triggers on historical associations.
Only TEST produces a dump containing rows. The TEST manifest includes the original
Alembic revision, counts, creation time and checksum. Review the DDL, grants and
projection whenever the approved schema changes.

- Keep real scene and slick geometries, timestamps and selected classification
  and association fields. Include published translations and public tags.
- Use synthetic reviewer email addresses and IDs. Create one disabled subscription
  using a synthetic filter and an example.invalid address. No input from user
  profiles, saved filters, subscriptions, sessions, accounts or verification records.
- Omit private tags, user AOIs, historical commands, reviewer notes and source
  tracks. Replace logs and scene URLs. Preserve association links with replacement
  source IDs. TEST uses a related slick centroid for source positions. STAGING
  uses synthetic subtype coordinates and the linked slick centroid for matches.
- Unlisted tables and columns receive no production values. Check approved
  defaults and functions separately. Grants, other schemas, database settings
  and owners are outside the snapshot.

Treat the result as controlled data. The projections retain real observation
locations and times. Confirm access and redistribution rights for each included
field and review the public and staff TiPG collections. The synthetic fields
and reduced row widths affect performance and spatial fidelity. Add migration-
specific checks for both changed and unchanged rows. Neither rehearsal simulates
concurrent production traffic or guarantees lock duration.

## TEST failure and cleanup

Missing setup, corrupt data, unapproved DDL, unknown revisions and failed migrations
stop the workflow. There is no fallback to shared TEST after an isolation failure.
Failures during restore or migration trigger cleanup of the new candidate.

Before Pulumi may route services to a candidate, it is marked protected.
Only a successful rollout with the expected stack output retires previous
protected databases. Idle retired databases are removed immediately. Connected
databases are left alone. The next successful rollout or daily **Expire inactive
TEST databases** job retries removal and collects interrupted preparations after
six hours. A partial rollout protects both databases until the next successful
deploy. Redeploy a known-good branch or main to recover. Inspect any unmarked
database left by an interrupted create manually. Closing a PR does not change
routing. Monitor disk use, especially after interrupted deployments.

## Refresh STAGING

### One-time preparation

1. Complete the source reader and DDL review above. Use a protected GitHub
   environment named **staging-refresh**, restricted to main with required
   maintainers as reviewers. Bind a dedicated Google identity to this repo,
   environment, protected main ref and `.github/workflows/refresh_staging_database.yml`.
   It needs Cloud SQL Client access to the approved source and STAGING. It
   needs no snapshot bucket permissions. Keep all PROD credentials out of
   TEST and ordinary STAGING deployments.
2. Set environment variables `SNAPSHOT_WIF_PROVIDER`, `SNAPSHOT_SERVICE_ACCOUNT`,
   `SNAPSHOT_SOURCE_INSTANCE`, `APPROVED_SCHEMA_SHA256` and
   `STAGING_REFRESH_INSTANCE` (the STAGING stack's `database_instance_name`).
   Set secrets `SNAPSHOT_READER_PASSWORD` and `STAGING_REFRESH_PASSWORD`.
   The latter is the password of the existing STAGING login
   `cerulean-cloud-staging-database`. Only the prepare step receives the reader
   password. The proxies bind to loopback on ports 5433 and 5434 respectively.
3. Check the STAGING login can connect to `postgres`, create databases, install
   PostGIS and rename the live database as its owner. Check collation, extensions,
   database settings and grants. The replacement starts from `template0`,
   revokes public database privileges and uses the existing STAGING login for
   application objects. Explicitly review any other required clients and grants
   before switching. A replacement changes the database OID.
4. Budget space for the current database and one replacement, indexes, WAL,
   temporary files and backups. Use an approved read replica when available.
   A full refresh can hold a long read snapshot, delay cleanup and compete with
   live queries. Use an off-peak window, monitor load and avoid overlapping
   production migrations. The hosted workflow has a 350-minute timeout. Test
   throughput and capacity before enabling a schedule.

### Maintenance procedure

Run **Refresh sanitized STAGING** on main. Each operation is a separate dispatch
and only one refresh operation can run at a time. Only promotion shares the
STAGING deployment concurrency group. A long copy can run alongside a normal
main deployment.

1. Choose **prepare**. This loads all runs, scenes, slicks, sources, associations,
   reviews and public geography under the same sanitization policy into
   `ceru_staging_candidate`. No full data archive is written. Inspect the
   revision, counts, size and candidate access. To request monthly preparation,
   set the repository variable `ENABLE_MONTHLY_STAGING_PREPARE=true`. Scheduled
   runs can only prepare. They never switch or delete a served database.
2. After a successful main deployment, put STAGING into maintenance, pause
   ingestion and background work, and drain clients including connection pools.
   Confirm that STAGING-only changes can be discarded. Choose **promote**.
   The workflow checks the live revision against main, revalidates the candidate,
   upgrades it to main and checks data and views. Both database renames occur
   in one transaction. The Pulumi-managed name and service URLs stay the same.
   The previous database becomes `ceru_staging_retired` with connections disabled.
3. Reconnect and check application health, TiPG queries, grants, expected counts
   and migration-specific updates before resuming traffic. Verify alert delivery
   is disabled. Keep any raw predecessor offline. After sign-off, choose
   **remove-retired** to permanently remove only the marked, offline predecessor.
   Review backups and exports separately under your retention policy. A new
   refresh refuses to create a third copy.

### Failure and recovery

- An unsuccessful preparation leaves live STAGING alone. The job attempts to
  remove its own new candidate. If interrupted, inspect any leftover candidate
  before manually disposing of it. A second prepare never overwrites one.
- A failed migration or validation stops before switching. Investigate unexpected
  changes or prepare a fresh candidate. If promotion only failed due to active
  connections, drain them and retry **promote** without another full transfer.
- If post-switch checks fail, keep traffic paused. Verify the database names,
  enabled state and revision from `postgres`. Prefer a fix on the sanitized copy.
  For a previously sanitized predecessor, an authorized database owner can
  reverse the renames transactionally after draining both databases and reviewing
  writes since the switch. Never bring an unsanitized copy back online for
  general testing.
