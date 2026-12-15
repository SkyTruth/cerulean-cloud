# Cerulean API Documentation
## Introduction
For most users, we recommend using the [Cerulean web application](https://cerulean.skytruth.org/), which provides a visual interface for exploring the complete set of Cerulean data layers.

For users who want to directly access and download potential oil slick detection data, we provide programmatic free access to an [OGC compliant API](https://api.cerulean.skytruth.org/).

Start with the [API guide](https://api.cerulean.skytruth.org/guide) for queries, data definitions and interpretation, or [run the example notebook in Colab](https://colab.research.google.com/github/SkyTruth/cerulean-cloud/blob/main/notebooks/Cerulean%20API%20Guide.ipynb). Automated clients can also use the [Cerulean investigation skill](https://api.cerulean.skytruth.org/skills/cerulean-investigation/SKILL.md). All are maintained in this repository alongside the API.


# cerulean-cloud
Pulumi repository with infrastructure for Cerulean, including all cloud services and database structure.

## Architecture

The cerulean-cloud architecture diagram can be found [here](https://lucid.app/lucidchart/26eb638d-3ba3-4461-aa1d-04ae4ec55d52/edit?viewport_loc=-2228%2C-1113%2C2759%2C3315%2CHowzCfBBZfS3&invitationId=inv_65f7accd-dc09-4ef1-9c28-81a34ce0976e#).

![Cerulean Cloud Architecture](architecture.png)

## Deployment

Deployment is fully managed by GitHub actions and Pulumi and the entire workflow defined in [this](.github/workflows/test_and_deploy.yml) YAML file.

We have defined three development stages / stacks:
- __TEST__: this is the Work in Progress (WIP) deployment stage. Will often be broken. Deployment can be triggered to TEST using the [workflow_dispatch](https://github.blog/changelog/2020-07-06-github-actions-manual-triggers-with-workflow_dispatch/) from any branch.
- __STAGING__: this is the stable development deployment. Should be used to perform more complex integration tests, with close to real data. Deployment to STAGING is triggered with any merge commit to `main`.
- __PRODUCTION__: this is the production / publicly available deployment. Any deployment into PRODUCTION should pass rigorous integration tests in STAGING. Deployment can be triggered into PRODUCTION by adding a tag to a commit (`git tag v0.0.1 && git push --tags`).

__Pulumi deployments__

In order to make development easier we have defined two pulumi deployments that are intended to work in tandem:
- [cerulean-cloud-images](images/Pulumi.yaml): deploys all necessary docker images into Google Cloud Registry (GCR), in preparation for deploying the Cloud Run functions that require those images.
- [cerulean-cloud](Pulumi.yaml): deploys all cerulean-cloud infrastructure (except docker images).

For each of these deployments there exists a configuration directory that includes a YAML configuration file per stage / stack (named with the stage name itself i.e. `Pulumi.test.yaml`, `Pulumi.staging.yaml`, `Pulumi.production.yaml`). These files include configuration that is stage / stack specific, such as deployment regions, usernames and passwords for external services, etc. They should be managed using the Pulumi CLI (`pulumi config set someparam`) but can also be edited directly.

__Initial deployment__

If you are deploying a completely new stack, make sure to create matching configuration files in `cerulean-cloud-images` and `cerulean-cloud`, with matching stack names. In addition, specifically for the tipg deployment, since the database is empty when a stack is deployed for the first time (alembic migrations occur after the initial migration), if you want to access `tipg` after this initial deployment make sure to poll the `/register` endpoint of the resulting URL in order to correctly load the tables (i.e. `curl https://some-tipg-url.app/register`). For any deployments after the first one, this is not required.

__Decreasing cold starts for Cloud Run__

In order to decrease response time for Cloud Run (especially in the production services, since for test and staging this will increase costs) you can set the minimal instances to 1 to run at any given moment in time (see [documentation](https://cloud.google.com/run/docs/tips/general#:~:text=Using%20minimum%20instances%20to%20reduce%20cold%20starts,-You%20can%20configure&text=You%20should%20set%20a%20number,for%20longer%20than%2010%20seconds.)). Due to a `pulumi` limitation, when the service is first created this property cannot be set so we advise to set this value manually once the deployment has been completed.

<!--- __Metrics__

Google Cloud provides nice dashboards for tracking the stability, response time and resource consumption of the cloud resources. The links below point to the PRODUCTION deployment, but for every stack's components you'll find similar dashboards:
- [Cloud Run orchestrator metrics](https://console.cloud.google.com/run/detail/europe-west1/cerulean-cloud-production-cr-orchestrator/metrics?project=cerulean-338116)
- [Cloud Run offset tile metrics](https://console.cloud.google.com/run/detail/europe-west1/cerulean-cloud-production-cr-infer/metrics?project=cerulean-338116)
- [Cloud Tasks queue metrics](https://console.cloud.google.com/cloudtasks/queue/europe-west1/cerulean-cloud-production-queue-cr-orchestrator-d8ed51e/metrics?project=cerulean-338116)
- [Cloud Run tipg metrics](https://console.cloud.google.com/run/detail/europe-west1/cerulean-cloud-production-cr-tipg/metrics?project=cerulean-338116)
- [Cloud Function scene relevancy metrics](https://console.cloud.google.com/functions/details/europe-west1/cerulean-cloud-production-cf-scene-relevancy?env=gen1&project=cerulean-338116)
- [Cloud Function historical run metrics](https://console.cloud.google.com/functions/details/europe-west1/cerulean-cloud-production-cf-historical-run?env=gen1&project=cerulean-338116)
--->
## Development

In order to develop in cerulean-cloud repository we recommend the following system wide requirements (for MacOS), in addition to the python specific requirements listed below:
- [Docker](https://www.docker.com/products/docker-desktop/)
- [brew](https://brew.sh/)
- [Python 3.8](https://www.python.org/downloads/release/python-380/)
- [virtualenvwrapper](https://virtualenvwrapper.readthedocs.io/en/latest/install.html#)
- [Google Cloud Platform (GCP) CLI](https://cloud.google.com/sdk/docs/install)
- [Amazon Web Services (AWS) CLI](https://aws.amazon.com/cli/)
- [Pulumi](https://www.pulumi.com/docs/get-started/install/) - can be installed with `brew install pulumi`
- [pgAdmin](https://www.pgadmin.org/) - Recommend tool for database interactions

### Setup cloud authentication
#### GCP authentication
```sh
gcloud config set account rodrigo@developmentseed.org
gcloud config configurations create cerulean --project cerulean-338116 --account rodrigo@developmentseed.org
gcloud config configurations activate cerulean
```

Also, make sure to authenticate into docker with GCP to allow interaction with GCR:
```sh
gcloud auth configure-docker
```
#### AWS authentication
```sh
aws configure --profile cerulean
export AWS_PROFILE=cerulean
```

### Setup your python virtualenv

__WARNING__: Setting up your local virtualenv can vary slightly depending on your Operating System (OS) and python installation (native or `conda`). Procede with caution!

Make sure that you have setup your shell script as defined in the `mkvirtualenv` documentation. This will vary slightly with your python installation but you will need to change you bash profile file, by adding the following variables:
```sh
export VIRTUALENVWRAPPER_PYTHON="$(command -v python3)" # the Python installation where you installed mkvirtualenv
export WORKON_HOME="${WORKON_HOME:-$HOME/.virtualenvs}"
export PROJECT_HOME="${PROJECT_HOME:-$HOME/src}"
source /path/to/virtualenvwrapper.sh # this path can vary depending on your installation
```

Then you'll be able to run:
```sh
mkvirtualenv cerulean-cloud --python=$(which python3.8)
pip install -r requirements.txt
pip install -r requirements-test.txt
# Additional requirements files
pip install -r cerulean_cloud/cloud_run_infer/requirements.txt
pip install -r cerulean_cloud/cloud_run_orchestrator/requirements.txt
pip install -r cerulean_cloud/cloud_run_tipg/requirements.txt
pip install -r cerulean_cloud/titiler_sentinel/requirements.txt
# Setup pre-commit
pre-commit install
```

To activate your virtual environment:
```sh
workon cerulean-cloud
```
#### For notebook development
```sh
pip install ipykernel
python -m ipykernel install --user --name=cerulean-cloud
```

### Running tests

You can run tests using `pytest` commands:
```sh
pytest
pytest test/test_cerulean_cloud/test_tiling.py # run only tests in a specific module
pytest test/test_cerulean_cloud/test_tiling.py::test_from_base_tiles_create_infer # run only a specific test
```

The PostgreSQL fixtures use Psycopg 3, which is included in `requirements-test.txt`.

### Pulumi
#### Check available stages
```
pulumi stack ls
```
Select another stage
```
pulumi stack select test
```

#### Set config
Set secret values with (passwords, keys, etc):
```
pulumi config set db:db-password --secret
```

Set other config values with:
```
pulumi config set infra_distance
```
#### Preview changes (no need to run locally)

Make sure docker is running in your machine before running this command.
```
pulumi preview
```

This would be the output:
```
Previewing update (test):

docker:index:RemoteImage cerulean-cloud-images-test-remote-offset  completing deletion from previous update
docker:index:RemoteImage cerulean-cloud-images-test-remote-orchestrator  completing deletion from previous update
docker:index:RemoteImage cerulean-cloud-images-test-remote-tipg  completing deletion from previous update
-  docker:index:RemoteImage cerulean-cloud-images-test-remote-offset delete completing deletion from previous update
-  docker:index:RemoteImage cerulean-cloud-images-test-remote-tipg delete completing deletion from previous update
-  docker:index:RemoteImage cerulean-cloud-images-test-remote-orchestrator delete completing deletion from previous update
...
pulumi:pulumi:Stack cerulean-cloud-test running Creating lambda package [running in Docker]...
pulumi:pulumi:Stack cerulean-cloud-test running Building docker image...
pulumi:pulumi:Stack cerulean-cloud-test running Copying package.zip ...
pulumi:pulumi:Stack cerulean-cloud-test running Copied package package.zip ...
pulumi:pulumi:Stack cerulean-cloud-test  4 messages
```

This process is run on push on any open PRs, and you'll be able to see the output as a comment in your PR as this [one](https://github.com/SkyTruth/cerulean-cloud/pull/61#issuecomment-1205573107).
#### Deploy changes (no need to run locally)
```
pulumi up
```

#### Destroy and rebuild
pulumi destroy
Use GUI to delete the database
pulumi refresh
pulumi state delete <URN of IAM if sticky>
pulumi refresh
pulumi destroy
test and deploy
If there is a lock on the stack, you can delete that lock in gs://cerulean-cloud-state/cerulean-cloud-images

## Database

![Database Schema as of 2023-08-01](<Database Schema 2023-08-01.png>)

### Connecting

In order to connect to the deployed database, you can use the [Cloud SQL proxy for authentication](https://cloud.google.com/sql/docs/mysql/connect-admin-proxy). First install the proxy in your local machine (instructions [here](https://cloud.google.com/sql/docs/mysql/connect-admin-proxy#install)).

You can then find the instance connection name and the connection string in the outputs of your active pulumi stack:
```sh
pulumi stack --show-secrets
# use `database_instance_name` in Cloud SQL proxy
# use `database_url_alembic` to connect in your client
```

Start the Cloud SQL proxy (make sure you are properly authenticated with GCP):
```sh
cd . # where cloud_sql_proxy
./cloud_sql_proxy -instances=$'{database_instance_name}'=tcp:0.0.0.0:5432
```

In order to connect in pgAdmin, you can take apart the connection string that you get from the pulumi output:
```sh
postgresql://cerulean-cloud-test-database:some_password@127.0.0.1:5432/cerulean-cloud-test-database
# postgresql://${USER}:${PASSWORD}@${HOST}:${PORT}/${DATABASE_NAME}
# HOST and PORT refer to the cloud sql proxy host (your localhost)
```

In another process connect to the database (i.e. with `psql`):
```sh
psql ${database_url_alembic}
```

### Migrations

**TEST.** Sync with main before dispatching **Test and Deploy**. Older workflows can still
migrate shared TEST. A new revision, other changes under `alembic/` or `alembic.ini`, or the
`isolated_database` checkbox select a fresh database. Editing or removing a deployed revision
fails. Other deployments skip the restore and use shared TEST.

**Shared TEST reset.** The deployment checkbox creates an isolated copy. For shared
TEST, check queued work and confirm `pulumi stack output active_database --stack test`
says `shared`. Run **Reset Shared TEST Database** on `main` and type `RESET SHARED TEST`.
The workflow validates the migrated copy before swapping names. Idle service connections
close. TEST-only data and grants stay offline in `ceru_test_previous`. Roles and queues
survive. Run **Test and Deploy** with the checkbox clear. Use `ROLLBACK SHARED TEST`
to swap back or `DELETE TEST BACKUP` to permanently remove the offline copy once verified.

**New columns.** In the migration, use `sa.Column("notes", sa.Text(), comment="needs-sanitization: true")`
or `COMMENT ON COLUMN public.example.count IS 'needs-sanitization: false'`. CI checks each
revision after `9c73b5c1d2e4` for unclassified public table columns before any deployment.
Neither label exports data. Review [the explicit projections](scripts/branch_db/sample.py)
for every new export. The schema digest separately protects executable SQL and defaults.

Isolation restores up to 1,000 recent, old and unusual orchestrator runs at PROD's recorded
revision, upgrades to branch head and validates before switching services. Queues and services
remain shared. Check in-flight work. ASA and alert schedules pause and ASA, alerts and relevancy
use dry-run settings. Verify `pulumi stack output active_database --stack test` and the affected
rows. Dispatch updated main without the checkbox to return to `shared`. Successful deployments
retire previous copies. Daily cleanup retries idle drops and collects unfinished preparations
after six hours. After a partial rollout, redeploy a known good branch to release protected copies.

**Keep snapshots private.** TEST includes the sampled slicks' EEZ, IHO and MPA areas,
chunks, published translations and links. User-created and user-owned areas stay out.
Source IDs, external IDs, attributes, geometry and GeoJSON are real. Public TiPG exposes
reference AOIs and source IDs. Check API and UI access before connecting a refreshed copy.
The archive omits original scene URLs. Both isolated restores and shared resets rebuild
the imagery URLs from scene IDs and the TEST TiTiler endpoint, without embedding credentials.

**Staff access.** Only `@skytruth.org` users remain, with real IDs, emails, verification and
ban flags. Verified, unbanned staff get the app's `admin` role. Fixed test profile values
let staff skip onboarding. Staff reviews and requests stay linked. Other users' source
verifications lose the user ID. Accounts, sessions, tokens, private notes, escalations,
filters and subscriptions stay out. Sign in again. Keep outbound email and CRM integrations
in test mode.

<details>
<summary>TEST setup and private manual refresh</summary>

**Once.** Run shared TEST to export its routing. Create `cerulean_test_branch` on TEST with
`LOGIN NOINHERIT NOCREATEDB NOCREATEROLE`, no memberships and no shared grants. TEST's owner
needs access to `postgres`, CREATEDB and PostGIS. In Secret Manager in `cerulean-338116`, store
`cerulean_test_branch:<password>` in `cerulean-ui-test-branch` without a trailing newline.
Use the login's random 32–128 character password (letters, digits, `_`, `-`). Grant the
deployment identity read access to this secret. Isolated deploys read it once for restore
and Pulumi. No GitHub password secret is required.

**Hosted TEST UI.** Leave `TEST_UI_SHARED_DB_SECRET` unset until the UI scopes Redis and
sessions by `TEST_DB_ROUTE` and `/api/health` returns `status: ok`, `revision` (Cloud Run
`K_REVISION`) and `database` (PostgreSQL `current_database()`). Then grant the TEST UI
identity read access to the same branch secret and set the GitHub `test` environment
variable `TEST_UI_SHARED_DB_SECRET` to the UI's existing shared `DB_SECRET_NAME`.
The deploy updates only `DB_NAME`, `DB_SECRET_NAME` and `TEST_DB_ROUTE` on `cerulean-ui-test`.
If routing or verification fails, the previous database stays protected for recovery.

Use a dedicated private bucket with uniform access and enforced public access prevention.
Check inherited grants, versioning and soft delete. Give TEST object get/list only and the
maintainer bucket metadata read and object get/list/create/delete. Use a separate project if
TEST inherits write access. Set the repository variable `TEST_SNAPSHOT_BUCKET` to the bucket
name. The two newest live dumps stay under `cerulean/v4/`. Only trusted branches should run
TEST. Its existing cloud privileges can still affect PROD.

**Each refresh.** A trusted maintainer runs this from reviewed main on a private machine
with Python 3.11, `psycopg[binary]`, `google-cloud-storage`, PostgreSQL 18 with PostGIS
on PATH and local Google credentials. Keep PROD credentials out of GitHub. Use a temporary
`cerulean_snapshot_reader` login on PROD with the same role restrictions as above and
[these reader grants](scripts/branch_db/reader.sql). Schema locks require read access even
to accounts and sessions. Disable the login after use, including on failure.

1. Start the Cloud SQL Auth Proxy for the verified PROD instance on `127.0.0.1:5433`.
   On first use and after schema changes, privately review the schema for embedded secrets,
   executable SQL and defaults, and review [which fields leave PROD](scripts/branch_db/sample.py).

   ```sh
   umask 077
   review="$(mktemp -d)"
   pg_dump -h 127.0.0.1 -p 5433 -U cerulean_snapshot_reader -d cerulean-cloud-prod20240903-database \
     -Fc -n public --schema-only --no-comments --no-acl --no-security-labels --no-publications --no-subscriptions -f "$review/public.dump"
   pg_restore -n public --no-owner --no-acl --no-tablespaces --schema-only -f "$review/public.sql" "$review/public.dump"
   less "$review/public.sql"
   python -c 'import sys; from scripts.branch_db.snapshot import ddl_digest; print(ddl_digest(sys.argv[1]))' "$review/public.dump"
   ```

2. Set `APPROVED_SCHEMA_SHA256` locally to the reviewed digest. Run the publisher and enter
   the reader password at the prompt. The temporary PostGIS cluster uses a private Unix socket.
   A schema mismatch stops the export before any rows are copied.

   ```sh
   TEST_SNAPSHOT_BUCKET=your-private-bucket APPROVED_SCHEMA_SHA256=reviewed-digest python -m scripts.branch_db.deploy snapshot
   ```

3. Stop the proxy, disable the reader login and remove the private review files. Check the
   counts and size (1 GiB dump, 4 GiB restored). Copy the printed `TEST_SNAPSHOT_SHA256`
   directly into the GitHub repository variable of that name. TEST checks the
   downloaded bytes against it before restore. A newer upload alone cannot switch samples.
4. Run **Test and Deploy** with `isolated_database` checked. Verify the active database
   and public TiPG output. Real scene and slick geometry and times remain. Refresh manually
   after PROD schema changes and at least every 14 days while using isolation. Stale or
   missing approved samples stop the deploy. Rehearse production-scale locking separately.

</details>

**Automatic sanitization after a Console restore** (disabled by default).
Before restoring, dispatch **Database maintenance → refresh** on reviewed main.
Supply the exact verified PROD backup (`projects/cerulean-338116/backups/UID`) and
Console operator email. Confirm an independent recovery point, target capacity,
drained clients and exclusive restore access. Keep outbound delivery suppressed.
Wait for **Armed** in the approved run (65 minutes for cached connector certificates).
Restore that backup to the printed STAGING instance in Console within the two-hour
window. This is the last operator step. The same run checks the audit records and
operation, repairs the copied roles and database, runs [the sanitizer](scripts/branch_db/sanitize_staging.sql)
and verifies its receipt, data and a tile before lifting the block. It leaves
service settings unchanged. An ordinary disaster recovery restore never starts a run.

**Before enabling**, prove the following with synthetic data in an authorized disposable
trial. The current smaller STAGING tier is ineligible. No live restore is authorized.

- Use the protected environment and credentials below. Require PostgreSQL 18, at least
  the source CPU, RAM and storage, connector enforcement, connector-compatible clients
  and IAM database authentication. Verify the backup has the expected database, owner,
  and recovery IAM login with rights to rename the database, change ownership and manage
  the copied owner, reader and postgres credentials. Review grants and membership.
  Restrict `STAGING_RESTORE_ACCOUNT` to this workflow, STAGING connection and IAM login,
  audit/operation and policy reads, and binding one dedicated tag to STAGING. Prove
  it cannot access PROD or initiate restores.
- Set repository variables `STAGING_REFRESH_INSTANCE` and `STAGING_RESTORE_TAG`
  (`tagValues/ID`) consistently across both environments. Give deploy and maintenance
  identities tag listing access. The project deny policy `staging-restore` must have one
  rule matching `resource.matchTagId('tagKeys/ID', 'tagValues/ID')` denying Cloud SQL
  connect, executeSql, executeSqlReadOnly, export and clone to everyone except the
  recovery account. Verify that the tag and denial survive restore, including UI,
  tagged revisions, workers and direct clients. Check staff login and public access
  after cleanup. Only then set protected `STAGING_RESTORE_VERIFIED` to the connection name.

On failure or cancellation, keep the tag and backups restricted. The tag blocks
deploys and maintenance independently of the runner. Check the operation and
`staging_restore.receipt` before any intervention. Validate a committed result or
recover from the independent backup under isolation. Never replay a run. Remove the
tag manually only after verified recovery. Review schema changes against both fixtures
before changing the sanitizer's Alembic revision or column hashes.

**STAGING candidate refresh.** First restrict access to the old raw copy and backups, review access logs
and rotate any exposed credentials. Main pushes still migrate live STAGING. Use **Database
maintenance** on protected main with a separate, reviewer-gated `staging-refresh` environment.
Set its variables `STAGING_REFRESH_INSTANCE` (STAGING connection name),
`STAGING_REFRESH_WIF_PROVIDER` and `STAGING_REFRESH_SERVICE_ACCOUNT`. Restrict this identity
to that environment and workflow on main, with Cloud SQL Client only on STAGING. Set the
STAGING owner's `STAGING_REFRESH_PASSWORD` there. Verify CREATEDB, PostGIS and rename rights.
Set the environment variable `STAGING_REFRESH_TITILER_URL` to the exact output of
`pulumi stack output titiler_sentinel_url --stack staging`. Store the STAGING tiler's
key as the environment secret `STAGING_REFRESH_TITILER_KEY`. Promotion and Console refresh use this
key. Use a fresh dispatch on current main for each operation, including retries.
Maintenance and **Deploy [STAGING]** share a queue. A new job can replace a pending
job. Before dispatching maintenance, let queued and running STAGING deploys finish.
Afterwards, verify the latest main commit deployed successfully.

1. **Prepare privately.** Use the reviewed main checkout, temporary PROD reader, schema
   approval and local proxy on port 5433 described above. Start a second Cloud SQL Auth
   Proxy for the verified STAGING instance on `127.0.0.1:5434`. Run the following on the
   maintainer machine and enter both passwords at the prompts.

   ```sh
   STAGING_REFRESH_TITILER_URL="$(pulumi stack output titiler_sentinel_url --stack staging)" \
     STAGING_REFRESH_INSTANCE=staging-connection-name APPROVED_SCHEMA_SHA256=reviewed-digest \
     python -m scripts.branch_db.deploy prepare
   ```

   This streams all runs, sources and public reference AOIs, including unlinked rows, into
   one private STAGING candidate. The staff and privacy rules above still apply.
   STAGING preserves every trigger's original type and log, including PROD log links.
   The staff TiPG API exposes this table. Review staff access before promotion.
   TEST replaces types with `snapshot` and redacts trigger logs. Both environments
   redact inference run logs.
   Prefer an approved replica off peak. Budget for the long read, both databases, WAL and indexes.
   Preparation builds tile URLs from scene IDs using the STAGING endpoint during the copy.
   Stop both proxies and disable the PROD login even on failure. Review counts and grants.
   **discard** deletes a marked, unpromoted candidate.
2. Before **promote**, deploy main and schedule downtime. Pause STAGING schedulers, scene intake
   and the orchestrator, historical and ASA task queues. Let workers finish. Record scaling and
   [scale to zero](https://docs.cloud.google.com/run/docs/configuring/services/manual-scaling)
   both STAGING TiPG services and the orchestrator. Stop tagged traffic, close UI pools and
   disconnect SQL clients. From `postgres`, record the live database OID from `pg_database`
   for recovery and check `pg_stat_activity`. Promotion ignores autovacuum workers but
   refuses other sessions on either database. Drain and retry without forcing disconnects.
3. Promotion checks all scene URLs against the configured endpoint, upgrades and validates
   the candidate, and fetches and decodes a tile for an active slick. It swaps the names
   atomically and repeats the tile check against the new live database. If the check fails
   after the swap, the new database is already live. Keep intake paused, retain the offline
   predecessor and investigate before resuming. STAGING-only writes, login sessions and
   extra grants do not transfer. Restore required grants and scaling.
   Sign in again and check staff admin access, HITL history, public queries and disabled alerts
   before resuming queues and intake. Keep the predecessor offline until sign-off.
   **remove-retired** deletes only that marked copy. Review retained backups separately.
   A third copy is blocked.

<details>
<summary>Manual recovery after a committed STAGING swap</summary>

Keep traffic and writes paused. Check the tiler and grants first. Restore the predecessor
only if it is safe to serve, including its data, credentials and grants. Stop if writes
have resumed or the old copy still contains unapproved PROD data. Keep deploys paused
and connect as the STAGING owner to `postgres` on the verified STAGING instance.

```sql
BEGIN;
SET LOCAL lock_timeout = '5s';
SELECT pg_advisory_xact_lock(hashtext('staging-refresh'));
SELECT datname, oid, pg_get_userbyid(datdba) AS owner, datallowconn,
       shobj_description(oid, 'pg_database') AS marker
FROM pg_database
WHERE datname IN ('cerulean-cloud-staging-database', 'ceru_staging_retired', 'ceru_staging_candidate');
```

Expect exactly two databases owned by the STAGING login. Live must be enabled and
unmarked. The retired copy must match the recorded OID, be offline and carry the
`cerulean-staging-v1:offline` marker. On any mismatch or error, run `ROLLBACK;` and
investigate. Otherwise, in the same session, swap them back and keep the failed copy offline.

```sql
ALTER DATABASE "cerulean-cloud-staging-database" ALLOW_CONNECTIONS false;
ALTER DATABASE "cerulean-cloud-staging-database" RENAME TO ceru_staging_candidate;
ALTER DATABASE ceru_staging_retired RENAME TO "cerulean-cloud-staging-database";
ALTER DATABASE ceru_staging_candidate RENAME TO ceru_staging_retired;
ALTER DATABASE "cerulean-cloud-staging-database" ALLOW_CONNECTIONS true;
COMMENT ON DATABASE "cerulean-cloud-staging-database" IS NULL;
COMMENT ON DATABASE ceru_staging_retired IS 'cerulean-staging-v1:offline';
COMMIT;
```

Confirm the live OID matches the original. Repeat the access and imagery checks above
before resuming traffic. Retain the failed copy until the investigation is complete.

</details>

We are using [alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html) to run migration in our database. You can create a new revision using:
```sh
alembic revision -m "Add new table"
```
And apply this revision with:
```sh
# For branch migrations, set DB_URL to a disposable local PostGIS database.
alembic upgrade head
```

If you want to look at common operations with `alembic` make sure to check out the previously run migrations in the `alembic/versions` folder. For instance:
- [Adding tables](alembic/versions/3c4693517ef6_add_tables.py)
- [Adding views](alembic/versions/39277f6278f4_add_view.py)
- [Adding records](alembic/versions/c941681a050d_add_initial_records.py)
- [Adding columns to existing tables](alembic/versions/0a4536575154_add_simplified_eez_geom.py [OUTDATED])
- And much more!

During the deployment process with GitHub Actions, migrations will be automatically run when new revisions are included in the branch/commit.

## Authentication

Most services deployed with cerulean-cloud are safeguarded against abuse by outside actors using an API key authentication. This means that when interacting with the majority of the endpoints in your client of choice (i.e. `httpx` in Python, `curl` in your terminal, Postman or QGIS) you should make sure to include the following authentication header:

```json
{"Authorization": "Bearer SOME_API_KEY"}
```

The API_KEY we use is set on the stack configuration file with pulumi and is encrypted. In order to access the API key for the currently selected stack you can run:
```sh
pulumi stack output api_key
```

You could then save this value as an environment variable for later use.

As an example, to place a request to the cloud run orchestrator, using `httpx` you'd do the following:
```python
import httpx
URL = "https://cerulean-cloud-test-cr-orchestrator-5qkjkyomta-ew.a.run.app"
API_KEY= "SOME_API_KEY"
SCENES = [
    "S1A_IW_GRDH_1SDV_20230523T224049_20230523T224114_048667_05DA7A_91D1", # INDONESIA
    "S1A_IW_GRDH_1SDV_20230320T062953_20230320T063018_047724_05BB92_AC28", # UK
    "S1A_IW_GRDH_1SDV_20210523T005625_20210523T005651_038008_047C68_FE94", # INDIA
    "S1A_IW_GRDH_1SDV_20230711T160632_20230711T160657_049378_05F013_448A", # EGYPT
    "S1A_IW_GRDH_1SDV_20230330T015937_20230330T020003_047867_05C077_A6AC", # OMAN
    "S1A_IW_GRDH_1SDV_20230302T001557_20230302T001622_047458_05B29B_DF03", # MEXICO
    "S1A_IW_GRDH_1SDV_20230618T232014_20230618T232039_049047_05E5E0_718C", # USA
]
for scene_id in SCENES:
	orchestrator_result = httpx.post(URL+"/orchestrate",
									json={"scene_id": f"{scene_id}"},
									timeout=None,
									headers={"Authorization": f"Bearer {API_KEY}"})
	print(orchestrator_result)
```

The services deployed by cerulean-cloud that DO NOT require this API key are:
- tipg Cloud Run
- Scene relevancy Cloud Function


## Historical processing and scene inventory

Historical-run discovers Sentinel-1 scenes through **EODAG's GEODES catalog**.
The `eodag` selector takes UTC start/end boundaries and an optional GeoJSON
FeatureCollection region, searches `S1_SAR_GRD` products containing VV
(SV `VV` or DV `VV VH`), and retains H/M-resolution scenes intersecting the ocean.
Discovery uses the same low-resolution ocean mask as live scene relevancy, which
excludes the Caspian Sea.
Filtering selects whole scenes; it does not clip inference to the requested region.
Explicit `scene_ids` or the CLI's `scenes` command accept already selected IDs,
including CSV input.
Omit `--geometry` for a global search, or pass `--geometry region.geojson` to
restrict the region. HTTP requests may omit `geometry` or set it to `null`.
Global runs store `NULL` in the backfill record's geometry column and use the
same ocean and scene history filters as regional searches.
Use `--mode EW --mode IW --mode SM` to select multiple acquisition modes, or
repeat any subset of those choices. Mode values are case-insensitive in the CLI.
Omitting `--mode` leaves acquisition mode unrestricted. HTTP requests accept a
nonempty `modes` list, such as `["EW", "IW", "SM"]`, for EODAG discovery.
Discovery uses the bundled `geodes.yml`, compatible with the pinned EODAG version.
Public metadata search requires no GEODES key and does not download imagery.
Catalog URNs are mapped to Sentinel scene names before queueing.
Discovery splits date-range searches into seven-day windows and starts up to **32
GEODES requests at once** across windows and pages. The first page gives the total
for its window. The runner requests 80 products per page and reuses each worker's
HTTP connection. Set `GEODES_PAGE_WORKERS` to an integer from 1 to 32 to lower
concurrency when needed.

The runner makes up to three attempts per page for transient errors. On page 1,
it retries an HTTP 400 only when GEODES returns its known `Runtime error occured`
response. Other HTTP 400s on page 1 stop the search immediately.
On a later page advertised by the catalog,
the runner retries the same request with backoff. It validates
page sizes, consistent totals, and unique catalog records within each window before
submitting tasks. A record on a shared date boundary is counted once. A missing
or repeated page stops submission.

Every path deduplicates IDs. By default, historical runs exclude scenes with any
`orchestrator_run.success IS TRUE` in the selected stack's database, including in
previews and dry runs. Failed or unfinished runs and scene metadata alone remain
eligible. Use `--overwrite` to skip that lookup and include previously processed
scenes for either date-range discovery or `scenes`. HTTP requests and direct runner
calls use `"overwrite": true`. The response's `already_processed_scene_count`
counts excluded scenes and is zero with `--overwrite` because the lookup is skipped.
Already queued or running scenes are not atomically reserved, so inspect partial
failures before resubmitting.

The CLI defaults to EODAG discovery, so the `eodag` selector can be omitted.
Use `scenes` for explicit IDs or a CSV; the explicit `eodag` selector also works.
Run `python -m scripts.historical_run eodag --help` for discovery options.
The CLI uses the deployed historical-run endpoint
by default, with `CERULEAN_API_KEY` and either `HISTORICAL_RUN_URL`/`--url` or
Pulumi's `historical_run_url` output for the selected `--stage` stack. Use `--local`
to run the same Python runner directly, with database access and Cloud Tasks
credentials. All historical submissions default to dry-run processing:

| CLI option | Processing behavior |
| --- | --- |
| Omitted | Dry-run |
| `--dry-run` or `--dry-run=true` | Dry-run |
| `--dry-run=false` | Inference enabled |

`--dry-run True` and `--dry-run False` also work. The previous `--no-dry-run`
flag remains an alias for `--dry-run=false`; supplying both options is rejected.
Dry-run submissions still create backfill records and queue tasks; the
orchestrator stops before inference. HTTP requests and direct runner calls also
default to `dry_run: true`; explicitly pass the JSON boolean `false` to process.
`--list-only` returns IDs without creating triggers or tasks. Combine it with
`--overwrite` to preview the selection without a database connection. To rerun
inference, use `--overwrite --dry-run=false`.

```bash
# Preview a full UTC day locally through EODAG/GEODES.
python -m scripts.historical_run --local --stage test --env-file notebooks/.env \
  --date-start 2025-01-01 --date-end 2025-01-02 \
  --list-only

# Use a local Cloud SQL proxy on port 5434 with the selected stack's credentials.
python -m scripts.historical_run --local --stage test --env-file notebooks/.env \
  --db-host 127.0.0.1 --db-port 5434 \
  --date-start 2025-01-01 --date-end 2025-01-02 \
  --list-only

# Queue a month of dry-run tasks for the selected modes (the default is dry-run).
python -m scripts.historical_run --local --stage test --env-file notebooks/.env \
  --date-start 2025-01-01 --date-end 2025-02-01 \
  --mode EW --mode IW --mode SM

# Enable inference explicitly for a CSV with a scene_id column.
python -m scripts.historical_run --local --stage test --env-file notebooks/.env scenes \
  --csv notebooks/scene_ids.csv --dry-run=false --manual-trigger

# Process 2022 oldest first; tasks become ready at 90% of 3,200 scenes per hour.
python -m scripts.historical_run --local --stage test --env-file notebooks/.env \
  --date-start 2022-01-01 --date-end 2023-01-01 --dry-run=false --throughput 3200

# Queue 2021 to start releasing when the 2022 run's schedule ends.
python -m scripts.historical_run --local --stage test --env-file notebooks/.env \
  --date-start 2021-01-01 --date-end 2022-01-01 --dry-run=false --throughput 3200 \
  --release-start <release_end from the 2022 run>
```

`python scripts/historical_run.py` supports the same options. EODAG uses time
boundaries: for a day-long search, pass that day's date and the following date.
Polarization must include VV (SV `VV` or DV `VV VH`), independently of mode
selection. Only high (`GRDH`) and medium (`GRDM`) resolution scenes are selected;
full resolution (`GRDF`) is excluded. These resolution, polarization, and ocean
filters always apply to date-range discovery.

Local `--env-file` loads the notebook's `STACK_SECRETS` configuration.
`--stage test`, `staging`, and `prod20240903` select its `TEST`, `STAGING`, and
`PRODUCTION` entries. With `STACK_SECRETS`, project/region default to
`cerulean-338116`/`europe-west1` (override with `GCPPROJECT`/`GCPREGION`). Pulumi
creates one historical queue per stack and exports its name as `historical_run_queue`.
The CLI, notebook, and deployed endpoint select the queue for their stack:

| Stage | Historical queue |
| --- | --- |
| TEST | `orchestrator-backlog-test` |
| STAGING | `orchestrator-backlog-staging` |
| PROD | `orchestrator-backlog-prod20240903` |

Each queue has its own dispatch limits and can be purged independently. A
[purge](https://docs.cloud.google.com/tasks/docs/reference/rest/v2/projects.locations.queues/purge)
applies to all historical runs in that stage's queue and can take up to a minute.
The earlier shared `orchestrator-backlog` queue can drain tasks submitted before
this change.
Missing or inaccessible queues stop submission. Legacy `QUEUE` and
`HISTORICAL_QUEUE` settings cannot redirect submissions.

Alternatively, export `DB_URL`, `GCPPROJECT`, `GCPREGION`,
`ORCHESTRATOR_URL`, and `API_KEY` directly. `HISTORICAL_DB_URL` overrides the DB URL
for a local proxy; `postgresql+asyncpg://` URLs are normalized for asyncpg.
With `--local`, `--db-host` and `--db-port` override only the corresponding
connection settings, preserving the selected URL's credentials, database name,
and other query parameters. Pass these options before the selector or search
options. They apply after `HISTORICAL_DB_URL` (when set), replacing matching
`host`/`port` query parameters so a Cloud SQL socket cannot override the explicit
TCP destination. Without these flags, existing socket and TCP connections keep
their current behavior. These options are rejected without `--local`.
Local previews need DB access unless using `--overwrite`. Queueing needs DB
access for run tracking and Google application default credentials with permission
to create tasks in the selected stage's queue.
No queue-list permission or queue-name secret is needed. The local path uses no
historical-run endpoint or Pulumi lookup once the stage's queue exists.

Local discovery runs once. Each run submits batches of up to 100 tasks through
Cloud Tasks' `tasks:batchCreate` API with up to **32 operations in flight**. Set
`HISTORICAL_BATCH_WORKERS` to an integer from 1 to 32 to lower submission concurrency.
Workers take the oldest acquisition days first within each Monday–Sunday UTC week.
Once Cloud Tasks confirms every batch for that week, workers move to the next week.
Batches within a week can finish in any order, and sparse weeks use fewer workers.

Cloud Tasks dispatches ready tasks in no guaranteed order, so a run whose tasks
are all ready at once can process later weeks before earlier ones.
`--throughput SCENES_PER_HOUR` (HTTP: `throughput`) staggers when tasks become
ready. Prod processed about 3,200 scenes per hour in November 2026. Tasks are
released at 90% of the stated throughput: each batch's `scheduleTime` is the
release start plus the scenes ahead of it divided by that release rate, so a week
with twice the scenes gets twice the time. The 10% margin lets each slot drain
before the next opens and lets the queue catch up after a slowdown, at the cost of
about 10% more wall-clock time. If real throughput stays below the release rate,
ready tasks accumulate and the order loosens; to correct the estimate, purge the
queue and rerun with a new one, since the history check skips completed scenes.

The release starts when submission starts, unless `--release-start` (HTTP:
`release_start`, ISO 8601, UTC when it has no offset) sets another time. The output
reports `release_rate`, `release_start`, and `release_end`; passing one run's
`release_end` as the next run's `--release-start` releases the second run after the
first. The schedule follows the clock even while the queue is paused. Cloud Tasks
accepts a `scheduleTime` at most 30 days ahead, so a schedule ending later is
rejected before any task is created: split the date range. `--list-only` with
`--throughput` previews the release window.

The local CLI rechecks scene history before each batch by default, with up to four
of those checks in flight. All batches share one `HISTORICAL_RUN` trigger.
On a failed or partial batch, the runner stops launching more batches and lets
in-flight operations finish reporting their outcomes. It does not retry submissions
automatically. Tasks carry the trigger ID and a 30-minute execution deadline.
`manual_trigger: true` gives
source-association tasks run-specific names. Queue submission success does not
mean inference has completed. Local stdout contains one final JSON object with
run IDs and totals. Progress and batch confirmations go to stderr.

Local enqueue records the run in the `historical_run` table: selection, dry-run
setting, redacted command, Git revision, start and end times, confirmed task count,
success, and error. The row is inserted before discovery, so a killed run keeps a
`NULL` end time and a missing table stops submission. Failed submissions leave the
task total unknown (`NULL`). List-only runs create no history row.

HTTP submission and discovery share a 450-second budget from function entry.
Local batches have separate 450-second queue-submission budgets, with no overall
function deadline on local discovery. HTTP requests default to dry-run
when omitted and record a cloud function log link. Local runs print
progress locally and leave the trigger log link empty.

`notebooks/TriggerOnDemand.ipynb` triggers short scene lists by hand and does not
use the local runner. Setup reads the selected stack's entry from `STACK_SECRETS`
in `.env`; rerun it after changing stacks. Scenes come from an explicit list or a
CSV with an `s1_scene_id` column, and a second CSV in the same format removes
scenes from the list. The orchestrator cells either post records in batches of 100
to the stack's scene relevancy function, which adds them to the orchestrator queue
that daily scenes use, or post each scene straight to the orchestrator's
`/orchestrate` endpoint with a 0.1-second timeout and errors ignored. With
`USE_FAKE_FOOTPRINT = True` (the default), scene relevancy records carry a
placeholder footprint instead of one read from `productInfo.json` in the
requester-pays `sentinel-s1-l1c` bucket. Neither route checks whether a scene
already succeeded, so a scene sent twice runs twice, and neither writes a
`historical_run` row. The ASA cells create one Cloud Task per scene, post each
scene to the ASA function, or run one VESSEL batch through the stack's paused
backlog Scheduler job for unfinished, not-yet-queued runs captured since the
oldest scene in the list. Other cells download GeoTIFFs, list scene IDs by date
from the AWS Open Data bucket, and send a date range's scenes to scene
relevancy. Backfills belong in the CLI above, which skips completed scenes, uses
the stage's historical queue, and records the run.

### Historical run diagnostics

`scripts/historical_run_diagnostics.py` reports how a historical run is going. It
only reads: the database session is opened read-only, and the GCP calls are lookups.

```sh
# Latest non-dry-run historical run on the test stack.
python scripts/historical_run_diagnostics.py --stage test --env-file notebooks/.env

# A specific run, saved as JSON, with the baseline taken from another database.
python scripts/historical_run_diagnostics.py --stage test --historical-run-id 12 \
  --baseline-db-url "$PROD_DB_URL" --json run12.json

# Database sections only (no Google credentials needed).
python scripts/historical_run_diagnostics.py --stage test --skip-gcp
```

The database URL comes from `--db-url`, then `STACK_SECRETS` (same stage keys as
`historical_run.py`), then `HISTORICAL_DB_URL` or `DB_URL`. GCP lookups use Google
application default credentials and `GCPPROJECT`/`GCPREGION` (defaults
`cerulean-338116`/`europe-west1`). A run is selected by `--historical-run-id` or
`--trigger-id` (both repeatable); with neither, the latest non-dry-run
`historical_run` row is used. Queue lookups default to the selected stage's
historical queue. Use `--queue orchestrator-backlog` to inspect a run submitted
to the earlier shared queue.

The report covers:

1. **Run**: IDs, scene dates, scenes found by EODAG, tasks queued, the git hash the
   run was submitted from, submission start.
2. **Orchestrator**: scenes succeeded, failed, crashed, and in progress, counted per
   scene because each retry adds an `orchestrator_run` row; queued scenes that never
   reached the database (antimeridian, no ocean tiles, dry run); backlog queue depth;
   earliest start and latest end time. Verdict `RUNNING`, `COMPLETE`, or `IDLE` when
   the queue was not checked.
3. **ASA**: queue depth, slicks reached and pending, source associations by type,
   and slicks reached with no source. ASA records no run of its own, so a slick
   counts as reached once its `geometric_slick_potential` is set or it has a source.
   `STALLED` means the queue is empty while slicks are still pending.
4. **Runtime**: submission start to the last slick, orchestrator end, or source
   association; provisional until both verdicts are `COMPLETE`.
5. **Benchmarks**: slicks per scene and sources per slick against live
   (`SNS_TOPIC`) scenes from the past year (`--baseline-start`/`--baseline-end`),
   flagged beyond `--tolerance-pct` (default 50). Baselines under 100 scenes are
   shown but not graded.
6. **Bottlenecks**: peak orchestrator, inference, and ASA instance counts against
   their configured limits, peak database connections against `max_connections`,
   and peak backlog depth, each with the time of the peak. Cloud Monitoring keeps
   these metrics for about six weeks, so save `--json` output for the record.

Queue depths can include other runs in the same stage. ASA tasks are narrowed to
the run by the scene date in the task name when the queue holds 5,000 tasks or fewer.

## ASA batch runs

INFRA source association runs right after inference. VESSEL and DARK run in a daily
batch at 05:00 UTC. A scene is eligible when its AIS window (through six hours
after capture) ends on or before the latest date in Global Fishing Watch's
`segs_activity_daily` table. A second Cloud Scheduler job handles the backlog
at 30 minutes past each hour. Both jobs POST to the ASA Cloud Function using
the same authorized service account.
Each deploy pauses staging's daily job. The backlog job starts paused on every stack.

At 09:45 UTC, after the daily job's last possible retry, the `cf-alerts` function
reads that job's last attempt and posts to the pipeline alerts Slack channel if it
failed or the day's run never started.

### What you send

The daily job sends every option at its default:

```json
{"batch": true, "lookback_days": 32, "pivot": null, "retry_incomplete": false}
```

A one-off run reaching older scenes changes some of them, for example:

```json
{"batch": true, "lookback_days": 1500, "pivot": "2024-06-01", "retry_incomplete": true}
```

| Field | Meaning |
|---|---|
| `batch` | Required, `true`: a batch run, not a single scene. |
| `lookback_days` | Whole days back from now to look for scenes. Default 32, the daily run. Above 32 makes a one-off run and allows a `pivot`. |
| `pivot` | A UTC date, `"YYYY-MM-DD"`. The run lines up scenes oldest to newest, starts at that date's midnight, goes forward, then wraps around to the oldest. It must fall between the lookback start and the latest eligible capture date. Default: a random start. |
| `retry_incomplete` | Set to `true` to requeue eligible unfinished work immediately, including after a purge. Each force run creates fresh task names, so it can duplicate work still queued or running. With the default `false`, the daily batch waits one hour before retrying and a one-off batch skips previously queued runs. |

A bad value gets HTTP 400 naming the problem, for example
`pivot must fall from <first date> to <last date>`.

### Working through a backlog

1. Open Cloud Scheduler in project `cerulean-338116`, region `europe-west1`, and
   select the job whose name starts with `cerulean-cloud-<stack>-cf-asa-backlog-scheduler`.
2. Check the request body. The default lookback is 2,557 days (about seven years).
   Choose a lookback longer than 32 days that still covers the oldest intended
   capture at the expected finish date. Keep `retry_incomplete` false.
3. Click **Resume** once. Each hourly invocation skips previously queued runs.
   Each batch considers up to 1,000 runs and limits uncached VESSEL work to 30 AIS dates.
4. Click **Pause** when you want to stop the hourly runs. Tasks already queued
   continue processing.

Both jobs take the same database lock before selecting work. A busy hourly job
skips that tick. The daily job returns HTTP 503 on contention, and Scheduler
retries failed daily requests up to four times, 30 minutes after each failure. CI
refreshes Pulumi state and preserves the backlog job's body and pause setting.

The function logs `Created task ...` for each scene queued,
`Scene <id>: ... failed` for a scene that failed in the batch, and
`N scenes wait for GFW to publish their AIS` for scenes past GFW's published data.
Each queued run gets `orchestrator_run.asa_batch_queued_at`.

## Adding a new Pulumi Stack
Don't forget to edit the following places:
- Historical-run discovers its URL from the selected stack’s `historical_run_url` output.
- TODO add other places/steps
- create a new git branch with the same name
- copy changes in Git hash 7f1dcda and b55e6c7 (but use more modern yamls as base), commit and push
- if commit fails due to pre-commit, review files and accept changes, retry
- go to Git Actions, and manually run Test and Deploy on the new branch (takes about 25 minutes)

If you are getting this error on test&deploy, then you should try to pulumi refresh and run the github action again.
`Error 409: Conflict for resource 'cerulean-cloud-test-cr-tipg': version '1690549980909798' was specified but current version is '1690554168522592'`

## Updating the trained model
If you are going to deploy a new scripted model, first save it as a tracing model using the function "save_icevision_model_state_dict_and_tracing" in the cerulean-ml repo.
Then, upload the experiment folder and contents to the GCP `ceruleanml` bucket.
Update the value of the Pulumi pamater `cerulean-cloud-images:weights_name` found in your local version of 
`cerulean-cloud/images/stack_config/Pulumi.STACK_NAME_OF_INTEREST.yaml` to match the experiment naming you just uploaded. 
--- You must then push these changes to the git repo. ---
Finally, do the following stsps:
1. Go to `https://github.com/SkyTruth/cerulean-cloud/actions` 
2. Then click "Test and Deploy"
3. Click on "Run Workflow" and choose either the local branch you are working on
4. Click "Run Workflow" to kick off the model upload

## Troubleshooting

If pulumi throws funky errors at deployment, you can run in your current stack:
```sh
pulumi refresh
```

If you need to completely restart your stack, these steps have been found to work:
'''sh
pulumi destroy
(use the GUI delete database)
pulumi refresh
pulumi state delete {URN of any sticky resources}
pulumi refresh
pulumi destroy
(If there is a lock on the stack, you can delete that lock in gs://cerulean-cloud-state/cerulean-cloud-images)
'''

If you get the following error, make sure you have docker running in your machine:
```sh
Exception: invoke of docker:index/getRegistryImage:getRegistryImage failed: invocation of docker:index/getRegistryImage:getRegistryImage returned an error: 1 error occurred:
        * Error pinging Docker server: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?
    error: an unhandled error occurred: Program exited with non-zero exit code: 1
```

The local Compose database uses PostgreSQL 18 with PostGIS and stores its data
in the `db18-data` volume. To run the database migrations locally:
1. Launch Docker on your machine
2. Run `docker compose up --build` in the folder where `alembic.ini` is
3. Run 'DB_URL=postgresql://user:password@localhost:5432/db alembic upgrade head' (or downgrade base) in the folder where the alembic.ini is (you may have to activate an environment and install dependencies, like tempdbenv)
4. To connect with pgAdmin, add a new server with these properties:
 - Name: local
 - Host name: localhost
 - Port: 5432
 - Username: user
 - Password: password

If you have a container from the old PostgreSQL 14 setup, run
`docker compose rm --stop --force db` before starting PostgreSQL 18. This
removes the container and keeps its old data volume.

## Human in the loop (HITL) workflows using SQL

In general the HITL process is as follows in all cases:

- Select a target slick id/s that is intended to be changed;
- Update the slick "active" field to False;
- Select all the "stable" values from the slick id/s;
- Save these values along with the changed values using `INSERT INTO` (when we have multiple slicks in the mix make sure to use aggregation functions);
- Ensure to set slick column to the original slick/slicks ids to keep the audit of changes across time.
- Ensure to set active column in the new slick/slicks to True.

You can then use the function `slick_history` with a given slick_id to inspect the changes that occurred in the slick.

All these examples I have been run in the test environment so you can inspect the results with the `slick_history` query there.

As a side note, ideally this process would be intermediated by the streamlit app that we had envisioned - these queries could all be encoded in a module that interacts with a frontend, to make it really use to run these common HITL changes to the slick table.
### Validate Slick Class (Include Confidence Level)
```sql
UPDATE slick SET active=False WHERE id=34913;
INSERT INTO slick (
  slick_timestamp,
	geometry,
	machine_confidence,
  human_confidence,
	active,
	validated,
	slick,
	notes,
	meta,
	orchestrator_run,
	slick_class
    )
SELECT
	slick_timestamp,
	geometry,
  machine_confidence,
	0.9,
	True,
	True,
	'{ 34913 }',
	notes,
	meta,
	orchestrator_run,
	slick_class
FROM slick WHERE id=34913
RETURNING id;
```
```sql
SELECT * FROM slick_history(34927)
```

### Change slick class
```sql
UPDATE slick SET active=False WHERE id=34927;
INSERT INTO slick (
  slick_timestamp,
	geometry,
	machine_confidence,
  human_confidence,
	active,
	validated,
	slick,
	notes,
	meta,
	orchestrator_run,
	slick_class
    )
SELECT
	slick_timestamp,
	geometry,
  machine_confidence,
	0.9,
	True,
	True,
	'{ 34927 }',
	notes,
	meta,
	orchestrator_run,
	3
FROM slick WHERE id=34927
RETURNING id;
```
```sql
SELECT * FROM slick_history(34930)
```

### Combine two slicks into one
```sql
UPDATE slick SET active=False WHERE id IN (34817, 34816);
INSERT INTO slick (
  slick_timestamp,
	geometry,
	machine_confidence,
  human_confidence,
	active,
	validated,
	slick,
	notes,
	meta,
	orchestrator_run,
	slick_class
    )
SELECT
	MAX(slick_timestamp),
	ST_Union(geometry::geometry),
  MIN(machine_confidence),
	0.9,
	True,
	True,
	'{ 34817, 34816 }',
	string_agg(notes, ','),
	jsonb_agg(meta),
	MAX(orchestrator_run),
	2
FROM slick WHERE id IN (34817, 34816)
RETURNING id;
```
```sql
SELECT * FROM slick_history(34931)
```

### Break one slick into two (or n slicks)
```sql
UPDATE slick SET active=False WHERE id IN (34817);
INSERT INTO slick (
  slick_timestamp,
	geometry,
	machine_confidence,
  human_confidence,
	active,
	validated,
	slick,
	notes,
	meta,
	orchestrator_run,
	slick_class
    )
SELECT
	slick_timestamp,
	ST_Multi(ST_Subdivide(geometry::geometry)),
  machine_confidence,
	0.9,
	True,
	True,
	'{ 34817 }',
	notes,
	meta,
	orchestrator_run,
	3
FROM slick WHERE id IN (34817)
RETURNING id; # Returns 3 records
```
```sql
SELECT * FROM slick_history(34933)
SELECT * FROM slick_history(34934)
SELECT * FROM slick_history(34935)
```

### Add note field to slick (e.g. record some action taken, or a reference ID from NOAA, ...)
```sql
UPDATE slick SET active=False WHERE id=34935;
INSERT INTO slick (
  slick_timestamp,
	geometry,
	machine_confidence,
  human_confidence,
	active,
	validated,
	slick,
	notes,
	meta,
	orchestrator_run,
	slick_class
    )
SELECT
	slick_timestamp,
	geometry,
  machine_confidence,
	0.9,
	True,
	True,
	'{ 34935 }',
	'This is a funny slick!',
	meta,
	orchestrator_run,
	slick_class
FROM slick WHERE id= 34935
RETURNING id;
```
```sql
SELECT * FROM slick_history(34936)
```
