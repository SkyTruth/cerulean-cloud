# STAGING whole-instance restore rehearsal

**NO-GO for a real restore.** Only observation is deployable, and that is off by
default. An observation lock prevents the two repository workflows from making
changes. It does **not** isolate Cloud SQL. No result from this release authorizes
a restore, data changes, credentials, or reopening. Keep using the separate
[candidate procedure](../README.md#staging-refresh) for ordinary refreshes.
See the [original brief](staging-restore-sanitization.md) for the proposed end state.

## First checkpoint

**Barrier to prove before restoring anything.** Require Cloud SQL
[connector enforcement](https://docs.cloud.google.com/sql/docs/postgres/connect-connectors#enforce)
on the exact target to reject direct public and private IP connections. Remove
authorized networks, isolate VPC paths and restrict effective
`cloudsql.instances.connect` and login access to the recovery connector alone.
Check inherited IAM, groups, impersonation, cached certificates, existing sessions
and break-glass administrators. A new conditional allow does not cancel a broader
grant. Deny changes to this boundary during the window. Drain existing clients,
wait out cached access and test denial with a valid ordinary password and an
already-running proxy across restart and restore. Retest each path before any
release. No such barrier is provisioned or demonstrated here.

* Public and staff TiPG share `staging-cr-tipg`. Both, `staging-cr-orch` and
  `staging-cr-infer` have project Cloud SQL Client bindings in this checkout.
  Include tagged revisions, minimum instances and background pools.
* Scene relevancy and historical runs share `staging-cf-sr`. They and
  `staging-cf-asa` use private IP through the default VPC. Stop SNS intake,
  historical requests, both ASA schedules and alert schedules. Pause scene,
  historical and ASA queues. Drain in-flight work before disconnecting clients.
* Inventory UI identities and pools in the other deployment, deploy and
  maintenance identities, SQL Studio, humans, external integrations and any
  other effective readers. Freeze out-of-repo deploys too. Record exact revisions,
  routes, IAM policies, service settings and previously paused resources privately.
  Scaling to zero or relying on missing STAGING credentials cannot protect a raw copy.

**First login.** [Cloud SQL IAM Conditions](https://docs.cloud.google.com/sql/docs/postgres/iam-conditions#limitations)
cannot scope `cloudsql.users.update` or database management permissions to one
instance. Never give these to automation in the shared project. After a separately
authorized synthetic restore, a privileged operator would reset only the target
`postgres` login to a fresh one-use secret, verify the full connection name, and
use an isolated connector to the `postgres` maintenance database. No PROD password.
Inventory roles, grants, memberships, other databases and object ownership before
repair. Prove the operator can rename the source owner and database, invalidate
copied credentials and reconnect with the STAGING secret. Reconcile Pulumi, Secret
Manager and UI consumers and rotate the temporary password away. Cloud SQL's
managed administrative role is **not** a local PostgreSQL superuser. Test its actual
rights and denial against an unrelated synthetic instance. This remains unproven.
If any path cannot be contained, restore only to a new isolated project and network
with no production trust or ordinary clients. Do not weaken permissions to proceed.

**Eligibility.** The checked-in tiers are 32 vCPU / 48 GiB for PROD and 4 vCPU /
15 GiB for STAGING. This fails the [existing-target sizing requirement](https://docs.cloud.google.com/sql/docs/postgres/backup-recovery/restore).
Recheck live sizes, PostgreSQL major version, region, backup settings, encryption,
storage and WAL headroom, replicas, quota and cost with an authorized operator.
Verify a separate restricted recovery point and its recovery procedure. Restoring
the instance destroys candidate and retired databases too.

## Reproduce the local rehearsal

Use the [checkout test environment](../.claude/skills/cerulean-cloud-test-env/SKILL.md)
with PostgreSQL 18 server and client tools on PATH, including `pg_basebackup`,
and PostGIS. From the repository root in that environment run

```sh
python -m pytest -q test/test_cerulean_cloud/test_branch_database.py \
  test/test_cerulean_cloud/test_staging_restore.py \
  test/test_stack/test_restore_infrastructure.py test/test_stack/test_cloud_run_tipg.py
```

The test constructs a synthetic source using Alembic, physically backs up the
cluster and starts a second PostgreSQL server in a private directory. Before
startup it disables TCP and installs a local access list denying ordinary users.
Only the test administrator and the repaired SCRAM login can connect. It verifies
the source remains intact, role and database renames preserve ownership, the old
reader loses login and access, and normal app credentials work. This tests local
PostgreSQL semantics. It cannot establish Cloud SQL IAM or restore behavior.

The [reviewed SQL](../scripts/branch_db/sanitize_staging.sql) alone previews
aggregate counts in a fresh session. For a disposable manual preview use
`BEGIN READ ONLY`, include the file and `ROLLBACK`. Never edit a switch or paste
it into a live session. Only the [local rehearsal](../scripts/branch_db/restore_rehearsal.py)
creates the typed request on a socket-only test cluster. It binds the validated
tile endpoint and records the operation, SQL SHA-256, database OID, database and
login in the same transaction. A second application fails if the private schema
exists. Reconnect to check the receipt, roles, policy and imagery. The real tile
decoder runs against synthetic PNG data. A new provider binding and session are
tested at the database level. HTTP sign-in, delivery suppression and service state
are simulated. The observer image contains neither the SQL nor this worker.

The approved revision is `9c73b5c1d2e4`. The SQL compares public table columns
with the reviewed inventory. Only `source_natural` and the empty, one-column
backfill fixture may be absent. A populated or differently shaped backfill table
requires review. Do not migrate implicitly. Hold isolation and compare the
actual DDL, defaults, executable objects, privileges and every sensitive column
against Alembic. Review and update the inventory, sanitizer, independent checks
and both test fixtures together. Approve the migration order and new digest
before another rehearsal. No application migration, generated ORM, translation
seed or TiPG allowlist change is needed for the private receipt. Original trigger
logs, including legacy and unlinked records, remain visible to staff. Check that
the public catalog excludes them and never exposes the receipt.

### Local verification record, 14 December 2026

The command above ran with PostgreSQL 18.6 and PostGIS 3.6.4. Sanitized results
for this revision follow.

```text
77 passed, 10 warnings in 36.13s
Fresh and PROD-like fixtures    1,101 runs retained in each
Physical restore               copied owner and reader denied before bootstrap
Forced late SQL failure        earlier deletes rolled back, EXC enabled, no receipt
Interruption after commit      receipt validated without a second application
Sanitizer SHA-256              765d625e50c5c58795661444de620a25502d5d0a08c65b49c9703bf8368f0471
```

Pulumi CLI previews of this module alone used a temporary file backend, synthetic
configuration and no refresh. With observation requested, the TEST and
`prod20240903` previews each listed only the empty Pulumi stack. STAGING
listed the stack and 33 GCP resources. The separate resource-graph test also
checks that disabled STAGING adds nothing. These checks do not measure drift
in deployed stacks. The Linux/amd64 observer built locally and exited with a
redacted failure category when run read-only without configuration or network.

## Provisioning checklist for an authorized observation trial

1. Use a disposable project with independent synthetic source and target instances.
   Review costs and enable the required APIs. Build with `scripts/staging_restore`
   as Docker context, review the image and pin its Artifact Registry digest.
   Only the `staging` stack reads Pulumi namespace `staging-restore`. Leave
   `observe` unset for normal deployments. A trial needs `observe=true`, `image`
   of the form `REGION-docker.pkg.dev/PROJECT/REPOSITORY/staging-restore@sha256:DIGEST`,
   an existing `notification-channel` resource, and three distinct service account
   emails under `preflight-account`, `maintenance-account` and `deploy-account`.
   The latter two must match the existing GitHub identities. Review the Pulumi
   preview before any authorized deployment. No runtime principal needs a DB
   secret, connector, project Admin, restoration or service-control privilege.
2. Check effective permissions including inherited bindings. Enforce a single
   publisher on the dedicated topic, the Logging sink writer. A topic binding
   cannot revoke broader project grants. Keep the [workflow dispatch tag](https://docs.cloud.google.com/workflows/docs/create-manage-tags)
   exclusive to this workflow. Prove the trigger can start only this workflow
   and the coordinator can invoke and poll only this job without overrides.
   Prove [operation get and instance-filtered list](https://docs.cloud.google.com/sql/docs/postgres/iam-permissions)
   under the exact instance condition, with unrelated target access denied.
   If either API requires broader permissions, stop. Test alerts, lost events,
   API denial, timeouts and failed scheduler dispatch. Restrict Pub/Sub and
   Workflows execution history because the event argument contains audit data.
3. Require reviewers and main-only deployment protection on `staging-refresh`.
   Bind the separate preflight identity via WIF to this repository, workflow,
   environment and reviewed main. Set `STAGING_RESTORE_PREFLIGHT_ACCOUNT` in
   that environment. Verify `STAGING_REFRESH_INSTANCE` against the full Pulumi
   connection output. Set repository variable `STAGING_RESTORE_BUCKET` once to
   the exported `staging_restore_bucket` name, without a URI prefix. Check for
   conflicting environment overrides, test both workflow guards and freeze
   variable edits. An unset variable skips the guard for unconfigured stacks.
   Drain old runs and prohibit reruns of old code. The only lock creator must be
   preflight, in the same `staging` concurrency group as both guard readers.
   That group covers the interval from lock check through the last mutation.
   The durable lock survives the run. It cannot prevent manual or UI-repo changes.
4. In **Database maintenance** on reviewed main select **preflight** only for a
   planned observation. Independently verify backup provenance and recovery.
   Supply distinct exact source and recovery resources in the documented
   [backup format](https://docs.cloud.google.com/sql/docs/postgres/admin-api/rest/v1/instances/restoreBackup),
   `projects/PROJECT/backups/UID`, the authorized Console email, confirmation
   and an inventory like the following. Replace every boolean with the observed
   enabled state. Keep detailed settings in the restricted operator record.

```json
{
  "tipg": true, "staff": true, "orchestrator": true, "ui": true,
  "tagged": false, "pools": true, "intake": true, "historical": true,
  "scene_queue": true, "historical_queue": false, "asa_queue": true,
  "asa_scheduler": true, "backlog_scheduler": true,
  "alert_scheduler": false, "batch_alert_scheduler": false
}
```

**Stop here.** Preflight starts a two-hour observation window and a persistent
lock. It does not verify
isolation, pause services, grant access or start a restore. Never use a recovery
restore, PITR, clone or import as an observation authorization.

## Observation, failure and recovery

The project sink filters both audit records for the full generated instance ID.
Eventarc wakes Workflows, which waits for one fixed job. A separate pull
subscription on that topic lets the job consume [the original messages](https://docs.cloud.google.com/logging/docs/export/pubsub)
without command overrides. A five-minute Scheduler invocation also checks the
deadline and drains messages if [dispatch fails](https://docs.cloud.google.com/workflows/docs/trigger-workflow-eventarc).
The job acknowledges only after processing. Inspect the private control objects
and aggregate Cloud Run logs. Never export raw rows, secrets or audit messages.

* `active` identifies the refresh. `approvals/ID` is immutable to the observer.
  `progress/ID` joins evidence in either order. `claims/OPERATION` is create-only
  for deduplication. Writes use [generation preconditions](https://docs.cloud.google.com/storage/docs/request-preconditions).
* `OBSERVING` means evidence is incomplete. `OBSERVED` means the two audit flags,
  exact backup, principal, window and Cloud SQL operation history matched. Even
  this outcome cannot start SQL or release traffic. The job never removes the lock.
* `BLOCKED`, `FAILED` or `UNARMED` requires investigation. Check the operation ID,
  timing, job status, scheduler, delivery backlog and error category privately.
  An unexpected restore is an incident. Immediately contain every access path,
  review access logs and credentials, restrict backups and verify the independent
  recovery point. A second restore invalidates previous evidence. Do not use
  candidate promotion, discard, retired copies or the candidate rollback procedure.
* Expiry never unlocks. After a no-change trial or verified independent recovery,
  an authorized operator must confirm the current instance, active ID, final
  service state, absence of running operations and delayed deliveries, and record
  the outcome. Delete only that exact generation of `active` under separate
  approval. Retain historical claims and approvals. A new reviewed dispatch uses
  a new refresh ID and window. Never edit progress to bypass a failure.
* In the local rehearsal an interruption after commit permits validation only
  with the matching receipt. Missing or inconsistent receipt, ambiguous identity,
  changed digest or competing operation means stop. Confirm rollback, recheck
  bootstrap and obtain a new authorization before retry. Reapply isolation on
  partial release. Never automatically retry DML.

## Evidence required before revisiting automatic execution

- [ ] Prove the network, IAM, sizing and operator bootstrap gates above on a
  whole-instance Cloud SQL restore. Verify source and unrelated instances remain
  unchanged. Confirm actual audit source format, caller, operation IDs, grants,
  owners and all allowed egress. Verify denied paths even with working credentials.
- [ ] Implement and rehearse live capture, isolation, readiness polling and
  recovery under a durable claim. Prove deploy denial throughout. Test worker
  death before and after commit and independent re-isolation during release.
- [ ] With restricted access verify real nonblank STAGING imagery, staff sign-in
  after account removal, known reviews, public queries, staff-only history,
  outbound email, CRM and alert suppression. Restore only captured settings,
  leave previously paused resources paused and resume intake last.
- [ ] Obtain maintainer approval for a separate write-capable implementation.
  No configuration flag here enables live writes or reopening.
