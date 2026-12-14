# Automate sanitization after a Cloud SQL restore into Cerulean STAGING

**Implementation brief · 14 December 2026 · Proposed**

> See the [operator runbook](staging-restore-runbook.md) for the implemented
> observation-only scope and unresolved gates. This proposal is not a procedure
> for a live restore. The checksum below identifies the original handoff SQL.

## Outcome

A maintainer authorizes one specific PROD backup for a STAGING refresh, takes STAGING offline, and restores the backup through Google Cloud Console. On successful restore, GCP automatically repairs the STAGING database identity, sanitizes application data, verifies the result, and restores the previous service state. If any step is ambiguous or fails, STAGING stays isolated and the operator gets a useful failure report.

The operator should never have to paste SQL, relay application rows through a laptop, or give a GitHub runner PROD database credentials. Ordinary STAGING disaster recovery must never trigger destructive sanitization.

## Start here

1. Start from current `SkyTruth/cerulean-cloud` main containing [#244](https://github.com/SkyTruth/cerulean-cloud/pull/244). The reference commit is `bf91e80142b0175b57b6d3a553ed34fda4b5fff4`. Follow the checkout’s `AGENTS.md` and relevant local skills.
2. Bring in [the companion SQL](../scripts/branch_db/sanitize_staging.sql). It was created after #244 and is absent from that commit. The handoff archive includes it at its repo-relative path. If the checkout already has a newer version, compare them first. Original SHA-256 is `29370e08eebbbcad560e713a92c0722fcebccea5d87cbc914e0a8b6c25ed90ea`.
3. Deliver code, infrastructure as code, automated tests and an operator runbook. Keep the feature disabled by default. Prove it with synthetic data on a disposable target. This brief gives no authority to restore an instance, change live IAM or credentials, execute live SQL, or open STAGING to traffic.
4. Leave TEST isolation, the existing #244 candidate path, and normal deployment behavior outside maintenance unchanged. No data bucket, new snapshot builder, scheduled full refresh, frontend routing change or general-purpose SQL runner.

**First checkpoint.** Write down the exact access barrier and how the first administrative connection will work after restore. Demonstrate both on disposable infrastructure when authorized. If either is unproven, implementation can proceed in observe-only mode. Report the missing proof before estimating a live rollout.

## First prove the two dependencies

**Isolation.** A completion event arrives after the database can accept connections. Prove that STAGING applications, direct users and external integrations cannot reach the raw restore throughout the maintenance window. Scaling services to zero alone is insufficient. Identify the actual network and IAM controls, privileged exceptions and client identities, including shared service accounts and UI pools. Verify denial from a representative ordinary client on a disposable restore. If this boundary cannot be enforced, stop before a real restore and propose a separately isolated target.

**Bootstrap.** [Cloud SQL restores the source databases and users](https://docs.cloud.google.com/sql/docs/postgres/backup-recovery/restore). The existing STAGING login may disappear. The expected restored database is `cerulean-cloud-prod20240903-database`, while the target database and application login must both end as `cerulean-cloud-staging-database`. Prove that a STAGING-only recovery identity can gain access without a PROD password, reconcile object ownership, and connect as the normal STAGING login. Validate the exact IAM permissions on a disposable instance, including a negative test against an unrelated test target. If a needed permission cannot be isolated from PROD, keep that step with a privileged operator and report the limitation. Don't grant project-wide Cloud SQL Admin.

Recheck restore eligibility before each real refresh. On 14 December both instances were PostgreSQL 18 in `europe-west1`, with PROD at 32 vCPUs / 48 GiB and STAGING at 4 vCPUs / 15 GiB. Google’s [existing-target requirements](https://docs.cloud.google.com/sql/docs/postgres/backup-recovery/restore) call for at least the source CPU and memory. Resolve sizing, cost, storage headroom and backup settings before proceeding. A previous successful restore doesn't prove current eligibility.

## Operator flow

1. **Arm one refresh.** Extend the reviewed-main, reviewer-protected `staging-refresh` workflow with a preflight action. Record the exact backup resource a maintainer verified belongs to PROD, target project and instance, authorized restore principal, window, original service state and a unique refresh ID. Require a confirmed recovery point and reviewer approval. Store this outside the restored instance. Expiration prevents new attempts and must never reopen access.
2. **Isolate.** Block new STAGING deployments and maintenance actions, suspend schedulers and intake, pause queues, drain workers and database clients, and enforce the access barrier above. Include public and staff TiPG, orchestrator, UI, tagged revisions and direct database access. Record which services were already paused. Verify containment before issuing a clear “safe to restore” result. A GitHub concurrency group ends with its job, so both deploy and maintenance workflows must consult the durable lock.
3. **Restore manually.** The operator selects the approved backup and existing STAGING target in Cloud Console. The automation cannot initiate a restore or modify PROD. Keep all subsequent steps automatic for this approved operation.
4. **Verify and reopen.** Only the matching, successfully sanitized restore may advance to smoke checks with restricted test access. Restore the recorded service state after all checks pass. Resume intake last. Preserve disabled outbound email, CRM and alerts. Report the outcome, elapsed time and operation ID.

## Event contract

Use a project Cloud Logging sink → dedicated Pub/Sub topic → regional Eventarc trigger → Workflows → one fixed Cloud Run Job. Google documents [routing audit logs to Pub/Sub](https://docs.cloud.google.com/logging/docs/export/pubsub) and [starting a Cloud Run Job from an event through Workflows](https://docs.cloud.google.com/workflows/docs/tutorials/execute-cloud-run-jobs-stored-events). The workflow coordinates delivery and job status. Only the job runs SQL. Scope the workflow identity to invoking this job. Use STAGING-only secrets and never grant the event publisher database access.

Render both placeholders from trusted Pulumi configuration for STAGING. The observed project was `cerulean-338116` and the region was `europe-west1`. The instance ID is the last component of the instance connection name. Use exact equality, including the generated instance suffix. Do not derive a connection string or a target from an event.

```text
log_id("cloudaudit.googleapis.com/activity")
resource.type="cloudsql_database"
resource.labels.database_id="${PROJECT_ID}:${STAGING_INSTANCE_ID}"
protoPayload.serviceName="cloudsql.googleapis.com"
protoPayload.methodName="cloudsql.instances.restoreBackup"
protoPayload.resourceName="projects/${PROJECT_ID}/instances/${STAGING_INSTANCE_ID}"
(operation.first=true OR operation.last=true)
```

**Verified event evidence.** On 20 November 2026, the STAGING restore produced a start at 07:05:55 UTC and a completion at 07:15:49 UTC. Both shared an `operation.id` equal to the Cloud SQL operation name. The start contained `protoPayload.request.body.backup` as a string. The completion had no request body. The operation response also lacked a source backup identifier. These observations verify the envelope, not the identity of that historical backup.

- Decode the Pub/Sub envelope, recheck the filter in code and join authenticated [start and completion records](https://docs.cloud.google.com/logging/docs/audit/understanding-audit-logs) by project, target and operation ID. Handle out-of-order events, duplicates and a single record carrying both flags. Only the sink may publish to the topic. Keep topic access restricted and retain the minimum required metadata. Do not log raw envelopes.
- Bind the start to the armed window, caller and exact approved [backup resource](https://docs.cloud.google.com/sql/docs/postgres/admin-api/rest/v1/instances/restoreBackup). Check the actual identifier format during rehearsal. A backup name need not contain “prod”. Reject missing or unsupported source formats. Never fall back to the latest backup.
- Require `operation.last=true` with no failure status. Independently fetch the [Cloud SQL operation](https://docs.cloud.google.com/sql/docs/postgres/admin-api/rest/v1/operations) in the fixed project. Require matching name, `targetProject`, `targetId`, `RESTORE_VOLUME`, `DONE`, no errors, and no newer or competing restore. Repeat the freshness check just before mutation and before release.
- Unarmed events, recovery restores, PITR, clone, imports and other targets never authorize SQL. Alert on unexpected STAGING restores. Missing evidence, timeout or mismatch during an armed run leaves access blocked.

## Execution and recovery

Keep one small, private control record per refresh outside Cloud SQL, plus a single active pointer per target. Reuse an appropriate existing control store or use a separate metadata-only Cloud Storage location with [generation preconditions](https://docs.cloud.google.com/storage/docs/request-preconditions). Restrict writes by identity. Never store credentials, row data, raw log entries or SQL dumps there.

```text
ISOLATING → ARMED → RESTORE_VERIFIED → BOOTSTRAPPING → SANITIZING
          → VALIDATING → REOPENING → COMPLETE
Failure after isolation → BLOCKED
```

Use conditional writes for each transition. Serialize restore authorization and release per instance. Keep the approval separate from worker-writable progress. Claim the operation before starting the worker. Deduplicate by project, instance and restore operation, including after completion. Pin one task, one worker and zero blind job retries. Reject stale claims and never accept arbitrary SQL, secret names, connection parameters or command overrides. Use finite timeouts, bounded readiness polling and an independent watchdog for a missing event or dead worker. [Workflow failure after dispatch doesn't automatically redeliver the event](https://docs.cloud.google.com/workflows/docs/trigger-workflow-eventarc).

| Phase | Required behavior |
| --- | --- |
| Bootstrap | Wait for the target instance to be ready. Connect only through the verified STAGING connector. Inventory restored databases, login roles, memberships, grants and owners. Detect the expected restored PROD database name or a previously reconciled STAGING database. Stop on collisions, unexpected databases, or ambiguous state. |
| Identity repair | Rehearse a target-only administrative bootstrap, for example resetting the restored target’s administrative login through the Cloud SQL API using a fresh temporary secret. From a maintenance connection, reconcile the restored database and application role to `cerulean-cloud-staging-database`. Disable or rotate copied logins and revoke inherited PROD access before release. Reconcile grants and credentials with Pulumi, Secret Manager and actual UI consumers. Never copy a PROD credential to the worker or change a PROD role. |
| Sanitize | Connect as the STAGING application login. Fail closed on the wrong instance, database, session user, current role or schema. Run the reviewed sanitizer in one transaction. Record a receipt keyed by the operation ID in the same transaction in a restricted, non-API schema. Include the sanitizer digest and database identity, with no user data. A preview or process exit code alone is insufficient evidence of success. |
| Verify | Reconnect and read the receipt. Run independent validation of data policy, grants, imagery and service access. Check the active database and execution identity again. Keep the application isolated until these checks pass. |
| Recover | If the worker dies after commit, use the receipt to resume validation only. Without a receipt, determine whether the transaction rolled back and recheck bootstrap state before an authorized retry. Never rerun the sanitizer after reopening. A second restore invalidates all old release decisions. |
| Release | Restore only captured settings. Verify normal access and keep outbound integrations disabled. On a partial reopen, reapply isolation and alert. Record completion before accepting another refresh. |

Keep operational recovery separate from the old candidate swap. A whole-instance restore overwrites the previous contents including candidate and retired databases. Recover from a separately verified recovery point. Keep restored raw data and backups restricted throughout. Document recovery if an approved operator must intervene, including how to re-arm a failed run without accepting stale events.

## Sanitizer contract

- Package one reviewed SQL source. Retain a safe, read-only manual preview. Replace the local boolean switch with a typed, explicit apply mechanism for the worker. Remove the fixed tile host in favor of the reviewed STAGING Pulumi output, validate the endpoint and keep keys out of URLs. Avoid fragile text substitution. Keep the database and login guards intact.
- The companion targets Alembic `9c73b5c1d2e4`. Reject unreviewed schema changes and unexpected sensitive columns. Document how a new schema is approved. If a migration is required, stay isolated and stop until the migration and sanitization order has been reviewed.
- Preserve real slicks, runs, geometry, source associations, classifications and verification outcomes. **Keep all original trigger types and logs unchanged**, including legacy and unlinked rows. The staff API can see these logs. Keep the public API restricted. Continue redacting inference logs.
- Keep only IDs and emails with the exact case-insensitive `@skytruth.org` suffix using the repository’s staff predicate. Apply the existing profile defaults and grant admin only to verified, unbanned staff. Remove sessions, accounts, tokens, verifications, subscriptions, filters, historical job metadata, private notes and escalations. Preserve staff reviews. Remove nonstaff reviews and clear nonstaff attribution on retained source verifications. Verify that staff can sign in again after account removal.
- Retain only public tags and unowned EEZ, IHO and MPA reference areas. Remove private links and unpublished translations. Clear translation authors and scrub unsafe resource URLs. Preserve source association activity when removing the private `exc` tag. Verify the specific EXC synchronization trigger is enabled afterwards. Never disable all triggers or foreign keys.
- Rebuild imagery URLs against STAGING and decode a real, nonblank tile. Verify public queries, staff-only access, known review history, expected grants and outbound suppression. Log aggregate counts, phase, timing, restore ID and failure category only. Suppress database error details that may contain row data.

## Repository map and delivery

| Area | Where to start |
| --- | --- |
| Infrastructure | `stack/__main__.py`, `stack/database.py`, `stack/cloud_run_tipg.py`, `stack/tipg_staff_access.py` and `images/`. Add an opt-in STAGING module. Use a pinned job image and separate trigger, coordinator and worker identities. Verify [Cloud SQL IAM conditions](https://docs.cloud.google.com/sql/docs/postgres/iam-conditions) for each permission. The runtime must have no PROD connection or mutation privileges. |
| Operators | `.github/workflows/database_maintenance.yml`, `.github/workflows/test_and_deploy.yml` and `README.md`. Reuse the protected environment. Keep a maintenance lock across GitHub runs, Console operations and worker execution. Cover the gap between checking the lock and actually deploying. |
| Worker | `scripts/branch_db/sanitize_staging.sql`, `sample.py`, `snapshot.py` and `deploy.py`. Reuse validation and tile helpers. Do not call `prepare`, `promote`, `discard` or `remove-retired` for this path. |
| Tests | Extend `test/test_cerulean_cloud/test_branch_database.py` and add focused orchestration tests with synthetic audit events and a fake Cloud SQL API. The SQL was previously rehearsed on two disposable schemas. Reproduce the tests in the repo. |

### Acceptance tests

1. A legitimate manual restore with matching approval, events and API state triggers one committed sanitization, passes validation and restores exactly the prior operating state. No operator SQL step.
2. Start only, late start, completion before start, absent backup, mismatched ID, failed restore, stale success, unarmed target, forged payload, recovery restore and parallel delivery never cause premature or duplicate writes. Verify missing-event alerts and release denial.
3. Wrong role, wrong database, unexpected schema and unexpected EXC trigger state all stop safely. Preview changes zero rows. A forced error late in sanitization rolls back earlier deletes and trigger changes. Test staff, banned and nonstaff cases, private AOIs, private EXC tags and retained trigger history on fresh and PROD-like schemas.
4. Prove normal clients are denied before raw data becomes available, even when an ordinary deploy is attempted or the worker fails. Exercise interruption during bootstrap, before commit, after commit, during smoke checks and halfway through release. No path opens on ambiguous state.
5. Demonstrate a disposable **whole-instance restore**, including restored roles, grants and login repair. Verify egress and access controls against independent synthetic instances. Provide sanitized test output, Pulumi previews showing no unintended TEST or PROD changes, and an operator checklist. Do not mark live rollout ready using mocks alone.

**Suggested order.** Prove isolation and bootstrap first. Then implement the SQL runner and its regression tests, connect the event and state handling, and rehearse the complete flow. Start in observe-only mode. Keep automatic writes and reopening disabled until the end-to-end rehearsal passes and a maintainer approves enabling them.
