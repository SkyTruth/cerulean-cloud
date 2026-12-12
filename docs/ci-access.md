# Google access for Test and Deploy

The Google trust policy lives outside the application stack. A cloud administrator
configures it from reviewed code. Changing the workflow alone cannot revoke older grants.

## Federation

Use the dedicated `cerulean-actions` pool with only the GitHub OIDC issuer. Map
`google.subject` to `assertion.sub` and `attribute.route` to the exact contents of
[ci-identity.cel](../scripts/ci-identity.cel). Require `attribute.route != 'deny'`.
Bind `roles/iam.workloadIdentityUser` on each account only to its
`principalSet://iam.googleapis.com/projects/734798842681/locations/global/workloadIdentityPools/cerulean-actions/attribute.route/ROUTE`.

| Route | Account | Trigger |
| --- | --- | --- |
| preview | cerulean-preview | PR to main. The workflow skips cloud jobs for forks. |
| test | cerulean-test-deploy | Manual dispatch on a branch in the test environment |
| release | git-cerulean-cloud | Main push in staging or protected tag push in prod20240903 |

Keep main protected, tag creation and updates restricted to release managers, and
release environments limited to their respective refs. The release rule relies on
GitHub tag protection. Keep snapshot identities and credentials outside these routes.

## Before enabling deployments

1. Verify a real PR with the preview identity. Grant Artifact Registry Reader on
   `cerulean-cloud-images-test-registry` only. Scope `storage.objects.list` to the
   state bucket and `storage.objects.get` to the configured weights object and the
   two stacks' `.pulumi/Pulumi.yaml` and `.pulumi/stacks/test.json` objects (root and
   `cerulean-cloud-images/`). State can contain sensitive TEST data. Checkpoint
   contents for other stacks, Secret Manager, SQL and writes must stay inaccessible.
2. After review, pause dispatches and save the existing IAM policies privately.
   Create `cerulean-test-build` with Logs Writer, Writer on the TEST image repository
   and read access only to [function build inputs](https://cloud.google.com/functions/docs/building)
   for TEST. Verify the source object prefixes before granting access.
3. From the reviewed commit, run the initial TEST refresh, preview and update as a
   trusted operator. Check the four build identities, the alerts runtime, individual
   secrets and queues, and the SQL instance condition. Confirm the old project-wide
   runtime grants are gone. ASA still needs the shared GFW credential. Keep access
   to TEST dispatch limited to trusted maintainers.
4. Apply the TEST grants below and verify a normal deployment. Check the actual
   Google principal, fresh image digests, function builds and staff TiPG smoke test.
   Reject any plan requiring project IAM writes, new infrastructure or access to
   another stage. Review those changes separately with a trusted operator.
5. Before merging, bind the release route, replace Owner with reviewed release-only
   permissions and revoke the legacy repository-wide federation binding. Account
   for any user-managed keys. Check that a PR and a branch dispatch cannot assume
   the release account. Old branches must sync with main. If checks fail, pause
   deployment and use the trusted operator path while correcting the scoped grants.

## TEST deployer scope

| Scope | Access |
| --- | --- |
| Pulumi | Same reads as preview. Allow object create, update and delete only for TEST checkpoints and their backups, locks and history in both stacks. Never allow writes to shared backend metadata. |
| TEST registry and function source buckets | Registry Writer and object access to the three TEST package buckets |
| TEST SQL instance | Cloud SQL Client with an [exact instance condition](https://cloud.google.com/sql/docs/postgres/iam-conditions) |
| TEST API and tiler keys | Read these two secret versions and their metadata |
| TEST functions | Get and update the four existing functions. Read operation status. Grant Service Account User only on the required TEST runtimes and builder. |
| TEST Run services | Pulumi includes the deployer in each service policy. Keep this grant service-specific. |
| Project | Project lookup, region lookup and operation status only. No IAM changes, service-account creation or token signing. |

Run drift refreshes as a trusted operator. SQL user and database reads cannot be
scoped by instance. Scheduler writes are also project-wide. Keep scheduler changes
in a trusted workflow when integrating isolated TEST. Update the cleanup workflow
to use a separately scoped main-only identity before enabling it.
