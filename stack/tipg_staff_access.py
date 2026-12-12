"""Staff TiPG access: the published public-schema tables and who may invoke the service."""

STAFF_TABLES = (
    "slick",
    "hitl_slick",
    "slick_to_source",
    "slick_to_aoi",
    "source",
    "source_vessel",
    "source_infra",
    "source_dark",
    "orchestrator_run",
    "historical_run",
    "trigger",
)


def staff_invoker_members(readers, stack):
    """Readers plus the deploy account, which runs the smoke check."""
    public = {"allUsers", "allAuthenticatedUsers"} & set(readers)
    if public:
        raise ValueError(f"tipg-staff:readers must not include {sorted(public)}")
    deployer = "cerulean-test-deploy" if stack == "test" else "git-cerulean-cloud"
    return [
        *readers,
        f"serviceAccount:{deployer}@cerulean-338116.iam.gserviceaccount.com",
    ]
