"""Expose the detection's last tracked write on slicks and their matches."""

from alembic import op

revision = "bc45a70eb891"
down_revision = "ca73c419f852"
branch_labels = None
depends_on = None


def _match_trigger(extra_columns: str) -> None:
    op.execute(f"""
        CREATE OR REPLACE TRIGGER api_detection_version AFTER INSERT OR DELETE OR UPDATE OF
            slick, source, active, collated_score, hitl_verification{extra_columns}
            ON public.slick_to_source
            FOR EACH ROW EXECUTE FUNCTION api_private.touch_detection();
    """)


def upgrade() -> None:
    _match_trigger(", rank, hitl_time, hitl_confidence, create_time, git_hash, git_tag")
    fields = op.get_context().script.get_revision(down_revision).module._CURATED_FIELDS
    op.execute(f"""
        -- The previous revision creates this table empty on initial rollout.
        CREATE INDEX idx_api_detection_updated ON api_private.detection_version (updated_at, slick_id);

        CREATE OR REPLACE VIEW api.curated_slicks AS
        SELECT {fields}, updated_at FROM api.raw_detections WHERE active AND is_curated;

        CREATE OR REPLACE VIEW api.source_associations AS
        SELECT a.id, a.slick_id, s.slick_timestamp, a.source_type, a.source_ext_id,
               a.source_rank, a.source_score, a.source_verified, a.source_reviewed_at,
               a.source_review_confidence, a.association_created_at,
               a.source_git_hash, a.source_git_tag, s.scene_id, s.geometry, s.area_m2,
               s.slick_confidence, s.classification, s.classification_name,
               s.reviewed_at, s.is_event_fragment, s.slick_url, s.updated_at
        FROM api_private.candidates a
        JOIN api.curated_slicks s ON s.id = a.slick_id;

        COMMENT ON COLUMN api.curated_slicks.updated_at IS
            'Latest tracked write to the detection, reviews, matches or processing. Null before tracking.';
        COMMENT ON COLUMN api.source_associations.updated_at IS
            'Shared with the parent detection and all its matches. Null before tracking.';
    """)


def downgrade() -> None:
    # PostgreSQL cannot remove a column with CREATE OR REPLACE VIEW.
    script = op.get_context().script
    fields = script.get_revision(down_revision).module._CURATED_FIELDS
    op.execute(f"""
        DROP VIEW api.source_catalog, api.source_associations, api.curated_slicks;
        CREATE VIEW api.curated_slicks AS
        SELECT {fields} FROM api.raw_detections WHERE active AND is_curated;
        DROP INDEX api_private.idx_api_detection_updated;
    """)
    script.get_revision("ae31b7c92f04").module._create_source_views()
    _match_trigger("")
