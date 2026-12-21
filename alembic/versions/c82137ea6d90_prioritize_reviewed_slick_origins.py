"""Let decisive human reviews determine active slick eligibility."""

from alembic import op

revision = "c82137ea6d90"
down_revision = "b70f3c2d94e1"
branch_labels = None
depends_on = None


def _family(root: str) -> str:
    # A top-level WITH prevents PostgreSQL from flattening the view. Keep
    # recursion inside each membership test so selective joins can start at
    # the matching source or area and look up just those slicks by ID.
    return f"""review.cls IN (
                     WITH RECURSIVE family AS (
                         SELECT id FROM public.cls WHERE short_name = '{root}'
                         UNION
                         SELECT c.id FROM public.cls c JOIN family f ON c.supercls = f.id
                     )
                     SELECT id FROM family
                 )"""


def _replace_screen(*, honor_origin):
    # Keep the same shared decision for raw rows, curated rows and scene counts.
    # A review of the slick never changes which individual matches are public.
    origin_rules = ""
    if honor_origin:
        origin_rules = f"""
                 WHEN {_family("NATURAL")} THEN 'reviewed_natural'
                 WHEN {_family("ANTHRO")} THEN NULL"""

    op.execute(f"""
        CREATE OR REPLACE VIEW api_private.screened_detections AS
        SELECT s.id, s.orchestrator_run, s.active, s.slick_timestamp, s.geometry,
               s.create_time AS created_at, s.area AS area_m2, s.length AS length_m,
               s.perimeter AS perimeter_m, s.polsby_popper, s.fill_factor,
               s.aspect_ratio_factor, s.geometric_slick_potential,
               c.short_name AS classification, c.long_name AS classification_name,
               review.update_time AS reviewed_at, score.max_source_score, v.updated_at,
               CASE
                 WHEN NOT s.active THEN 'inactive'
                 WHEN {_family("NOT_OIL")} THEN 'reviewed_not_oil'{origin_rules}
                 WHEN review.cls IS NULL AND automatic.short_name = 'LAND' THEN 'land_mask'
                 WHEN review.cls IS NULL AND automatic.short_name = 'SEA_ICE' THEN 'sea_ice_mask'
                 WHEN score.max_source_score <= 0 THEN 'low_source_score'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential IS NULL
                     THEN 'missing_geometric_slick_potential'
                 WHEN score.max_source_score IS NULL AND s.geometric_slick_potential <= 0.8
                     THEN 'low_geometric_slick_potential'
               END AS curation_exclusion_reason
        FROM public.slick s
        LEFT JOIN public.cls automatic ON automatic.id = s.cls
        LEFT JOIN LATERAL (
            SELECT h.cls, h.update_time FROM public.hitl_slick h WHERE h.slick = s.id
            ORDER BY h.update_time DESC, h.id DESC LIMIT 1
        ) review ON true
        LEFT JOIN public.cls c ON c.id = review.cls
        LEFT JOIN LATERAL (
            SELECT a.collated_score AS max_source_score FROM public.slick_to_source a
            WHERE a.slick = s.id AND a.active AND a.hitl_verification IS NOT FALSE
              AND a.collated_score IS NOT NULL
            ORDER BY a.collated_score DESC LIMIT 1
        ) score ON true
        LEFT JOIN api_private.detection_version v ON v.slick_id = s.id;
    """)


def upgrade() -> None:
    _replace_screen(honor_origin=True)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    _replace_screen(honor_origin=False)
