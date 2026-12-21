"""Serialize first matches with exclusions and update versions in slick order."""

from alembic import op

revision = "f71ac44ea21c"
down_revision = "d924ccf6b031"
branch_labels = None
depends_on = None


def _match_guard(before_check: str) -> None:
    op.execute(f"""
        CREATE OR REPLACE FUNCTION public.apply_exc_state_to_slick_to_source()
        RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
            v_source_ext_id text;
            v_source_type bigint;
        BEGIN
            SELECT s.ext_id, s.type INTO v_source_ext_id, v_source_type
            FROM public.source s WHERE s.id = NEW.source;
            IF v_source_ext_id IS NULL THEN
                RETURN NEW;
            END IF;
            {before_check}
            IF public.source_has_exc_tag(v_source_ext_id, v_source_type) THEN
                NEW.active := FALSE;
            END IF;
            RETURN NEW;
        END;
        $$;
    """)


def upgrade() -> None:
    # A source and its first match can both be uncommitted. Coordinate on
    # the public source identity shared with the tag, even without a row ID.
    _match_guard("""
            -- ON CONFLICT also fires BEFORE INSERT for existing pairs. ASA
            -- already holds their parent, so never wait on the source there.
            IF (TG_OP = 'INSERT' OR NEW.source IS DISTINCT FROM OLD.source)
               AND NOT EXISTS (
                   SELECT 1 FROM public.slick_to_source
                   WHERE slick = NEW.slick AND source = NEW.source
               ) THEN
                PERFORM pg_advisory_xact_lock_shared(
                    hashtextextended(v_source_ext_id, v_source_type)
                );
            END IF;
    """)
    op.execute("""
        CREATE OR REPLACE FUNCTION public.sync_slick_to_source_active_for_source(
            p_source_ext_id text, p_source_type bigint
        )
        RETURNS void LANGUAGE plpgsql AS $$
        DECLARE
            v_should_be_active boolean;
            v_match_id bigint;
        BEGIN
            IF p_source_ext_id IS NULL OR p_source_type IS NULL THEN
                RETURN;
            END IF;

            -- Wait for first matches to commit before deciding which parents
            -- to lock. New pairs cannot appear while this source lock is held.
            PERFORM pg_advisory_xact_lock(
                hashtextextended(p_source_ext_id, p_source_type)
            );

            -- ASA locks a parent before touching its matches and version.
            -- NO KEY UPDATE permits the version foreign key's KEY SHARE.
            PERFORM 1 FROM public.slick parent
            JOIN public.slick_to_source link ON link.slick = parent.id
            JOIN public.source src ON src.id = link.source
            WHERE src.ext_id = p_source_ext_id AND src.type = p_source_type
            ORDER BY parent.id FOR NO KEY UPDATE OF parent;

            v_should_be_active := NOT public.source_has_exc_tag(
                p_source_ext_id, p_source_type
            );

            -- Each update touches detection_version. Match the order used
            -- by a processing-run update, irrespective of match insertion order.
            FOR v_match_id IN
                SELECT link.id FROM public.slick_to_source link
                JOIN public.source src ON src.id = link.source
                WHERE src.ext_id = p_source_ext_id AND src.type = p_source_type
                  AND link.active IS DISTINCT FROM v_should_be_active
                ORDER BY link.slick
            LOOP
                UPDATE public.slick_to_source SET active = v_should_be_active
                WHERE id = v_match_id;
            END LOOP;
        END;
        $$;
    """)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '3s'")
    _match_guard("")
    op.execute("""
        CREATE OR REPLACE FUNCTION public.sync_slick_to_source_active_for_source(
            p_source_ext_id text, p_source_type bigint
        )
        RETURNS void LANGUAGE plpgsql AS $$
        DECLARE
            v_should_be_active boolean;
        BEGIN
            IF p_source_ext_id IS NULL OR p_source_type IS NULL THEN
                RETURN;
            END IF;
            v_should_be_active := NOT public.source_has_exc_tag(
                p_source_ext_id, p_source_type
            );
            UPDATE public.slick_to_source sts
            SET active = v_should_be_active
            FROM public.source s
            WHERE s.ext_id = p_source_ext_id
              AND s.type = p_source_type
              AND sts.source = s.id
              AND sts.active IS DISTINCT FROM v_should_be_active;
        END;
        $$;
    """)
