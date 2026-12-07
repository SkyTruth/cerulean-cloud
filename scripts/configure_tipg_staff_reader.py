"""Reconcile the dedicated staff reader in one database transaction after migrations."""

import os
import sys
from contextlib import closing

import psycopg2
from psycopg2 import sql
from psycopg2.extensions import encrypt_password

from stack.tipg_staff_access import READER, STAFF_TABLES


def configure_reader(connection, password):
    if not password.strip():
        raise ValueError("Empty staff database password")

    role = sql.Identifier(READER)
    with connection, connection.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (READER,))
        cur.execute(
            """SELECT rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication
                      OR rolbypassrls OR EXISTS (
                          SELECT FROM pg_auth_members WHERE member = r.oid
                      )
               FROM pg_roles r WHERE rolname = %s""",
            (READER,),
        )
        existing = cur.fetchone()
        if existing is None:
            cur.execute(sql.SQL("CREATE ROLE {} LOGIN").format(role))
        elif existing[0]:
            raise ValueError("Staff reader has elevated attributes or role memberships")

        # Only the SCRAM verifier goes into the role DDL.
        verifier = encrypt_password(password, READER, connection, "scram-sha-256")
        cur.execute(
            sql.SQL("ALTER ROLE {} LOGIN PASSWORD %s").format(role), (verifier,)
        )
        cur.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        cur.execute(
            "SELECT has_schema_privilege(%s, 'public', 'CREATE') "
            "OR has_database_privilege(%s, current_database(), 'CREATE')",
            (READER, READER),
        )
        if cur.fetchone()[0]:
            raise ValueError("Staff reader can create persistent database objects")

        # Remove obsolete direct grants before applying the current table list.
        cur.execute(
            """SELECT DISTINCT table_name FROM information_schema.table_privileges
               WHERE table_schema = 'public' AND grantee = %s""",
            (READER,),
        )
        for (name,) in cur.fetchall():
            cur.execute(
                sql.SQL("REVOKE ALL ON {} FROM {}").format(
                    sql.Identifier("public", name), role
                )
            )
        tables = sql.SQL(", ").join(sql.Identifier("public", t) for t in STAFF_TABLES)
        cur.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(tables, role))

        # PUBLIC privileges and column grants can survive table-level REVOKE.
        # PostGIS owns its own metadata relations, which TiPG uses for discovery.
        cur.execute(
            """SELECT c.relname FROM pg_class c
               WHERE c.relnamespace = 'public'::regnamespace
                 AND c.relkind IN ('r','p','v','m','f')
                 AND NOT EXISTS (
                     SELECT FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                       AND d.objid = c.oid AND d.deptype = 'e'
                 )
                 AND (has_any_column_privilege(%s, c.oid, 'SELECT') <> (c.relname = ANY(%s))
                      OR has_any_column_privilege(%s, c.oid, 'INSERT, UPDATE, REFERENCES')
                      OR has_table_privilege(%s, c.oid, 'DELETE, TRUNCATE, TRIGGER'))""",
            (READER, list(STAFF_TABLES), READER, READER),
        )
        unexpected = [name for (name,) in cur.fetchall()]
        if unexpected:
            raise ValueError(f"Unexpected staff reader permissions on {unexpected}")


if __name__ == "__main__":
    with closing(psycopg2.connect(os.environ["DB_URL"])) as connection:
        configure_reader(connection, sys.stdin.read())
