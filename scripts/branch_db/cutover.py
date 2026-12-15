"""Switch the stable TEST database from a maintenance connection to postgres."""

import re
import subprocess
import time
from dataclasses import dataclass

from psycopg import connect, sql

from stack.branch_database import BACKUP, BRANCH_NAME, LIVE, NEXT, ROUTE
from . import snapshot

LEGACY = "cerulean-branch-v1"
MARKER = "cerulean-test-v2"
RETIRED = "ceru_retired_"


@dataclass(frozen=True)
class Database:
    name: str
    online: bool
    comment: str

    def deployment(self, states):
        match = re.fullmatch(
            rf"{MARKER}:({states}):({ROUTE.pattern}):([a-zA-Z0-9_]{{1,32}})",
            self.comment,
        )
        if not match:
            raise ValueError(f"Unexpected TEST database marker on {self.name}")
        return match.groups()


def inventory(conn):
    rows = conn.execute("""
        SELECT datname, datallowconn, shobj_description(oid, 'pg_database'),
               datdba = current_user::regrole
        FROM pg_database WHERE NOT datistemplate
    """)
    result = {}
    for name, online, comment, owned in rows:
        if not owned:
            if name in (LIVE, NEXT, BACKUP):
                raise ValueError(f"Unexpected owner of {name}")
            continue
        result[name] = Database(name, online, comment or "")
    return result


def mark(conn, name, label):
    conn.execute(
        sql.SQL("COMMENT ON DATABASE {} IS {}").format(sql.Identifier(name), label)
    )


def discard_candidate(conn, *, expired_only=False):
    candidate = inventory(conn).get(NEXT)
    if not candidate:
        return
    match = re.fullmatch(
        rf"{MARKER}:preparing:({ROUTE.pattern}):([0-9]+)", candidate.comment
    )
    if not match:
        candidate.deployment("ready")
        if candidate.online:
            raise ValueError("Unexpected online TEST candidate")
    if expired_only and (not match or int(match[2]) > time.time() - 6 * 3600):
        return
    conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(NEXT)))


def cleanup(conn, serving):
    """Only a verified rollout releases superseded backups. Never expire LAST."""
    databases = inventory(conn)
    live = databases.get(LIVE)
    verified = live and live.online and live.comment.startswith(f"{MARKER}:live:")
    if verified:
        live.deployment("live")
    for name, db in databases.items():
        if name == serving:
            continue
        if verified and name.startswith(RETIRED) and not db.online:
            _, route, _ = db.deployment("retired")
            if name == RETIRED + route:
                conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        elif BRANCH_NAME.fullmatch(name):
            # Copies retired by the old workflow may still have draining clients.
            match = re.fullmatch(rf"{LEGACY}:(preparing|retired):([0-9]+)", db.comment)
            if match and (
                match[1] == "retired" or int(match[2]) < time.time() - 6 * 3600
            ):
                if not conn.execute(
                    "SELECT FROM pg_stat_activity WHERE datname=%s", (name,)
                ).fetchall():
                    conn.execute(
                        sql.SQL("DROP DATABASE {}").format(sql.Identifier(name))
                    )


def current(conn, login, serving):
    databases = inventory(conn)
    active = databases.get(LIVE)
    backup = databases.get(BACKUP)
    if backup:
        backup.deployment("backup")
        if backup.online:
            raise ValueError("Expected an offline TEST backup")
    if active:
        state, route, head = active.deployment("live|pending|restoring")
        # After a partial rollout Pulumi might still point at the first numbered DB.
        if not active.online or not backup or (state == "live" and serving != LIVE):
            raise ValueError("Inconsistent TEST routing or missing backup")
    else:
        # Adopt exactly the numbered database selected by the previous workflow.
        active = databases.get(serving)
        if not (
            BRANCH_NAME.fullmatch(serving)
            and active
            and active.online
            and re.fullmatch(rf"{LEGACY}:protected:[0-9]+", active.comment)
            and not backup
        ):
            raise ValueError("Expected a protected, deployed TEST database")
        state, route = "live", serving.removeprefix("ceru_test_")
        with connect(**dict(login, dbname=serving)) as db:
            head = snapshot.revision(db.cursor())
    return active, state, route, head, backup


def rename(conn, source, target):
    conn.execute(
        sql.SQL("ALTER DATABASE {} RENAME TO {}").format(
            sql.Identifier(source), sql.Identifier(target)
        )
    )


def retire(conn, name, route, head):
    target = RETIRED + route
    rename(conn, name, target)
    mark(conn, target, f"{MARKER}:retired:{route}:{head}")


def switch(conn, branch, login, serving, route, head, rollback=""):
    """All renames, connection flags and generation changes commit together."""
    active, state, previous, old_head, backup = current(conn, login, serving)
    if not ROUTE.fullmatch(route) or route == previous:
        raise ValueError("Expected a fresh TEST deployment ID")
    if rollback:
        if not backup or backup.deployment("backup")[1:] != (rollback, head):
            raise ValueError(
                "Rollback requires the exact backup ID and matching Alembic head"
            )
    else:
        candidate = inventory(conn)[NEXT]
        if candidate.online or candidate.deployment("ready")[1:] != (route, head):
            raise ValueError("Expected a validated offline TEST candidate")
    if backup and route == backup.deployment("backup")[1]:
        raise ValueError("Cannot reuse a TEST deployment ID")

    with conn.transaction():
        conn.execute("SET LOCAL lock_timeout = '10s'")
        conn.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(
                sql.Identifier(active.name)
            )
        )
        # Terminate only our own clients. The restricted login may signal its
        # own sessions without granting the deployer pg_signal_backend.
        for user in (branch, conn):
            user.execute(
                """
                SELECT pg_terminate_backend(pid, 5000)
                FROM pg_stat_activity
                WHERE datname=%s AND usename=current_user AND pid<>pg_backend_pid()
            """,
                (active.name,),
            )
        if rollback:
            rename(conn, BACKUP, NEXT)
        elif backup and state != "pending":
            retire(conn, BACKUP, *backup.deployment("backup")[1:])

        if state == "pending" and not rollback:
            # A retry must not overwrite the last working DB with a failed rollout.
            retire(conn, active.name, previous, old_head)
        else:
            rename(conn, active.name, BACKUP)
            mark(conn, BACKUP, f"{MARKER}:backup:{previous}:{old_head}")

        rename(conn, NEXT, LIVE)
        conn.execute(
            sql.SQL("ALTER DATABASE {} SET cerulean.test_route TO {}").format(
                sql.Identifier(LIVE), route
            )
        )
        # During a rollback the promoted data was already a known-good copy.
        # A failed service rollout must keep it as the next deploy's backup.
        phase = "restoring" if rollback else "pending"
        mark(conn, LIVE, f"{MARKER}:{phase}:{route}:{head}")
        conn.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(
                sql.Identifier(LIVE)
            )
        )


def scale_ui(scaling):
    subprocess.run(
        [
            "gcloud",
            "run",
            "services",
            "update",
            "cerulean-ui-test",
            "--project=cerulean-338116",
            "--region=us-east4",
            "--quiet",
            f"--scaling={scaling}",
            "--format=none",
        ],
        check=True,
    )


def finish(conn, route):
    databases = inventory(conn)
    live, backup = databases[LIVE], databases[BACKUP]
    _, deployed, head = live.deployment("pending|restoring")
    _, previous, revision = backup.deployment("backup")
    if deployed != route or not live.online or backup.online:
        raise ValueError("Unexpected TEST deployment or backup")
    mark(conn, LIVE, f"{MARKER}:live:{route}:{head}")
    print(
        f"TEST deployment {route} verified. Rollback ID: {previous} (Alembic {revision})."
    )
    cleanup(conn, LIVE)
