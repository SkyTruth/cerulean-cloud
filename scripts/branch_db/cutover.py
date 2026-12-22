"""Switch the stable TEST database from a maintenance connection to postgres."""

import re
import subprocess
import time
from dataclasses import dataclass

from psycopg import connect, sql

from cerulean_cloud.db_route import MARKER
from stack.branch_database import BRANCH_NAME, LIVE, NEXT, ROUTE
from . import snapshot

LEGACY = "cerulean-branch-v1"
LEGACY_BACKUP = LIVE + "-last-deploy"
RETIRED = "ceru_retired_"
DRAINING = "draining:"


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
            if name in (LIVE, NEXT, LEGACY_BACKUP):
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
    """Drop displaced databases only after the new deployment passes its checks."""
    databases = inventory(conn)
    live = databases.get(LIVE)
    verified = (
        serving == LIVE
        and live
        and live.online
        and live.comment.startswith(f"{MARKER}:live:")
    )
    if verified:
        live.deployment("live")
    for name, db in databases.items():
        if name == serving:
            continue
        if verified and name == LEGACY_BACKUP and not db.online:
            # Older deployments left one offline copy under a fixed name.
            db.deployment("backup")
            conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        elif verified and name.startswith(RETIRED) and not db.online:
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


def set_draining(conn, active, *, draining):
    """Commit the connection gate and its recovery marker together."""
    with conn.transaction():
        conn.execute("SET LOCAL lock_timeout = '10s'")
        conn.execute(
            sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS {}").format(
                sql.Identifier(active.name), not draining
            )
        )
        mark(conn, active.name, (DRAINING if draining else "") + active.comment)


def current(conn, login, serving):
    """Recover interrupted drains under the deploy lock after validating routing."""
    databases = inventory(conn)
    db = databases.get(LIVE) or databases.get(serving)
    draining = db and not db.online and db.comment.startswith(DRAINING)
    if draining:
        databases[db.name] = Database(db.name, True, db.comment.removeprefix(DRAINING))
    active = databases.get(LIVE)
    if active:
        # An interrupted deployment from the previous workflow may say "restoring".
        state, route, head = active.deployment("live|pending|restoring")
        # After a partial rollout Pulumi might still point at the first numbered DB.
        if not active.online or (state == "live" and serving != LIVE):
            raise ValueError("Inconsistent TEST routing")
    else:
        # Adopt exactly the numbered database selected by the previous workflow.
        active = databases.get(serving)
        if not (
            BRANCH_NAME.fullmatch(serving)
            and active
            and active.online
            and re.fullmatch(rf"{LEGACY}:protected:[0-9]+", active.comment)
        ):
            raise ValueError("Expected a protected, deployed TEST database")
        state, route = "live", serving.removeprefix("ceru_test_")
    if draining:
        set_draining(conn, active, draining=False)
    if active.name != LIVE:
        with connect(**dict(login, dbname=serving)) as db:
            head = snapshot.revision(db.cursor())
    return active, state, route, head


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


def switch(conn, branch, login, serving, route, head):
    """Block reconnects, then atomically swap names and deployment markers."""
    active, _, previous, old_head = current(conn, login, serving)
    if not ROUTE.fullmatch(route) or route == previous:
        raise ValueError("Expected a fresh TEST deployment ID")
    candidate = inventory(conn)[NEXT]
    if candidate.online or candidate.deployment("ready")[1:] != (route, head):
        raise ValueError("Expected a validated offline TEST candidate")

    # Pools can replace a terminated backend before RENAME. They must see
    # ALLOW_CONNECTIONS false before we disconnect the first session.
    set_draining(conn, active, draining=True)
    with conn.transaction():
        conn.execute("SET LOCAL lock_timeout = '10s'")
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
        retire(conn, active.name, previous, old_head)
        rename(conn, NEXT, LIVE)
        mark(conn, LIVE, f"{MARKER}:pending:{route}:{head}")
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
    live = inventory(conn)[LIVE]
    _, deployed, head = live.deployment("pending")
    if deployed != route or not live.online:
        raise ValueError("Unexpected TEST deployment")
    mark(conn, LIVE, f"{MARKER}:live:{route}:{head}")
    print(f"TEST deployment {route} verified.")
    cleanup(conn, LIVE)
