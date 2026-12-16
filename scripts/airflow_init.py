"""One-shot Airflow initialisation for airflow-init. Exits non-zero on any real error."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ADMIN_ROLE = "Admin"


class InitError(Exception):
    """Initialisation failed; the message never contains credentials."""


def airflow(step: str, *args: str) -> None:
    # Report only the step: the command line of `users create` contains the password.
    result = subprocess.run(["airflow", *args], check=False)
    if result.returncode != 0:
        raise InitError(f"{step} failed with exit code {result.returncode}")


def check_log_folder(folder: Path) -> None:
    try:
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".airflow-init-"):
            pass
    except OSError as exc:
        raise InitError(f"log folder {folder} is not writable by UID {os.getuid()}: "
                        f"{exc.strerror}") from None


def is_admin(username: str) -> bool:
    from airflow.providers.fab.auth_manager.cli_commands.utils import get_application_builder

    with get_application_builder() as appbuilder:
        user = appbuilder.sm.find_user(username=username)
        return bool(user and user.is_active and any(role.name == ADMIN_ROLE for role in user.roles))


def initialise(env: dict[str, str]) -> None:
    username = env.get("AIRFLOW_ADMIN_USER", "").strip()
    password = env.get("AIRFLOW_ADMIN_PASSWORD", "")
    if not username or not password:
        raise InitError("AIRFLOW_ADMIN_USER and AIRFLOW_ADMIN_PASSWORD must be non-empty")

    check_log_folder(Path(env.get("AIRFLOW__LOGGING__BASE_LOG_FOLDER", "/opt/airflow/logs")))
    airflow("database migration", "db", "migrate")
    airflow("migration check", "db", "check-migrations", "--migration-wait-timeout", "30")
    # An existing user is reported as "already exist" with exit code 0.
    airflow("admin user creation", "users", "create", "--username", username,
            "--password", password, "--role", ADMIN_ROLE, "--firstname", "Airflow",
            "--lastname", "Admin", "--email", "airflowadmin@example.com")
    if not is_admin(username):
        raise InitError(f"user {username!r} is missing, inactive or lacks the {ADMIN_ROLE} role")


def main() -> int:
    try:
        initialise(dict(os.environ))
    except InitError as exc:
        print(f"airflow-init: ERROR: {exc}", file=sys.stderr)
        return 1
    print("airflow-init: database migrated, admin user verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
