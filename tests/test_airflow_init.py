"""scripts/airflow_init.py with a substituted Airflow CLI."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

PASSWORD = "init-test-password"


class FakeAirflow:
    """Mimics the CLI: `users create` exits 0 and keeps the user when it already exists."""

    def __init__(self, failing=None):
        self.failing = failing
        self.commands = []
        self.users = {}

    def run(self, command, check):
        assert command[0] == "airflow" and check is False
        self.commands.append(command[1:3])
        if command[1:3] == self.failing:
            return SimpleNamespace(returncode=1)
        if command[1:3] == ["users", "create"]:
            self.users.setdefault(command[command.index("--username") + 1],
                                  command[command.index("--role") + 1])
        return SimpleNamespace(returncode=0)


@pytest.fixture
def init(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "airflow_init.py"
    spec = importlib.util.spec_from_file_location("airflow_init", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("AIRFLOW_ADMIN_USER", "admin")
    monkeypatch.setenv("AIRFLOW_ADMIN_PASSWORD", PASSWORD)
    monkeypatch.setenv("AIRFLOW__LOGGING__BASE_LOG_FOLDER", str(tmp_path))
    return module


def use(init, monkeypatch, airflow):
    monkeypatch.setattr(init.subprocess, "run", airflow.run)
    monkeypatch.setattr(init, "is_admin", lambda name: airflow.users.get(name) == "Admin")


def output(capsys):
    captured = capsys.readouterr()
    assert PASSWORD not in captured.out + captured.err
    return captured


def test_first_and_repeated_initialisation(init, monkeypatch, capsys, tmp_path):
    airflow = FakeAirflow()
    use(init, monkeypatch, airflow)
    assert init.main() == 0
    assert init.main() == 0
    assert airflow.commands == [["db", "migrate"], ["db", "check-migrations"], ["users", "create"]] * 2
    assert airflow.users == {"admin": "Admin"}
    assert "admin user verified" in output(capsys).out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failing, step", [
    (["db", "migrate"], "database migration"),
    (["db", "check-migrations"], "migration check"),
    (["users", "create"], "admin user creation")])
def test_failed_step_stops_initialisation(init, monkeypatch, capsys, failing, step):
    airflow = FakeAirflow(failing)
    use(init, monkeypatch, airflow)
    assert init.main() == 1
    assert airflow.commands[-1] == failing
    assert f"ERROR: {step} failed with exit code 1" in output(capsys).err


def test_existing_user_without_admin_role_fails(init, monkeypatch, capsys):
    airflow = FakeAirflow()
    airflow.users["admin"] = "Viewer"
    use(init, monkeypatch, airflow)
    assert init.main() == 1
    assert "lacks the Admin role" in output(capsys).err


@pytest.mark.parametrize("variable", ["AIRFLOW_ADMIN_USER", "AIRFLOW_ADMIN_PASSWORD"])
def test_missing_credentials_fail_before_airflow(init, monkeypatch, capsys, variable):
    airflow = FakeAirflow()
    use(init, monkeypatch, airflow)
    monkeypatch.setenv(variable, "")
    assert init.main() == 1
    assert airflow.commands == []
    assert "must be non-empty" in output(capsys).err


def test_unwritable_log_folder_fails_before_airflow(init, monkeypatch, capsys, tmp_path):
    airflow = FakeAirflow()
    use(init, monkeypatch, airflow)
    folder = tmp_path / "logs"
    folder.mkdir(mode=0o555)
    monkeypatch.setenv("AIRFLOW__LOGGING__BASE_LOG_FOLDER", str(folder))
    assert init.main() == 1
    assert airflow.commands == []
    assert f"log folder {folder} is not writable" in output(capsys).err
