import plistlib
import subprocess
import sys
from pathlib import Path

RENDER = Path(__file__).resolve().parents[1] / "scripts" / "render_launchd.py"


def render(project: str, endpoint: str) -> dict:
    out = subprocess.run([sys.executable, str(RENDER), project, endpoint], capture_output=True, check=True).stdout
    return plistlib.loads(out)


def test_rendered_plist_escapes_the_project_path_and_uses_the_endpoint_port():
    project = "/srv/R&D <bridge>"
    plist = render(project, "http://127.0.0.1:8766/v1")
    assert plist["ProgramArguments"][0] == f"{project}/.venv/bin/omp-local-live"
    assert plist["WorkingDirectory"] == project
    assert plist["Sockets"]["Listeners"]["SockServiceName"] == "8766"
    assert "/opt/homebrew/bin" in plist["EnvironmentVariables"]["PATH"]


def test_a_project_path_containing_a_placeholder_is_rendered_literally():
    project = "/srv/Repo @PORT@"
    plist = render(project, "http://127.0.0.1:35432/v1")
    assert plist["WorkingDirectory"] == project
    assert plist["ProgramArguments"][0] == f"{project}/.venv/bin/omp-local-live"
    assert plist["Sockets"]["Listeners"]["SockServiceName"] == "35432"


def test_port_is_read_from_the_endpoint_when_the_base_path_contains_a_colon():
    plist = render("/srv/repo", "http://127.0.0.1:52774/speech:beta/v2")
    assert plist["Sockets"]["Listeners"]["SockServiceName"] == "52774"
