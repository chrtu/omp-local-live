"""Render the launchd agent plist for a checkout: render_launchd.py PROJECT ENDPOINT_URL > plist."""

import re
import sys
import urllib.parse
from pathlib import Path
from xml.sax.saxutils import escape

TEMPLATE = Path(__file__).resolve().parent.parent / "launchd" / "dev.omp-local-live.plist.in"
_TOKEN = re.compile(r"@(PROJECT|PORT)@")


def render(template: str, project: str, port: int) -> str:
    # One pass, so a project path that contains a placeholder is not substituted again.
    values = {"PROJECT": escape(project), "PORT": str(port)}
    return _TOKEN.sub(lambda m: values[m[1]], template)


def main() -> None:
    project, endpoint = sys.argv[1], sys.argv[2]
    port = urllib.parse.urlsplit(endpoint).port
    if port is None:
        sys.exit(f"render_launchd.py: endpoint {endpoint!r} has no port")
    sys.stdout.write(render(TEMPLATE.read_text(), project, port))


if __name__ == "__main__":
    main()
