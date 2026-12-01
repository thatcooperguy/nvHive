"""Local hostname setup for nvHive.

'nvhive' as a local hostname alias lets users type
http://nvhive:3000 for the WebUI and http://nvhive:8000 for the API
instead of http://localhost.

nvHive never writes /etc/hosts and never runs sudo from here. Adding the
alias is a root write, and privileged actions happen only behind an explicit
approval; this module is called on every `nvh webui` start, where there is
none. Three outcomes:
1. Alias already present: the nvhive URLs are used
2. Sandbox/container: skipped, localhost URLs
3. Otherwise: the one command that adds the alias is handed back for the
   user to run themselves; localhost:PORT works without it

Does NOT touch port 80 — avoids conflicts with existing services.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HOSTNAME = "nvhive"
HOSTS_ENTRY = f"127.0.0.1  {HOSTNAME}"
WEBUI_PORT = 3000
API_PORT = 8000


def is_sandbox() -> bool:
    """Detect if running in a sandboxed/restricted environment."""
    # Environment and container markers only. "Cannot write /etc/hosts and no
    # passwordless sudo" used to count too, which probed sudo on every start;
    # that describes any ordinary account, and nothing here runs sudo now.
    indicators = [
        os.environ.get("SANDBOX", ""),
        os.environ.get("FLATPAK_ID", ""),
        os.environ.get("SNAP", ""),
        os.environ.get("container", ""),  # podman/docker
        Path("/.dockerenv").exists(),
    ]
    return any(indicators)


def _hosts_file() -> Path:
    """Where this platform keeps its hosts file."""
    if sys.platform == "win32":
        return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "drivers" / "etc" / "hosts"
    return Path("/etc/hosts")


def is_hostname_configured() -> bool:
    """True when the hosts file maps 'nvhive' to 127.0.0.1 and to nothing else.

    `nvh webui` prints and opens http://nvhive:<port> on the strength of this,
    and the WebUI answers on 127.0.0.1 only. A file that merely mentions the
    name does not count: `127.0.1.1 nvhive` (a Debian or Ubuntu machine that
    is itself called nvhive), a container address, an `::1` entry or a
    commented-out line would all give a URL that is refused. A second address
    for the name is refused too, because a resolver may hand out either.
    """
    # The hosts file only, never the resolver: a lookup of a bare name can go
    # out to the network and stall, and this runs on every `nvh webui` start.
    try:
        text = _hosts_file().read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return False
    addresses = []
    for line in text.splitlines():
        # "<address> <name> [alias ...]  # comment"; names are case-insensitive.
        fields = line.split("#", 1)[0].split()
        if HOSTNAME in (name.lower() for name in fields[1:]):
            addresses.append(fields[0])
    return bool(addresses) and all(address == "127.0.0.1" for address in addresses)


def get_access_urls() -> dict[str, str]:
    """Return the best URLs for accessing nvHive services.

    Returns localhost-based URLs in sandbox environments,
    hostname-based URLs when configured.
    """
    if is_hostname_configured():
        host = HOSTNAME
    else:
        host = "localhost"
    return {
        "webui": f"http://{host}:{WEBUI_PORT}",
        "api": f"http://{host}:{API_PORT}",
        "docs": f"http://{host}:{API_PORT}/docs",
    }


def add_hostname() -> tuple[bool, str]:
    """Report how to reach nvHive by name; never edits /etc/hosts itself.

    True when the alias already resolves or a sandbox makes it moot
    (localhost guidance). False when the alias is missing: the message
    carries the one command the user can run to add it.

    Returns (success, message).
    """
    if is_hostname_configured():
        return True, (
            f"'{HOSTNAME}' is already configured\n"
            f"  WebUI: http://{HOSTNAME}:{WEBUI_PORT}\n"
            f"  API:   http://{HOSTNAME}:{API_PORT}"
        )

    # Sandbox/container detection — skip /etc/hosts entirely
    if is_sandbox():
        return True, (
            "Sandbox environment detected — using localhost\n"
            f"  WebUI: http://localhost:{WEBUI_PORT}\n"
            f"  API:   http://localhost:{API_PORT}\n"
            "  Hostname setup skipped (no root access needed)"
        )

    if sys.platform == "win32":
        hosts_path = Path(r"C:\Windows\System32\drivers\etc\hosts")
        return False, (
            f"Add this line to {hosts_path}:\n"
            f"  {HOSTS_ENTRY}\n"
            "Run as Administrator to edit.\n"
            f"Or just use http://localhost:{WEBUI_PORT}"
        )

    # Linux/macOS: hand the command to the user. This used to run it through
    # `sudo -n` whenever passwordless sudo existed, a root write nobody had
    # approved; now the user decides, and localhost works either way.
    return False, (
        f"Optional: enable http://{HOSTNAME} (requires sudo):\n"
        f'  sudo sh -c \'echo "{HOSTS_ENTRY}" >> /etc/hosts\'\n'
        "\n"
        "Works without it:\n"
        f"  WebUI: http://localhost:{WEBUI_PORT}\n"
        f"  API:   http://localhost:{API_PORT}"
    )


def remove_hostname() -> tuple[bool, str]:
    """Remove 'nvhive' from /etc/hosts."""
    if not is_hostname_configured():
        return True, f"'{HOSTNAME}' is not in /etc/hosts"

    if sys.platform == "darwin":
        cmd = f"sudo sed -i '' '/{HOSTNAME}/d' /etc/hosts"
    else:
        cmd = f"sudo sed -i '/{HOSTNAME}/d' /etc/hosts"
    return False, (
        f"Remove '{HOSTNAME}' from /etc/hosts:\n  {cmd}"
    )
