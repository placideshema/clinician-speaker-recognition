"""Work around empty platform.mac_ver() in this managed macOS Python runtime."""
import platform
import subprocess
import sys

if sys.platform == "darwin" and not platform.mac_ver()[0]:
    version = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    platform.mac_ver = lambda: (version, ("", "", ""), platform.machine())
