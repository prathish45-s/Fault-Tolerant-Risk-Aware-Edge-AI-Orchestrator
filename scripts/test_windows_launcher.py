"""Run from the repository root with python -m unittest scripts.test_windows_launcher."""
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import windows_launcher as launcher


class LauncherTests(unittest.TestCase):
    def test_unrelated_http_service_is_not_dashboard(self):
        error = HTTPError("http://127.0.0.1:3000", 404, "Not Found", {}, None)
        with patch.object(launcher, "urlopen", side_effect=error):
            self.assertFalse(launcher.web_ready(3000))

    def test_occupied_port_uses_next_port(self):
        with (
            patch.object(launcher, "web_ready", side_effect=[False, False, True]),
            patch.object(launcher.shutil, "which", return_value="npm.cmd"),
            patch.object(launcher, "launch_web") as launch,
            patch.object(launcher, "socket") as socket,
            patch.object(launcher.subprocess, "run"),
        ):
            probe = socket.socket.return_value.__enter__.return_value
            probe.bind.side_effect = [OSError(), None]
            launcher.start_web()
            launch.assert_called_once_with(3001)
