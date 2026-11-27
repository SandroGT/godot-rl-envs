from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rl_bridge.env import _ensure_imported


class FakeImport:
    """Records calls; optionally writes the cache Godot's import would create."""

    def __init__(self, creates_cache: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.creates_cache = creates_cache

    def __call__(self, command, **_kwargs):
        self.calls.append(command)
        if self.creates_cache:
            project = Path(command[command.index("--path") + 1])
            (project / ".godot" / "imported").mkdir(parents=True)
            (project / ".godot" / "uid_cache.bin").write_bytes(b"")

        class Completed:
            stdout = ""
            stderr = "import failed"

        return Completed()


class ImportTests(unittest.TestCase):
    def test_imports_a_fresh_project_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "project.godot").write_text("")
            run = FakeImport()
            _ensure_imported("godot", project, run=run)
            self.assertEqual(run.calls, [["godot", "--headless", "--import", "--path", str(project)]])
            _ensure_imported("godot", project, run=run)  # Already imported: nothing to do.
            self.assertEqual(len(run.calls), 1)
            self.assertFalse((project / ".rl-import.lock").exists())

    def test_skips_folders_that_are_not_godot_projects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = FakeImport()
            _ensure_imported("godot", Path(directory), run=run)
            self.assertEqual(run.calls, [])

    def test_failed_import_raises_and_releases_the_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "project.godot").write_text("")
            with self.assertRaisesRegex(RuntimeError, "could not import"):
                _ensure_imported("godot", project, run=FakeImport(creates_cache=False))
            self.assertFalse((project / ".rl-import.lock").exists())


if __name__ == "__main__":
    unittest.main()
