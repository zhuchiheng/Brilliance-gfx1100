"""package.ps1 copies the Dashboard from an explicit list: every module the Dashboard imports from its
own folder, and every script and stylesheet index.html loads, must be on it."""
import ast
import re
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
DASHBOARD = WIN / "dashboard"


def packaged():
    source = (WIN / "package.ps1").read_text(encoding="utf-8")
    block = re.search(r"foreach \(\$file in ('dashboard\.py'.*?)\) \{", source, re.S)
    assert block, "package.ps1's Dashboard file list was not found"
    return set(re.findall(r"'([^']+)'", block[1]))


def local_imports(path, seen):
    if path.name in seen:
        return
    seen.add(path.name)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
            [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
        for name in names:
            module = DASHBOARD / f"{name.split('.')[0]}.py"
            if module.is_file():
                local_imports(module, seen)


class PackageFilesTests(unittest.TestCase):
    def test_imported_modules_are_packaged(self):
        seen = set()
        local_imports(DASHBOARD / "dashboard.py", seen)
        # The worker and CLI bridge start as scripts, outside dashboard.py's import graph.
        local_imports(DASHBOARD / "benchmark_runner.py", seen)
        local_imports(DASHBOARD / "benchmark_cli.py", seen)
        self.assertEqual(sorted(seen - packaged()), [])

    def test_page_assets_are_packaged(self):
        page = (DASHBOARD / "index.html").read_text(encoding="utf-8")
        assets = set(re.findall(r'(?:src|href)="/([\w.-]+\.(?:js|css))"', page))
        for script in [name for name in assets if name.endswith(".js")]:
            assets |= set(re.findall(r'from "\./([\w.-]+\.js)"', (DASHBOARD / script).read_text(encoding="utf-8")))
        self.assertTrue(assets)
        self.assertEqual(sorted(assets - packaged()), [])


if __name__ == "__main__":
    unittest.main()
