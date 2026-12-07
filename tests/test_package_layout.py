"""test_package_layout: the fedsift package lists every module it holds.

Pass condition: fedsift.__all__ lists exactly the modules (other than __init__ and __main__) and subpackages present
in src/fedsift, and the package docstring describes each of them.
"""

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "fedsift"


class ModuleList(unittest.TestCase):
    def test_all_lists_every_module(self):
        tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
        listed = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets):
                listed = ast.literal_eval(node.value)
        present = sorted([p.stem for p in PACKAGE.glob("*.py") if not p.name.startswith("__")]
                         + [p.name for p in PACKAGE.iterdir() if p.is_dir() and (p / "__init__.py").exists()])
        self.assertEqual(sorted(listed), present)
        doc = ast.get_docstring(tree)
        for name in present:
            self.assertIn(f"  {name} ", doc, name)
