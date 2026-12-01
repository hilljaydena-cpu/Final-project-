"""Fallback if pytest isn't installed:  python tests/run_without_pytest.py"""
import importlib.util
import pathlib
import sys
import traceback

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
failed = 0
for f in sorted((root / "tests").glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in dir(mod):
        if name.startswith("test_"):
            try:
                getattr(mod, name)()
                print("PASS", f.stem, name)
            except Exception:
                failed += 1
                print("FAIL", f.stem, name)
                traceback.print_exc()
print("failures:", failed)
sys.exit(failed)
