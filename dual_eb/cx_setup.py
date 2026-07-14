"""
cx_setup — register the cx_model package and expose it as `cx`.

The repo folder is `CX_model-main` but the package is `cx_model`, and these scripts
live in a subfolder (`dual_eb/`), so a plain `import cx_model` fails. This walks up from
this file to find the package root (the dir holding `__init__.py` + `lif.py`), registers
it in sys.modules as `cx_model`, and returns the module. Import `cx` from here; do it
BEFORE any `from cx_model.x import ...`.

    from cx_setup import cx
    from cx_model.lif import simulate_lif
"""
import importlib.util
import pathlib
import sys


def load_cx_model():
    if "cx_model" in sys.modules:
        return sys.modules["cx_model"]
    here = pathlib.Path(__file__).resolve()
    root = next((p for p in here.parents
                 if (p / "__init__.py").exists() and (p / "lif.py").exists()), None)
    if root is None:
        raise RuntimeError("could not locate the cx_model package root above %s" % here)
    spec = importlib.util.spec_from_file_location(
        "cx_model", root / "__init__.py", submodule_search_locations=[str(root)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cx_model"] = mod
    spec.loader.exec_module(mod)
    return mod


cx = load_cx_model()
