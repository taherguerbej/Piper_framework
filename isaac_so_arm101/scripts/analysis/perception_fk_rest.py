"""Shim: the STEP33 k=1 home pose without importing isaaclab (v5s_regime.py imports it)."""
import ast
from pathlib import Path
_p = Path(__file__).resolve().parents[1] / "rsl_rl" / "v5s_regime.py"
HOME_POSE_K1 = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(_p.read_text()))
                    if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "HOME_POSE_K1" for t in n.targets))
