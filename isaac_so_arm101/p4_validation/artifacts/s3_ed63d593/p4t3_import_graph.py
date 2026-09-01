"""TEST 3 step 2 — AST import-graph closure of `perception.labels`, and a name scan of
`make_label`'s own reachable body.

Substring grep is not usable here: `labels.py`'s module docstring names `depth_reduce` in
the sentence explaining why the label does NOT come from depth, and `estimator.py`'s does
the same for `runtime_calibration`. The P0.6 tripwire already misfired on exactly that.
This parses instead.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

PKG = Path("src/isaac_so_arm101/perception").resolve()
FORBIDDEN = {"depth_reduce", "baseline_estimate"}


def intra_imports(mod: str) -> set[str]:
    """Intra-package modules imported by `mod`, from the AST only. Docstrings and
    comments are not nodes, so they cannot contribute."""
    tree = ast.parse((PKG / f"{mod}.py").read_text())
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            # `from . import a, b`  -> level 1, module None
            if n.level == 1 and n.module is None:
                out |= {a.name for a in n.names}
            # `from .x import y`
            elif n.level == 1 and n.module:
                out.add(n.module.split(".")[0])
            # `from isaac_so_arm101.perception.x import y`
            elif n.module and n.module.startswith("isaac_so_arm101.perception."):
                out.add(n.module.split(".")[2])
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("isaac_so_arm101.perception."):
                    out.add(a.name.split(".")[2])
    return {m for m in out if (PKG / f"{m}.py").exists()}


def closure(root: str) -> set[str]:
    seen, stack = set(), [root]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        stack += sorted(intra_imports(m) - seen)
    return seen


def names_in(mod: str, func: str) -> set[str]:
    tree = ast.parse((PKG / f"{mod}.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func)
    # Drop the docstring before scanning: it is the exact thing grep trips on.
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    m = ast.Module(body=body, type_ignores=[])
    out = {n.id for n in ast.walk(m) if isinstance(n, ast.Name)}
    out |= {n.attr for n in ast.walk(m) if isinstance(n, ast.Attribute)}
    out |= {n.func.id for n in ast.walk(m)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return out


print("=" * 92)
print("TEST 3 step 2 — import-graph closure from perception.labels (AST, not grep)")
print("=" * 92)
cl = closure("labels")
print(f"  closure(labels) = {sorted(cl)}")
for m in sorted(cl):
    print(f"    {m:<22} imports intra-package: {sorted(intra_imports(m)) or '[]'}")
hit = cl & FORBIDDEN
print(f"\n  forbidden modules {sorted(FORBIDDEN)} in closure: {sorted(hit) or 'NONE'}")

print("\n  --- control: the same scan from the OTHER side ---")
cl_b = closure("baseline_estimate")
print(f"  closure(baseline_estimate) = {sorted(cl_b)}")
print(f"  -> depth_reduce reachable from baseline_estimate: {'depth_reduce' in cl_b}")
print(f"  -> labels reachable from baseline_estimate:       {'labels' in cl_b}")

print("\n  --- name scan of the label-composition functions (docstrings stripped) ---")
bad = {"reduce_depth", "recover_point_cam", "depth_reduce", "baseline_estimate",
       "METHOD_CORE_MEDIAN", "METHOD_CORE_PERCENTILE", "method", "depth"}
rc = 0
for fname in ("make_label", "point_cam_from_world", "classify_regime", "position_weight",
              "in_frustum", "regression_target"):
    used = names_in("labels", fname)
    clash = sorted(used & bad)
    print(f"    {fname:<22} depth/reduction names used: {clash or 'NONE'}")
    if clash:
        rc = 1
if hit:
    rc = 1
print("\n  VERDICT:", "DECOUPLED — no path from make_label to the depth-reduction code"
      if rc == 0 else "COUPLING FOUND")
sys.exit(rc)
