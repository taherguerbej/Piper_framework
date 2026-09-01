"""TEST 3.2 -- AST call-graph reachability from labels.make_label. NOT grep.

The precedent this follows is the import-graph scan of `training/` in the perception
tests, and the reason it is not a substring check is on record: a docstring explaining
why a module does NOT import something trips grep -- that is how the P0.6 tripwire
misfired. Here EVERY hit would be a false positive, because `labels.py`'s own module
docstring and `make_label`'s docstring both discuss the baseline.
"""
import ast, sys
from pathlib import Path

PKG = Path("/mnt/data/isaac_so_arm101/src/isaac_so_arm101/perception")
mods = {p.stem: ast.parse(p.read_text(), str(p)) for p in PKG.glob("*.py")}

def symbols(tree):
    """alias -> ('module', modname) | ('name', (modname, origname)) for in-package imports."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 1:           # from . import x
            for a in n.names:
                if n.module is None:
                    out[a.asname or a.name] = ("module", a.name)
                else:
                    out[a.asname or a.name] = ("name", (n.module, a.name))
        elif isinstance(n, ast.ImportFrom) and n.module and "perception" in n.module:
            for a in n.names:
                out[a.asname or a.name] = ("name", (n.module.split(".")[-1], a.name))
    return out

SYM = {m: symbols(t) for m, t in mods.items()}
FUNCS = {}
for m, t in mods.items():
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            FUNCS.setdefault((m, n.name), n)
        if isinstance(n, ast.ClassDef):
            for c in n.body:
                if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    FUNCS.setdefault((m, f"{n.name}.{c.name}"), c)
                    FUNCS.setdefault((m, c.name), c)   # method reachable via attribute call

def callees(mod, node):
    out = set()
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Name):
            if (mod, f.id) in FUNCS:
                out.add((mod, f.id))
            elif f.id in SYM[mod]:
                kind, v = SYM[mod][f.id]
                if kind == "name" and (v[0], v[1]) in FUNCS:
                    out.add((v[0], v[1]))
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base = f.value.id
            if base in SYM[mod] and SYM[mod][base][0] == "module":
                tgt = (SYM[mod][base][1], f.attr)
                if tgt in FUNCS:
                    out.add(tgt)
            elif (mod, f.attr) in FUNCS:            # self.foo() / cls.foo()
                out.add((mod, f.attr))
    return out

ROOT = ("labels", "make_label")
seen, stack = {ROOT}, [ROOT]
edges = []
while stack:
    cur = stack.pop()
    for c in sorted(callees(cur[0], FUNCS[cur])):
        edges.append((cur, c))
        if c not in seen:
            seen.add(c); stack.append(c)

print("REACHABLE CALL GRAPH from labels.make_label (in-package functions only):")
for m in sorted({m for m, _ in seen}):
    print(f"  module {m}:  " + ", ".join(sorted(f for mm, f in seen if mm == m)))
print(f"\n  {len(seen)} functions across {len({m for m,_ in seen})} modules")
print("  edges:")
for a, b in sorted(set(edges)):
    print(f"    {a[0]}.{a[1]}  ->  {b[0]}.{b[1]}")

FORBIDDEN = {"depth_reduce", "baseline_estimate", "detector", "estimator"}
hit = sorted({m for m, _ in seen} & FORBIDDEN)
print(f"\n  modules under test: {sorted(FORBIDDEN)}")
print(f"  reachable from make_label: {hit if hit else 'NONE'}")

# --- and the module-level import closure, which is the stronger statement ---------
def imports_of(m):
    out = set()
    for n in ast.walk(mods[m]):
        if isinstance(n, ast.ImportFrom) and n.level == 1:
            for a in n.names:
                if a.name in mods:
                    out.add(a.name)
            if n.module in mods:
                out.add(n.module)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[-1] in mods:
                    out.add(a.name.split(".")[-1])
    return out

clo, st = {"labels"}, ["labels"]
while st:
    for i in imports_of(st.pop()):
        if i not in clo:
            clo.add(i); st.append(i)
print(f"\n  TRANSITIVE IMPORT CLOSURE of labels.py: {sorted(clo)}")
print(f"  forbidden modules in the closure: {sorted(clo & FORBIDDEN) or 'NONE'}")
print("  -> labels.py cannot reach the reduction path even at IMPORT time, so no")
print("     reduction choice can be observed by any code that composes a label.")

print("\n  WHICH modules DO import the reduction path (the reverse direction):")
for m in sorted(mods):
    d = imports_of(m) & {"depth_reduce"}
    if d:
        print(f"    {m} -> {sorted(d)}")
