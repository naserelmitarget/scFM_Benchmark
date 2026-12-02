import nbformat, sys
for p in sys.argv[1:]:
    n = nbformat.read(p, as_version=4); print("=====", p)
    for i, c in enumerate(n.cells):
        if c.cell_type != "code": continue
        for o in c.get("outputs", []):
            if o.get("output_type") == "error": print(f"[cell {i}] ERROR {o.get('ename')}: {str(o.get('evalue'))[:300]}"); print("   " + "\n   ".join(l for l in o.get("traceback", []) if "---->" in l)[-600:])
            t = str(o.get("text") or (o.get("data", {}) or {}).get("text/plain", ""))
            for line in t.splitlines():
                if line.strip() and not any(k in line for k in ["Warning", "replaced", "torch.", "it/s]", "s/it]", "[A", "warn("]) and not line.startswith("    "): print(f"[cell {i}]", line[:260])
