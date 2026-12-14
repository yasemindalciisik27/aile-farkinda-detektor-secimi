"""ADBench'in kullandigi pyod 0.9.8 varsayilan HP'leri <-> kurulu pyod (3.6.7) varsayilanlari.
0.9.8 kaynagi CALISTIRILMAZ: yalniz ast ile __init__ imzalari okunur.

Kullanim: python -I scripts/pyod_hp_denetim.py <pyod-0.9.8/pyod/models dizini> <cikti_json>
"""
import ast
import importlib
import inspect
import json
import os
import sys

MOD = {"IForest": "iforest", "OCSVM": "ocsvm", "CBLOF": "cblof", "COF": "cof", "COPOD": "copod",
       "ECOD": "ecod", "HBOS": "hbos", "KNN": "knn", "LODA": "loda", "LOF": "lof", "PCA": "pca",
       "SOD": "sod", "DeepSVDD": "deep_svdd"}


def eski_imza(path, cls):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for f in n.body:
                if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                    args = f.args.args[1:]
                    dfl = f.args.defaults
                    out = {}
                    off = len(args) - len(dfl)
                    for i, a in enumerate(args):
                        out[a.arg] = ast.unparse(dfl[i - off]) if i >= off else "<zorunlu>"
                    return out
    return None


def yeni_imza(mod, cls):
    m = importlib.import_module(f"pyod.models.{mod}")
    sig = inspect.signature(getattr(m, cls).__init__)
    return {k: ("<zorunlu>" if v.default is inspect._empty else repr(v.default))
            for k, v in sig.parameters.items() if k not in ("self", "args", "kwargs")}


def main():
    src, out = sys.argv[1], sys.argv[2]
    import pyod
    res = {"pyod_eski": "0.9.8", "pyod_yeni": pyod.__version__, "detektor": {}}
    for cls, mod in MOD.items():
        e = eski_imza(os.path.join(src, f"{mod}.py"), cls) or {}
        y = yeni_imza(mod, cls)
        fark = {}
        for k in sorted(set(e) | set(y)):
            ev, yv = e.get(k, "<yok>"), y.get(k, "<yok>")
            if ev.replace("'", '"') != yv.replace("'", '"'):
                fark[k] = {"0.9.8": ev, pyod.__version__: yv}
        res["detektor"][cls] = {"0.9.8": e, pyod.__version__: y, "fark": fark}
        print(f"{cls:9s} fark: {json.dumps(fark, ensure_ascii=False)}")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
