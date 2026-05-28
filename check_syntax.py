import py_compile

files = [
    "/app/vnpy/vnpy/alpha/dataset/processor.py",
    "/app/vnpy/vnpy/alpha/dataset/datasets/alpha_158.py",
    "/app/vnpy/vnpy/alpha/dataset/__init__.py",
    "/app/vnpy/vnpy/alpha/model/models/lasso_model.py",
    "/app/vnpy/vnpy/alpha/model/models/lgb_model.py",
    "/app/vnpy/vnpy/alpha/model/models/mlp_model.py",
    "/app/vnpy/vnpy/alpha/lab.py",
]

for f in files:
    try:
        py_compile.compile(f, doraise=True)
        print(f"OK: {f}")
    except py_compile.PyCompileError as e:
        print(f"FAIL: {f} -> {e}")