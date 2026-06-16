# Author - Deepak Soni
"""Build a CLOSED-SOURCE wheel of antahkarana.

Compiles the ENGINE (organs + runtime + ready adapters) to binary `.so` with Nuitka and DELETES the `.py`, so
the published wheel has no readable implementation. The PUBLIC INTERFACE stays readable (the ABC + the adapter
template + __init__) so users can still write their own adapters and read the API.

Users can then `pip install antahkarana-0.1.0-*.whl`, train on their own data, and never see your source.

Requires:  pip install nuitka build  + a C compiler (gcc/clang/MSVC).
Run:       python build_wheel.py        # produces dist/antahkarana-0.1.0-*.whl

NOTE: run on a throwaway COPY of the package — it removes the .py of compiled modules.
Caveat: compiled Python raises the bar but is not unbreakable; for maximum IP protection, serve via an API.
"""
import os, subprocess, sys

PKG = "antahkarana"
# the secret sauce → compiled to .so, source removed:
COMPILE = ["core.py", "eval.py",
           "organs/manas.py", "organs/buddhi.py", "organs/ahamkara.py", "organs/citta.py",
           "adapters/tabular.py", "adapters/text.py"]
# kept readable (the public surface users need to build adapters / read the API):
KEEP = ["__init__.py", "backbone.py", "organs/__init__.py", "adapters/__init__.py", "adapters/template.py"]


def main():
    for rel in COMPILE:
        src = os.path.join(PKG, rel)
        if not os.path.exists(src):
            continue
        print("compiling →", src)
        subprocess.check_call([sys.executable, "-m", "nuitka", "--module", src,
                               "--output-dir=" + (os.path.dirname(src) or "."), "--remove-output"])
        os.remove(src)                       # drop the readable source for this module
    print("building wheel …")
    subprocess.check_call([sys.executable, "-m", "build", "--wheel"])
    print("DONE → dist/*.whl   (engine is compiled .so; only the public interface is readable)")
    print("KEPT readable:", KEEP)


if __name__ == "__main__":
    main()
