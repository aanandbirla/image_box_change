"""CI preflight for the native OCR stack on a Windows build agent.

Run with the project's virtual environment, before the test stage:

    gps_photo_processor\\.venv\\Scripts\\python.exe ci\\ocr_preflight.py

`pip check` only validates package metadata; it cannot tell whether a compiled
extension finds the DLLs it links against. This script checks that directly:

1. Microsoft Visual C++ 2015-2022 Redistributable (x64): registry entry, version
   and the runtime DLLs in System32.
2. The import tables of every onnxruntime .pyd/.dll, loading each dependency the
   same way Windows will, and naming the ones that cannot be found.
3. import onnxruntime (version, execution providers), import rapidocr_onnxruntime,
   initialise RapidOCR and run it once on a blank image.
4. import torch (needed by easyocr for the Devanagari OCR path).

Any failure prints the full traceback plus installation instructions and exits 1.
Nothing is skipped or downgraded to a warning.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import struct
import sys
import traceback
from importlib import metadata
from pathlib import Path

VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
# onnxruntime >= 1.19 is built with MSVC 17.10+, whose STL needs runtime 14.40 or newer;
# older msvcp140.dll builds crash or fail to load it.
MIN_VC_RUNTIME = (14, 40)
VC_RUNTIME_DLLS = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")

INSTALL_HELP = f"""
HOW TO FIX (on the Jenkins agent, in an Administrator PowerShell):
    winget install --id Microsoft.VCRedist.2015+.x64 -e --accept-package-agreements --accept-source-agreements
  or download and run: {VC_REDIST_URL}
  (unattended: vc_redist.x64.exe /install /quiet /norestart)
Then re-run the build. No Jenkins restart is needed.
"""

failures: list[str] = []


def section(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def fail(message: str) -> None:
    failures.append(message)
    print(f"FAIL: {message}", flush=True)


def ok(message: str) -> None:
    print(f"OK:   {message}", flush=True)


def pe_imports(path: Path) -> list[str]:
    """Return the DLL names a PE file imports (normal and delay-load imports)."""
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"{path} is not a PE file")
    n_sections = struct.unpack_from("<H", data, pe + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    is_pe32_plus = struct.unpack_from("<H", data, opt)[0] == 0x20B
    data_dirs = opt + (112 if is_pe32_plus else 96)
    sections = [struct.unpack_from("<8sIIII", data, opt + opt_size + i * 40) for i in range(n_sections)]

    def offset(rva: int) -> int:
        for _name, vsize, vaddr, raw_size, raw_ptr in sections:
            if vaddr <= rva < vaddr + max(vsize, raw_size):
                return rva - vaddr + raw_ptr
        raise ValueError(f"RVA {rva:#x} outside all sections of {path}")

    def c_string(rva: int) -> str:
        start = offset(rva)
        return data[start:data.index(b"\0", start)].decode("ascii")

    names: list[str] = []
    # Data directory 1 = import table (20-byte descriptors, name at +12),
    # 13 = delay-load import table (32-byte descriptors, name at +4).
    for index, size, name_at in ((1, 20, 12), (13, 32, 4)):
        table_rva = struct.unpack_from("<I", data, data_dirs + index * 8)[0]
        if not table_rva:
            continue
        pos = offset(table_rva)
        while True:
            name_rva = struct.unpack_from("<I", data, pos + name_at)[0]
            if not name_rva:
                break
            names.append(c_string(name_rva))
            pos += size
    return names


def missing_dependencies(binary: Path) -> list[str]:
    """Names of DLLs imported by `binary` that Windows cannot load from here."""
    missing = []
    for name in pe_imports(binary):
        lowered = name.lower()
        if lowered.startswith(("api-ms-win-", "ext-ms-")):
            continue  # API sets, resolved by the OS loader itself
        if (binary.parent / name).exists():
            continue  # shipped next to the binary
        try:
            ctypes.WinDLL(name)
        except OSError:
            missing.append(name)
    return missing


def check_platform() -> None:
    section("Python")
    print(f"Python {platform.python_version()} ({struct.calcsize('P') * 8}-bit) {platform.platform()}")
    print(f"executable: {sys.executable}")
    print(f"base:       {getattr(sys, '_base_executable', sys.executable)}")
    if os.name != "nt":
        fail("this preflight targets Windows agents")
    elif struct.calcsize("P") != 8:
        fail("a 64-bit Python is required (onnxruntime ships win_amd64 wheels only)")


def check_vc_redist() -> None:
    section("Microsoft Visual C++ 2015-2022 Redistributable (x64)")
    import winreg

    version = None
    try:
        key_path = r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path, 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            installed = winreg.QueryValueEx(key, "Installed")[0]
            version = (winreg.QueryValueEx(key, "Major")[0], winreg.QueryValueEx(key, "Minor")[0])
            label = winreg.QueryValueEx(key, "Version")[0]
        if installed != 1:
            fail(f"registry says the x64 runtime is not installed (Installed={installed})")
        elif version < MIN_VC_RUNTIME:
            fail(f"x64 runtime {label} is older than the required "
                 f"{MIN_VC_RUNTIME[0]}.{MIN_VC_RUNTIME[1]} (onnxruntime needs a 2022 runtime)")
        else:
            ok(f"registry: x64 runtime {label} installed")
    except FileNotFoundError:
        fail("x64 runtime is NOT installed (no HKLM\\SOFTWARE\\Microsoft\\VisualStudio\\14.0\\VC\\Runtimes\\x64)")

    system_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    absent = [dll for dll in VC_RUNTIME_DLLS if not (system_dir / dll).exists()]
    if absent:
        fail(f"missing from {system_dir}: {', '.join(absent)}")
    else:
        ok(f"{', '.join(VC_RUNTIME_DLLS)} present in {system_dir}")


def check_onnxruntime_dlls() -> None:
    section("onnxruntime native DLL dependencies")
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        fail("onnxruntime is not installed in this environment (pip install -r requirements.txt)")
        return
    capi = Path(list(spec.submodule_search_locations)[0]) / "capi"
    binaries = sorted(p for p in capi.iterdir() if p.suffix.lower() in (".pyd", ".dll"))
    for binary in binaries:
        try:
            missing = missing_dependencies(binary)
        except (OSError, ValueError, struct.error) as exc:
            fail(f"could not read imports of {binary.name}: {exc}")
            continue
        if missing:
            fail(f"{binary.name} cannot load: {', '.join(missing)}")
        else:
            ok(f"{binary.name}: all imported DLLs load")


def check_onnxruntime_and_rapidocr() -> None:
    section("onnxruntime / RapidOCR")
    try:
        import onnxruntime as ort

        ok(f"import onnxruntime {ort.__version__} from {Path(ort.__file__).parent}")
        ok(f"execution providers: {ort.get_available_providers()}")
    except Exception:
        traceback.print_exc()
        fail("import onnxruntime failed")
        return

    try:
        from rapidocr_onnxruntime import RapidOCR

        ok(f"import rapidocr_onnxruntime {metadata.version('rapidocr-onnxruntime')}")
        engine = RapidOCR()
        ok("RapidOCR() initialised")
        import numpy as np

        result, _elapsed = engine(np.full((64, 256, 3), 255, dtype=np.uint8))
        ok(f"RapidOCR inference on a blank image ran (detections: {len(result or [])})")
    except Exception:
        traceback.print_exc()
        fail("RapidOCR could not be imported, initialised or run")


def check_torch() -> None:
    section("torch (easyocr Devanagari OCR)")
    try:
        import torch

        ok(f"import torch {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    except Exception:
        traceback.print_exc()
        fail("import torch failed (easyocr will not work)")


def main() -> int:
    check_platform()
    if not failures:
        check_vc_redist()
        check_onnxruntime_dlls()
        check_onnxruntime_and_rapidocr()
        check_torch()

    section("Result")
    if failures:
        print(f"OCR preflight FAILED ({len(failures)} problem(s)):")
        for item in failures:
            print(f"  - {item}")
        print(INSTALL_HELP)
        return 1
    print("OCR preflight passed: onnxruntime, RapidOCR and torch load on this agent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
