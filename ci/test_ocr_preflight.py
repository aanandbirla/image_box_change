"""Tests for ci/ocr_preflight.py (Windows only).

Run from gps_photo_processor with the project venv:
    .venv\\Scripts\\python.exe -m pytest ..\\ci -v
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows-only preflight")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr_preflight as pf  # noqa: E402


def _onnxruntime_capi() -> Path:
    spec = importlib.util.find_spec("onnxruntime")
    assert spec is not None, "onnxruntime must be installed in the test environment"
    return Path(list(spec.submodule_search_locations)[0]) / "capi"


@pytest.fixture(autouse=True)
def _reset_failures():
    pf.failures.clear()
    yield
    pf.failures.clear()


def test_pe_imports_lists_vc_runtime_dlls_of_onnxruntime_extension():
    names = {n.lower() for n in pf.pe_imports(_onnxruntime_capi() / "onnxruntime_pybind11_state.pyd")}
    assert {"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"} <= names


def test_missing_dependencies_is_empty_on_a_healthy_agent():
    for binary in _onnxruntime_capi().glob("*.pyd"):
        assert pf.missing_dependencies(binary) == []


def test_missing_dependencies_names_a_dll_that_cannot_be_loaded(tmp_path):
    # Copy a real onnxruntime DLL and rename one of its imports to a DLL that does not exist.
    source = _onnxruntime_capi() / "onnxruntime_providers_shared.dll"
    patched = tmp_path / "patched.dll"
    shutil.copy(source, patched)
    data = patched.read_bytes()
    assert b"VCRUNTIME140.dll" in data
    patched.write_bytes(data.replace(b"VCRUNTIME140.dll", b"VCRUNTIMEZZZ.dll", 1))

    assert pf.missing_dependencies(patched) == ["VCRUNTIMEZZZ.dll"]


def test_vc_redist_missing_from_registry_and_system32_is_reported(monkeypatch, tmp_path):
    import winreg

    def no_key(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(winreg, "OpenKey", no_key)
    (tmp_path / "System32").mkdir()
    monkeypatch.setenv("SystemRoot", str(tmp_path))

    pf.check_vc_redist()

    assert any("NOT installed" in f for f in pf.failures)
    assert any("msvcp140.dll" in f and "msvcp140_1.dll" in f for f in pf.failures)


def test_old_vc_runtime_version_is_rejected(monkeypatch):
    import winreg

    class FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    values = {"Installed": 1, "Major": 14, "Minor": 29, "Version": "v14.29.30133.00"}
    monkeypatch.setattr(winreg, "OpenKey", lambda *a, **k: FakeKey())
    monkeypatch.setattr(winreg, "QueryValueEx", lambda _key, name: (values[name], 0))

    pf.check_vc_redist()

    assert any("older than the required 14.40" in f for f in pf.failures)


def test_main_fails_with_install_instructions(monkeypatch, capsys):
    monkeypatch.setattr(pf, "check_vc_redist", lambda: pf.fail("x64 runtime is NOT installed"))
    for name in ("check_onnxruntime_dlls", "check_onnxruntime_and_rapidocr", "check_torch"):
        monkeypatch.setattr(pf, name, lambda: None)

    assert pf.main() == 1
    out = capsys.readouterr().out
    assert "OCR preflight FAILED" in out
    assert "winget install --id Microsoft.VCRedist.2015+.x64" in out
    assert pf.VC_REDIST_URL in out


def test_main_passes_on_this_agent():
    assert pf.main() == 0
