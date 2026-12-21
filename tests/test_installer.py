"""Offline unit tests for core/installer.py (asset selection, SHA-256, staging & cancellation)."""
from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from core import installer as inst


def test_formatting_and_platform_helpers() -> None:
    assert inst._format_bytes(536 * 1024 * 1024) == "536.0 MB"
    assert inst._format_bytes(2.5 * (1024 ** 3)) == "2.50 GB"
    assert inst._format_eta(13) == "13s"
    assert inst._format_eta(195) == "3m 15s"
    assert inst._format_eta(3725) == "1h 02m 05s"
    assert inst.server_binary_name("windows") == "llama-server.exe"
    assert inst.server_binary_name("linux") == "llama-server"


def test_cuda_version_sorting_and_companion_matching() -> None:
    sample_assets = [
        {"name": "llama-b9999-bin-win-cuda-12.4-x64.zip", "browser_download_url": "http://mock/12.4.zip"},
        {"name": "llama-b9999-bin-win-cuda-13.5-x64.zip", "browser_download_url": "http://mock/13.5.zip"},
        {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": "http://mock/cudart-13.5.zip"},
        {"name": "llama-b9999-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "http://mock/ubuntu.tar.gz"},
        {"name": "llama-b9999-bin-macos-arm64.tar.gz", "browser_download_url": "http://mock/macos.tar.gz"},
    ]

    with patch("platform.machine", return_value="AMD64"):
        win_sel = inst._select_platform_assets(sample_assets, "windows")
    assert len(win_sel) == 2
    assert "13.5" in win_sel[0]["name"]

    lin_sel = inst._select_platform_assets(sample_assets, "linux")
    assert len(lin_sel) == 1
    assert "ubuntu" in lin_sel[0]["name"]

    with patch("platform.machine", return_value="arm64"):
        mac_sel = inst._select_platform_assets(sample_assets, "macos")
    assert len(mac_sel) == 1
    assert "macos-arm64" in mac_sel[0]["name"]


def test_offline_install_skip_and_cancellation_cleanup(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("nested_dir/llama-server.exe", b"FAKE_EXE_BINARY")
        zf.writestr("nested_dir/ggml.dll", b"FAKE_DLL")
    zip_bytes = buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    mock_release = {
        "tag_name": "b9999",
        "assets": [
            {
                "name": "llama-b9999-bin-win-cuda-13.5-x64.zip",
                "browser_download_url": "http://mock/llama.zip",
                "digest": f"sha256:{zip_sha}",
            }
        ],
    }

    def _fake_download(url, dest, progress_cb, label="", should_stop=None):
        if should_stop is not None and should_stop():
            raise inst.DownloadCancelled("cancelled")
        dest.write_bytes(zip_bytes)

    tools_test = tmp_path / "tools"
    with patch("platform.machine", return_value="AMD64"), patch.object(inst, "_download_file", side_effect=_fake_download):
        # 1. Fresh install & flattening
        exe = inst.ensure_llama_cpp(tools_dir=tools_test, target_platform="windows", preloaded_release=mock_release)
        assert exe.exists()
        assert (tools_test / "ggml.dll").exists()
        assert inst.get_installed_info(tools_test, "windows")["tag"] == "b9999"

        # 2. Up-to-date skip check
        messages: list[str] = []
        inst.ensure_llama_cpp(
            tools_dir=tools_test,
            target_platform="windows",
            force_update=False,
            progress_cb=lambda m, p: messages.append(m),
            preloaded_release=mock_release,
        )
        assert any("already up to date" in m for m in messages)

        # 3. Cancellation & staging cleanup
        with pytest.raises(inst.DownloadCancelled):
            inst.ensure_llama_cpp(
                tools_dir=tools_test,
                target_platform="windows",
                force_update=True,
                should_stop=lambda: True,
                preloaded_release=mock_release,
            )
        assert not (tools_test / "_staging_tmp").exists()
        assert (tools_test / "llama-server.exe").exists()


def _fake_stdout(encoding: str) -> tuple[io.TextIOWrapper, io.BytesIO]:
    """Build a (wrapper, buffer) pair whose wrapper reports the given encoding."""
    buf = io.BytesIO()
    return io.TextIOWrapper(buf, encoding=encoding, line_buffering=True), buf


def test_default_progress_cb_ascii_fallback_on_cp1252(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (CI windows-latest): a cp1252 stdout made the Unicode block
    glyphs ('█'/'░') raise UnicodeEncodeError. The callback must degrade to
    clean ASCII glyphs ('#'/'-') instead of crashing."""
    fake, buf = _fake_stdout("cp1252")
    monkeypatch.setattr(sys, "stdout", fake)

    inst._default_progress_cb("Downloading llama-b9999-bin-win-cuda-13.5-x64.zip (b9999)", 0.5)
    inst._default_progress_cb("SHA-256 verified: llama-server.exe", 1.0)
    fake.flush()

    out = buf.getvalue().decode("cp1252")
    assert "\u2588" not in out and "\u2591" not in out  # no Unicode blocks leak through
    assert "#" * 12 in out                             # 50% of 24 cells filled
    assert "#" * 24 in out                             # 100% fully filled
    assert "50%" in out and "100%" in out
    assert out.endswith("\n")                          # completion newline written


def test_default_progress_cb_keeps_unicode_blocks_on_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    """UTF-8 streams keep the pretty block glyphs (no visual regression)."""
    fake, buf = _fake_stdout("utf-8")
    monkeypatch.setattr(sys, "stdout", fake)

    inst._default_progress_cb("downloading", 0.25)
    fake.flush()

    out = buf.getvalue().decode("utf-8")
    assert "\u2588" * 6 in out   # 25% of 24 cells filled
    assert "\u2591" * 18 in out  # remainder empty


def test_default_progress_cb_survives_unencodable_msg_on_cp1252(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arbitrary messages containing chars missing from cp1252 (ğ/ş) must
    degrade lossily to '?' instead of raising UnicodeEncodeError."""
    fake, buf = _fake_stdout("cp1252")
    monkeypatch.setattr(sys, "stdout", fake)

    inst._default_progress_cb("model ğü-şö test", 0.0)
    fake.flush()

    out = buf.getvalue().decode("cp1252")
    assert "ğ" not in out and "ş" not in out
    assert "?" in out
    assert "0%" in out
