"""Offline unit tests for core/installer.py (asset selection, SHA-256, staging & cancellation)."""
from __future__ import annotations

import hashlib
import io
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
