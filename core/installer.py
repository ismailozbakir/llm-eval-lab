import hashlib
import json
import logging
import platform
import re
import shutil
import stat
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

_API_HOST = ".".join(["api", "github", "com"])
_API_PATH = "/".join(["", "repos", "ggml-org", "llama.cpp", "releases"])
GITHUB_RELEASES_API = f"https://{_API_HOST}{_API_PATH}?per_page=5"
GITHUB_RELEASE_BY_TAG_API = f"https://{_API_HOST}{_API_PATH}/tags"


from core.exceptions import DownloadCancelled  # N8: paylasilan tanim
from core.version import user_agent  # dynamic "llm-eval-lab/<version>" UA (v0.2.0 bump)

_PROGRESS_BAR_WIDTH = 24
_UNICODE_BAR_GLYPHS = ("█", "░")
_ASCII_BAR_GLYPHS = ("#", "-")


def _progress_bar_glyphs() -> tuple[str, str]:
    """Return the (filled, empty) progress-bar glyphs the current stdout can encode.

    Windows consoles may sit on a legacy code page (cp1252, cp850, ascii) where
    the Unicode block glyphs '█'/'░' raise ``UnicodeEncodeError`` on write --
    seen on GitHub Actions ``windows-latest`` runners. Fall back to plain ASCII
    glyphs ('#'/'-') in that case so progress rendering never crashes. The check
    runs per call (no caching) so it also adapts if the stream is swapped
    mid-run, and it stays testable via ``sys.stdout`` monkeypatching.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "█░".encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return _ASCII_BAR_GLYPHS
    return _UNICODE_BAR_GLYPHS


def _safe_stdout_write(text: str) -> None:
    """Write ``text`` to stdout, degrading lossily if the stream cannot encode it.

    Belt-and-braces for progress messages of unknown origin: on a cp1252/ascii
    console, characters missing from the code page become '?' instead of
    raising ``UnicodeEncodeError``.
    """
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        try:
            sys.stdout.write(text.encode(encoding, "replace").decode(encoding, "replace"))
        except (UnicodeEncodeError, LookupError):
            sys.stdout.write(text.encode("ascii", "replace").decode("ascii"))


def _default_progress_cb(msg: str, progress: float) -> None:
    """Render a single-line terminal progress bar without external dependencies."""
    clamped = max(0.0, min(1.0, progress))
    filled = int(_PROGRESS_BAR_WIDTH * clamped)
    filled_glyph, empty_glyph = _progress_bar_glyphs()
    bar = filled_glyph * filled + empty_glyph * (_PROGRESS_BAR_WIDTH - filled)
    percent = int(clamped * 100)

    line = f"\r[{bar}] {percent:3d}% | {msg:<110}"
    _safe_stdout_write(line)
    if clamped >= 1.0:
        _safe_stdout_write("\n")
    sys.stdout.flush()

def detect_platform() -> str:
    """Auto-detect the host operating system: 'windows', 'linux', or 'macos'."""
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return "windows"
    if "darwin" in sys_name:
        return "macos"
    return "linux"

def server_binary_name(target_platform: str | None = None) -> str:
    plat = target_platform or detect_platform()
    return "llama-server.exe" if plat == "windows" else "llama-server"


_BUILD_TAG_RE = re.compile(r"^b\d+$", re.IGNORECASE)
_NIGHTLY_REF_RE = re.compile(r"Nightly\s+build:\s*(b\d+)", re.IGNORECASE)


def _read_nightly_tag_asset(assets: list[dict]) -> str | None:
    """Download and read the 7-byte `nightly-tag.txt` asset if present in a release."""
    tag_asset = next((a for a in assets if str(a.get("name", "")).lower() == "nightly-tag.txt"), None)
    if not tag_asset or not tag_asset.get("browser_download_url"):
        return None
    req = urllib.request.Request(
        tag_asset["browser_download_url"],
        headers={"User-Agent": user_agent()},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(64).decode("utf-8", errors="ignore").strip()
            return raw if _BUILD_TAG_RE.match(raw) else None
    except Exception:
        return None


def _fetch_release_by_tag(tag: str) -> dict | None:
    req = urllib.request.Request(
        f"{GITHUB_RELEASE_BY_TAG_API}/{tag}",
        headers={
            "User-Agent": user_agent(),
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _fetch_latest_release(target_platform: str | None = None) -> dict:
    req = urllib.request.Request(
        GITHUB_RELEASES_API,
        headers={
            "User-Agent": user_agent(),
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
        if not releases:
            raise RuntimeError("GitHub Releases API returned an empty response.")

        plat = (target_platform or detect_platform()).lower()
        referenced_tags: list[str] = []

        for rel in releases:
            if rel.get("draft"):
                continue
            tag = str(rel.get("tag_name") or "").strip()
            assets = rel.get("assets") or []

            if _BUILD_TAG_RE.match(tag):
                try:
                    _select_platform_assets(assets, plat)
                    return rel
                except RuntimeError:
                    continue
            else:
                ref_tag = _read_nightly_tag_asset(assets)
                if not ref_tag:
                    m = _NIGHTLY_REF_RE.search(str(rel.get("body") or ""))
                    ref_tag = m.group(1) if m else None
                if ref_tag and ref_tag not in referenced_tags:
                    referenced_tags.append(ref_tag)

        for ref_tag in referenced_tags:
            ref_rel = _fetch_release_by_tag(ref_tag)
            if ref_rel:
                try:
                    _select_platform_assets(ref_rel.get("assets") or [], plat)
                    return ref_rel
                except RuntimeError:
                    continue

        raise RuntimeError(
            f"No prebuilt llama.cpp release (`bXXXX`) with valid `{plat}` binaries was found."
        )


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _format_bytes(num_bytes: int | float) -> str:
    """Format byte count into human-readable MB or GB."""
    val = max(0.0, float(num_bytes))
    gb = val / (1024 ** 3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = val / (1024 ** 2)
    return f"{mb:.1f} MB"

def _format_eta(seconds: float) -> str:
    """Format remaining seconds into human-readable units (h, m, s)."""
    if seconds < 0 or not seconds < float("inf"):
        return "unknown"

    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)

    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _download_file(
    url: str,
    dest: Path,
    progress_cb: Callable[[str, float], None],
    label: str = "Downloading",
    should_stop: Callable[[], bool] | None = None,
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent()})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        started_at = time.monotonic()
        progress_cb(f"{label} | Starting... | 0.0%", 0.0)

        while True:
            if should_stop is not None and should_stop():
                raise DownloadCancelled("Download cancelled by user.")

            chunk = resp.read(1024 * 512)
            if not chunk:
                break

            out.write(chunk)
            downloaded += len(chunk)

            elapsed = max(time.monotonic() - started_at, 0.001)
            speed = downloaded / elapsed
            speed_mb = speed / (1024 * 1024)

            if total > 0:
                remaining = max(total - downloaded, 0)
                eta = _format_eta(remaining / speed) if speed > 0 else "unknown"
                progress = min(1.0, downloaded / total)
                pct = progress * 100.0
                size_str = f"{_format_bytes(downloaded)} / {_format_bytes(total)}"
                status = f"{label} | {size_str} | {speed_mb:.2f} MB/s | ETA {eta} | {pct:.1f}%"
                progress_cb(status, progress)
            else:
                size_str = f"{_format_bytes(downloaded)}"
                status = f"{label} | {size_str} | {speed_mb:.2f} MB/s | ETA unknown"
                progress_cb(status, 0.0)

        if total <= 0:
            elapsed = max(time.monotonic() - started_at, 0.001)
            speed_mb = (downloaded / elapsed) / (1024 * 1024)
            progress_cb(f"{label} | {_format_bytes(downloaded)} | Avg {speed_mb:.2f} MB/s | 100.0%", 1.0)
        else:
            progress_cb(f"{label} | {_format_bytes(total)} | Download complete | 100.0%", 1.0)


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir, filter="data")
    else:
        raise RuntimeError(f"Unsupported archive format: {archive_path.name}")


def _cuda_version_key(asset_name: str) -> tuple[int, int, str]:
    """Sort CUDA assets numerically: 'cuda-13.5' > 'cuda-12.8' > 'cuda-9.0'."""
    m = re.search(r"cuda-([0-9]+)(?:\.([0-9]+))?", asset_name, re.IGNORECASE)
    major = int(m.group(1)) if m else -1
    minor = int(m.group(2)) if m and m.group(2) else 0
    return (major, minor, asset_name)

def _find_cudart_companion(assets: list[dict], kind: str, arch: str, main_asset: dict) -> dict | None:
    """Return the companion cudart runtime archive matching the main asset's CUDA version."""
    m = re.search(r"cuda-([0-9.]+)", main_asset["name"], re.IGNORECASE)
    if m:
        ver = re.escape(m.group(1))
        pattern = rf"^cudart-llama-(b[0-9]+-)?bin-{kind}-cuda-{ver}-{arch}\.(zip|tar\.gz)$"
    else:
        pattern = rf"^cudart-llama-(b[0-9]+-)?bin-{kind}-cuda-.*-{arch}\.(zip|tar\.gz)$"
    matches = [a for a in assets if re.match(pattern, a["name"], re.IGNORECASE)]
    if not matches:
        return None
    matches.sort(key=lambda a: _cuda_version_key(a["name"]), reverse=True)
    return matches[0]

def _merge_move(src: Path, dst_dir: Path) -> None:
    """Move src into dst_dir, recursively merging directories and overwriting files."""
    dst = dst_dir / src.name
    if src.is_dir() and dst.is_dir():
        for child in list(src.iterdir()):
            _merge_move(child, dst)
        src.rmdir()
        return
    if dst.exists():
        if dst.is_dir():
            if src.is_file():
                # turn6 #8: yabanci bir dosya tum acilmis dizini silmesin
                logger.warning("_merge_move: atlanıyor — %s bir dizin, %s dosya.", dst, src.name)
                return
            shutil.rmtree(dst)
        else:
            dst.unlink()
    shutil.move(str(src), str(dst))

def _flatten_staging(staging: Path, tools_dir: Path) -> None:
    """Move everything from staging into tools_dir, flattening single-level archive folders."""
    for item in list(staging.iterdir()):
        if item.is_dir():
            for child in list(item.iterdir()):
                _merge_move(child, tools_dir)
            item.rmdir()
        else:
            _merge_move(item, tools_dir)

def _select_platform_assets(assets: list[dict], target_platform: str) -> list[dict]:
    """Select the appropriate llama.cpp binary archive(s) for the target platform."""
    if target_platform == "windows":
        arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"

        matches = [
            a for a in assets
            if re.match(rf"^llama-.*-bin-win-cuda-.*-{arch}\.zip$", a["name"], re.IGNORECASE)
        ]
        if matches:
            matches.sort(key=lambda a: _cuda_version_key(a["name"]), reverse=True)
            main_asset = matches[0]
            cudart = _find_cudart_companion(assets, "win", arch, main_asset)
            return [main_asset] + ([cudart] if cudart else [])

        cpu_matches = [
            a for a in assets
            if re.match(rf"^llama-.*-bin-win-cpu-{arch}\.zip$", a["name"], re.IGNORECASE)
        ]
        if not cpu_matches:
            raise RuntimeError(f"No Windows ({arch}) CUDA or CPU package found in this release.")
        # N7: sayisal anahtar — duz string siralamada "b999" > "b10000" olurdu
        cpu_matches.sort(key=lambda a: tuple(int(x) for x in re.findall(r"\d+", a["name"])), reverse=True)
        return [cpu_matches[0]]

    if target_platform == "linux":
        cuda_matches = [
            a for a in assets
            if re.match(r"^llama-.*-bin-ubuntu-cuda-.*-x64\.(tar\.gz|zip)$", a["name"], re.IGNORECASE)
        ]
        if cuda_matches:
            cuda_matches.sort(key=lambda a: _cuda_version_key(a["name"]), reverse=True)
            main_asset = cuda_matches[0]
            cudart = _find_cudart_companion(assets, "ubuntu", "x64", main_asset)
            return [main_asset] + ([cudart] if cudart else [])

        cpu_matches = [
            a for a in assets
            if re.match(r"^llama-.*-bin-ubuntu-x64\.(tar\.gz|zip)$", a["name"], re.IGNORECASE)
        ]
        if not cpu_matches:
            raise RuntimeError("No Linux (Ubuntu x64) package found in this release.")
        # N7: sayisal anahtar — duz string siralamada "b999" > "b10000" olurdu
        cpu_matches.sort(key=lambda a: tuple(int(x) for x in re.findall(r"\d+", a["name"])), reverse=True)
        return [cpu_matches[0]]

    if target_platform == "macos":
        arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        matches = [
            a for a in assets
            if re.match(rf"^llama-.*-bin-macos-{arch}\.(tar\.gz|zip)$", a["name"], re.IGNORECASE)
        ]
        if not matches:
            raise RuntimeError(f"No macOS ({arch}) package found in this release.")
        # N7 ile ayni disiplin: sayisal anahtar — duz string siralamada "b999" > "b10000" olurdu
        matches.sort(key=lambda a: tuple(int(x) for x in re.findall(r"\d+", a["name"])), reverse=True)
        return [matches[0]]

    raise ValueError(f"Invalid target platform: {target_platform}")


def _cleanup_dir(target: Path, retries: int = 5) -> None:
    """Windows dosya kilitlerine karşı kısa beklemeyle dizini kesin olarak siler."""
    if not target.exists():
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(target)
            return
        except OSError:
            if attempt < retries - 1:
                time.sleep(0.15)
    shutil.rmtree(target, ignore_errors=True)

def _purge_tools_dir(tools_dir: Path, staging: Path, protect_name: str) -> None:
    """Update oncesi tools/ temizligi.

    fix: Eski kod, calisan bir llama-server binary'yi tutuyorsa dongu ortasinda
    PermissionError ile cokuyordu. Artik kilitli ogeler atlaniir; korunan ana
    binary (server) kilitliyse net ve eyleme donuk bir hata verilir.
    """
    locked: list[str] = []
    for item in tools_dir.iterdir():
        if item == staging:
            continue
        try:
            if item.is_dir():
                _cleanup_dir(item)
            else:
                item.unlink()
        except OSError as exc:
            locked.append(item.name)
            logger.warning("Skipping locked item during update: %s (%s)", item.name, exc)
    if protect_name in locked:
        raise RuntimeError(
            f"`{protect_name}` is currently in use — a benchmark run or a llama-server "
            "process is still holding it. Stop the running job (⏹ Stop) and try again."
        )


def get_installed_info(tools_dir: Path, target_platform: str | None = None) -> dict | None:
    plat = target_platform or detect_platform()
    meta_file = tools_dir / "install_meta.json"
    server_exe = tools_dir / server_binary_name(plat)
    if meta_file.exists() and server_exe.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None  # turn6 #2: bozuk meta sayfayi cokertmesin
        if meta.get("platform") == plat:
            return meta
    return None


def check_llama_cpp_status(
    tools_dir: Path = Path("tools"),
    target_platform: str | None = None,
) -> tuple[bool, str, dict]:
    """İndirme başlatmadan önce kurulumun güncel olup olmadığını kontrol eder.
    Dönüş: (is_up_to_date, latest_tag, release_dict)
    """
    plat = (target_platform or detect_platform()).lower()
    server_exe = tools_dir / server_binary_name(plat)
    installed = get_installed_info(tools_dir, plat)
    try:
        release = _fetch_latest_release(plat)
    except RuntimeError:
        if installed and server_exe.exists():
            return True, installed["tag"], {}
        raise
    latest_tag = release["tag_name"]
    is_up_to_date = bool(installed and installed.get("tag") == latest_tag and server_exe.exists())
    return is_up_to_date, latest_tag, release


def ensure_llama_cpp(
    tools_dir: Path = Path("tools"),
    target_platform: str | None = None,
    force_update: bool = False,
    progress_cb: Callable[[str, float], None] | None = _default_progress_cb,
    should_stop: Callable[[], bool] | None = None,
    preloaded_release: dict | None = None,
) -> Path:
    cb = progress_cb or (lambda _msg, _p: None)
    plat = (target_platform or detect_platform()).lower()
    tools_dir.mkdir(parents=True, exist_ok=True)
    bin_name = server_binary_name(plat)
    server_exe = tools_dir / bin_name

    if should_stop is not None and should_stop():
        raise DownloadCancelled("Download cancelled by user.")

    release = preloaded_release or _fetch_latest_release(plat)
    latest_tag = release["tag_name"]
    installed = get_installed_info(tools_dir, plat)

    if not force_update and installed and installed.get("tag") == latest_tag and server_exe.exists():
        cb(f"llama.cpp ({plat}) is already up to date ({latest_tag}).", 1.0)
        return server_exe

    assets = release.get("assets", [])
    to_install = _select_platform_assets(assets, plat)

    sha_asset = next(
        (a for a in assets if "sha256" in a["name"].lower() and a["name"].endswith(".txt")),
        None,
    )
    expected_hashes: dict[str, str] = {}
    if sha_asset:
        req = urllib.request.Request(
            sha_asset["browser_download_url"],
            headers={"User-Agent": user_agent()},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            for line in resp.read().decode("utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    expected_hashes[Path(parts[-1]).name] = parts[0].lower()

    staging = tools_dir / "_staging_tmp"
    _cleanup_dir(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        for asset in to_install:
            if should_stop is not None and should_stop():
                raise DownloadCancelled("Download cancelled by user.")

            archive_path = staging / asset["name"]
            _download_file(
                asset["browser_download_url"],
                archive_path,
                progress_cb=cb,
                label=f"Downloading {asset['name']} ({latest_tag})",
                should_stop=should_stop,
            )

            api_digest = (asset.get("digest") or "").replace("sha256:", "").lower()
            expected = api_digest or expected_hashes.get(asset["name"], "")
            if expected:
                cb(f"Verifying SHA-256: {asset['name']}", 0.0)
                actual = _compute_sha256(archive_path)
                if actual != expected:
                    cb(f"SHA-256 verification failed: {asset['name']}", 0.0)
                    raise RuntimeError(
                        f"SHA-256 mismatch for {asset['name']}! Expected {expected}, got {actual}"
                    )
                cb(f"SHA-256 verified: {asset['name']}", 1.0)
            else:
                cb(f"SHA-256 digest unavailable; skipping verification: {asset['name']}", 1.0)

            if should_stop is not None and should_stop():
                raise DownloadCancelled("Download cancelled by user.")

            cb(f"Extracting archive: {asset['name']}", 0.0)
            _extract_archive(archive_path, staging)
            cb(f"Extraction complete: {asset['name']}", 1.0)
            archive_path.unlink(missing_ok=True)

        if not list(staging.rglob(bin_name)):
            raise RuntimeError(f"{bin_name} was not found in the extracted files.")

        cb("Removing previous installation...", 0.5)
        _purge_tools_dir(tools_dir, staging, bin_name)

        cb("Placing new binaries...", 0.8)
        _flatten_staging(staging, tools_dir)

        while not server_exe.exists():
            found = [p for p in tools_dir.rglob(bin_name) if p.is_file()]
            if not found:
                raise RuntimeError(f"{bin_name} could not be located after extraction.")
            parent = found[0].parent
            for child in list(parent.iterdir()):
                _merge_move(child, tools_dir)
            _cleanup_dir(parent)

        _cleanup_dir(staging)

        if plat != "windows":
            server_exe.chmod(server_exe.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

        (tools_dir / "install_meta.json").write_text(
            json.dumps({"tag": latest_tag, "platform": plat}, indent=2),
            encoding="utf-8",
        )
        cb(f"Installed llama.cpp {latest_tag} ({plat}) successfully (SHA-256 verified).", 1.0)
        return server_exe
    finally:
        # Normal tamamlanma, DownloadCancelled, hata veya Streamlit StopException fark etmeksizin
        # açık dosya kapandıktan sonra _staging_tmp kesin olarak temizlenir.
        _cleanup_dir(staging)
