"""软件内检查更新、SHA-256 可选校验下载与便携版原地替换重启（完整保留 user_data）。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

logger = logging.getLogger("azur.updater")

APP_VERSION = "2.0.1"
GITHUB_REPO = "xiyoulen/azur-kibo-dex"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases"
ASSET_NAME = "azur-kibo-dex.zip"
CHECKSUM_ASSET_NAME = "azur-kibo-dex.sha256.txt"
EXE_NAME = "星临图志助手.exe"
DOWNLOAD_MIRRORS: tuple[str, ...] = (
    "",
    "https://gh-proxy.com/",
    "https://ghfast.top/",
)
USER_AGENT = f"AzurKiboDex/{APP_VERSION}"


@dataclass(frozen=True)
class UpdateInfo:
    current_version: str
    latest_version: str
    has_update: bool
    release_url: str
    notes: str = ""
    asset_url: str = ""
    checksum_url: str = ""
    message: str = ""


def parse_version(raw: str) -> tuple[int, ...]:
    cleaned = str(raw or "").strip().lstrip("vV")
    nums = [int(part) for part in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote: str, current: str = APP_VERSION) -> bool:
    r = parse_version(remote)
    c = parse_version(current)
    width = max(len(r), len(c))
    return (r + (0,) * (width - len(r))) > (c + (0,) * (width - len(c)))


def can_auto_update() -> bool:
    """仅打包后的便携版 EXE 支持原地替换重启；源码运行可直接跳转发布页或通过 git 更新。"""
    return bool(getattr(sys, "frozen", False))


def get_install_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _http_get_bytes(url: str, *, timeout: float = 8.0, accept: str = "*/*") -> bytes:
    try:
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except HTTPError:
        raise
    except Exception as urllib_exc:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [
                    "curl.exe",
                    "-s",
                    "-L",
                    "--fail",
                    "--max-time",
                    str(max(5, int(round(timeout)))),
                    "-A",
                    USER_AGENT,
                    "-H",
                    f"Accept: {accept}",
                    url,
                ],
                capture_output=True,
                creationflags=flags,
                timeout=timeout + 4.0,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except Exception:
            pass
        raise urllib_exc


def check_for_update(
    *,
    current_version: str = APP_VERSION,
    api_url: str = RELEASES_API_URL,
    timeout: float = 8.0,
) -> UpdateInfo:
    try:
        raw = _http_get_bytes(api_url, timeout=timeout, accept="application/vnd.github+json")
        payload = json.loads(raw.decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return UpdateInfo(
                current_version=current_version,
                latest_version=current_version,
                has_update=False,
                release_url=RELEASES_PAGE_URL,
                message=f"当前版本 v{current_version}（仓库暂未发布线上发行版）。",
            )
        raise RuntimeError(f"检查更新失败（HTTP {exc.code}），请稍后重试或前往发布页查看。") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("无法连接 GitHub 检查更新，请检查网络或前往发布页查看。") from exc

    tag = str(payload.get("tag_name") or "").strip()
    latest_clean = tag.lstrip("vV") or current_version
    release_url = str(payload.get("html_url") or RELEASES_PAGE_URL).strip()
    notes = str(payload.get("body") or "").strip()

    asset_url = ""
    checksum_url = ""
    fallback_zip = ""
    for asset in payload.get("assets") or []:
        name = str(asset.get("name") or "")
        dl_url = str(asset.get("browser_download_url") or "")
        if not dl_url:
            continue
        if name == ASSET_NAME:
            asset_url = dl_url
        elif name == CHECKSUM_ASSET_NAME or name.endswith(".sha256") or name.endswith(".sha256.txt"):
            checksum_url = dl_url
        elif name.endswith(".zip") and not fallback_zip:
            fallback_zip = dl_url
    if not asset_url:
        asset_url = fallback_zip

    newer = is_newer_version(latest_clean, current_version)
    msg = (
        f"发现新版本 v{latest_clean}（当前 v{current_version}）。"
        if newer
        else f"当前已是最新版本（v{current_version}）。"
    )
    return UpdateInfo(
        current_version=current_version,
        latest_version=latest_clean,
        has_update=newer,
        release_url=release_url,
        notes=notes,
        asset_url=asset_url,
        checksum_url=checksum_url,
        message=msg,
    )


def _download_with_mirrors(
    url: str,
    dest: Path,
    *,
    mirrors: tuple[str, ...] = DOWNLOAD_MIRRORS,
    timeout: float = 20.0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    last_error: Exception | None = None
    for prefix in mirrors:
        candidate = f"{prefix}{url}" if prefix else url
        try:
            req = Request(candidate, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with dest.open("wb") as out:
                    while True:
                        chunk = resp.read(128 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded, total)
            return
        except Exception as exc:
            last_error = exc
            logger.warning("下载更新失败，尝试下一镜像线路。url=%s err=%s", candidate, exc)
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"下载更新包失败，请检查网络或前往发布页手动下载。（{last_error}）")


def _parse_sha256_text(text: str) -> str:
    match = re.search(r"\b([0-9a-fA-F]{64})\b", text or "")
    if not match:
        raise RuntimeError("校验文件格式无效，无法验证更新包完整性。")
    return match.group(1).lower()


def _verify_sha256(file_path: Path, expected_hex: str) -> None:
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(256 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != expected_hex.lower():
        raise RuntimeError("更新包 SHA-256 校验未通过，文件可能损坏，已取消更新。")


def _locate_extracted_app_root(extracted_dir: Path) -> Path:
    if (extracted_dir / EXE_NAME).is_file():
        return extracted_dir
    for child in extracted_dir.iterdir():
        if child.is_dir() and (child / EXE_NAME).is_file():
            return child
    raise RuntimeError(f"更新包中未找到 {EXE_NAME}，已取消更新。")


def download_and_stage_update(
    info: UpdateInfo,
    *,
    install_dir: Path | None = None,
    mirrors: tuple[str, ...] = DOWNLOAD_MIRRORS,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    if not info.asset_url:
        raise RuntimeError("新版本未附带便携版压缩包，请前往发布页手动下载。")
    target_dir = install_dir or get_install_dir()
    staging_root = target_dir / ".update_staging"
    shutil.rmtree(staging_root, ignore_errors=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    zip_path = staging_root / ASSET_NAME
    _download_with_mirrors(info.asset_url, zip_path, mirrors=mirrors, progress_cb=progress_cb)

    if info.checksum_url:
        sha_path = staging_root / CHECKSUM_ASSET_NAME
        _download_with_mirrors(info.checksum_url, sha_path, mirrors=mirrors, timeout=12.0)
        expected = _parse_sha256_text(sha_path.read_text(encoding="utf-8", errors="ignore"))
        _verify_sha256(zip_path, expected)

    extracted_dir = staging_root / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)
    return _locate_extracted_app_root(extracted_dir)


def build_apply_script(
    *,
    install_dir: Path,
    staged_app_dir: Path,
    pid: int,
    exe_name: str = EXE_NAME,
    relaunch: bool = True,
) -> str:
    staging_root = install_dir / ".update_staging"
    install_s = str(install_dir).replace("'", "''")
    staged_s = str(staged_app_dir).replace("'", "''")
    staging_s = str(staging_root).replace("'", "''")
    exe_s = exe_name.replace("'", "''")
    relaunch_block = (
        "if (Test-Path $exePath) {\n"
        "    try {\n"
        "        Start-Process -FilePath $exePath -WorkingDirectory $installDir\n"
        "    } catch {\n"
        "        try {\n"
        "            $psi = New-Object System.Diagnostics.ProcessStartInfo($exePath)\n"
        "            $psi.WorkingDirectory = $installDir\n"
        "            $psi.UseShellExecute = $false\n"
        "            [void][System.Diagnostics.Process]::Start($psi)\n"
        "        } catch {}\n"
        "    }\n"
        "}"
        if relaunch
        else "# skip relaunch"
    )
    return f"""$ErrorActionPreference = 'Stop'
$installDir = '{install_s}'
$stagedDir = '{staged_s}'
$stagingRoot = '{staging_s}'
$exePath = Join-Path $installDir '{exe_s}'

for ($i = 0; $i -lt 40; $i++) {{
    if (-not (Get-Process -Id {int(pid)} -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 500
}}

$oldInternal = Join-Path $installDir '_internal'
$bakInternal = Join-Path $installDir '_internal.update_bak'
$newInternal = Join-Path $stagedDir '_internal'

if (Test-Path $bakInternal) {{ Remove-Item -Recurse -Force $bakInternal -ErrorAction SilentlyContinue }}
if (Test-Path $newInternal) {{
    if (Test-Path $oldInternal) {{
        for ($r = 0; $r -lt 15; $r++) {{
            try {{
                Move-Item -Force $oldInternal $bakInternal
                break
            }} catch {{
                if ($r -ge 14) {{ throw }}
                Start-Sleep -Milliseconds 400
            }}
        }}
    }}
    try {{
        Move-Item -Force $newInternal $oldInternal
    }} catch {{
        if ((Test-Path $bakInternal) -and (-not (Test-Path $oldInternal))) {{
            Move-Item -Force $bakInternal $oldInternal -ErrorAction SilentlyContinue
        }}
        throw
    }}
}}

Get-ChildItem -Path $stagedDir -Force | ForEach-Object {{
    if ($_.Name -eq '_internal' -or $_.Name -eq 'user_data') {{ return }}
    $dest = Join-Path $installDir $_.Name
    for ($r = 0; $r -lt 15; $r++) {{
        try {{
            if ($_.PSIsContainer) {{
                Copy-Item -Recurse -Force $_.FullName $dest
            }} else {{
                Copy-Item -Force $_.FullName $dest
            }}
            break
        }} catch {{
            if ($r -ge 14) {{ throw }}
            Start-Sleep -Milliseconds 400
        }}
    }}
}}

Remove-Item -Recurse -Force $bakInternal -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $stagingRoot -ErrorAction SilentlyContinue
{relaunch_block}
Remove-Item -Force $MyInvocation.MyCommand.Path -ErrorAction SilentlyContinue
"""


def launch_windows_updater(
    *,
    install_dir: Path,
    staged_app_dir: Path,
    pid: int | None = None,
    exe_name: str = EXE_NAME,
    relaunch: bool = True,
) -> Path:
    script_text = build_apply_script(
        install_dir=install_dir,
        staged_app_dir=staged_app_dir,
        pid=os.getpid() if pid is None else pid,
        exe_name=exe_name,
        relaunch=relaunch,
    )
    fd, raw_path = tempfile.mkstemp(prefix="azur_apply_update_", suffix=".ps1")
    script_path = Path(raw_path)
    with os.fdopen(fd, "w", encoding="utf-8-sig") as handle:
        handle.write(script_text)

    # 注意：Windows 下 powershell.exe (.NET ConsoleHost) 需要伪控制台句柄，使用 DETACHED_PROCESS 会直接空退不执行脚本；
    # 必须使用 CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW，并将 cwd 切到系统临时目录避免占用安装目录句柄。
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
        ],
        cwd=tempfile.gettempdir(),
        creationflags=creationflags,
        close_fds=True,
    )
    return script_path
