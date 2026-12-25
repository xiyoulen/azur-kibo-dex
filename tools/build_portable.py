"""构建星临图志助手 Windows 便携包（生成 `azur-kibo-dex.zip` 与 `azur-kibo-dex.sha256.txt`，无缝兼容旧版 1.0.x 在线热更新）。"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_NAME = "星临图志助手"
ARCHIVE_NAME = "azur-kibo-dex"


def main() -> None:
    parser = argparse.ArgumentParser(description="生成星临图志助手 Windows 便携包")
    parser.add_argument("--output-dir", type=Path, required=True, help="放置 ZIP 和 SHA-256 校验文件的目录")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="azur-portable-") as directory:
        temp = Path(directory)
        dist = temp / "dist"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                "--noconfirm",
                "--workpath",
                str(temp / "work"),
                "--distpath",
                str(dist),
                str(ROOT_DIR / "tools" / "portable.spec"),
            ],
            cwd=ROOT_DIR,
            check=True,
        )
        project = dist / APP_NAME
        (project / "以管理员身份运行星临图志助手.exe以使用工具.txt").write_bytes(b"")
        with TemporaryDirectory(prefix=".azur-archive-", dir=output) as staging:
            staged = Path(shutil.make_archive(str(Path(staging) / ARCHIVE_NAME), "zip", dist, APP_NAME))
            with staged.open("rb") as file:
                checksum = hashlib.file_digest(file, "sha256").hexdigest()
            staged_checksum = staged.with_name(f"{ARCHIVE_NAME}.sha256.txt")
            staged_checksum.write_text(f"{checksum}  {staged.name}\n", encoding="utf-8")
            archive = staged.replace(output / staged.name)
            staged_checksum.replace(output / staged_checksum.name)
    print(archive)


if __name__ == "__main__":
    main()
