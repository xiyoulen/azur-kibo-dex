import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
import zipfile

from core.updater import (
    ASSET_NAME,
    EXE_NAME,
    UpdateInfo,
    build_apply_script,
    check_for_update,
    download_and_stage_update,
    is_newer_version,
    parse_version,
)


class UpdaterTests(unittest.TestCase):
    def test_version_comparison(self):
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        self.assertTrue(is_newer_version("v1.0.1", "1.0.0"))
        self.assertTrue(is_newer_version("v1.10.0", "1.2.0"))
        self.assertFalse(is_newer_version("v1.0.0", "1.0.0"))
        self.assertFalse(is_newer_version("1.0", "1.0.0"))
        self.assertFalse(is_newer_version("0.9.9", "1.0.0"))

    def test_check_for_update_handles_no_release_404(self):
        err = HTTPError("https://api.github.com/...", 404, "Not Found", {}, None)
        with patch("core.updater._http_get_bytes", side_effect=err):
            info = check_for_update(current_version="1.0.0")
        self.assertFalse(info.has_update)
        self.assertEqual(info.latest_version, "1.0.0")

    def test_check_for_update_parses_release_assets(self):
        payload = {
            "tag_name": "v1.1.0",
            "html_url": "https://github.com/xiyoulen/azur-kibo-dex/releases/tag/v1.1.0",
            "body": "修复若干问题",
            "assets": [
                {"name": ASSET_NAME, "browser_download_url": "https://example.com/app.zip"},
                {"name": f"{ASSET_NAME}.sha256", "browser_download_url": "https://example.com/app.zip.sha256"},
            ],
        }
        with patch("core.updater._http_get_bytes", return_value=json.dumps(payload).encode("utf-8")):
            info = check_for_update(current_version="1.0.0")
        self.assertTrue(info.has_update)
        self.assertEqual(info.latest_version, "1.1.0")
        self.assertEqual(info.asset_url, "https://example.com/app.zip")
        self.assertEqual(info.checksum_url, "https://example.com/app.zip.sha256")
        self.assertEqual(info.notes, "修复若干问题")

    def test_download_and_stage_verifies_sha256_and_extracts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src_zip = root / "sample.zip"
            with zipfile.ZipFile(src_zip, "w") as zf:
                zf.writestr(f"星临图志助手/{EXE_NAME}", b"fake-exe")
                zf.writestr("星临图志助手/_internal/mod.dll", b"fake-dll")
            zip_bytes = src_zip.read_bytes()
            good_sha = hashlib.sha256(zip_bytes).hexdigest()

            def fake_download(url, dest, **kwargs):
                if url.endswith(".sha256"):
                    dest.write_text(f"{good_sha}  {ASSET_NAME}\n", encoding="utf-8")
                else:
                    dest.write_bytes(zip_bytes)

            info = UpdateInfo(
                current_version="1.0.0",
                latest_version="1.1.0",
                has_update=True,
                release_url="https://example.com/r",
                asset_url="https://example.com/app.zip",
                checksum_url="https://example.com/app.zip.sha256",
            )
            install_dir = root / "install"
            install_dir.mkdir()
            with patch("core.updater._download_with_mirrors", side_effect=fake_download):
                staged = download_and_stage_update(info, install_dir=install_dir)
            self.assertTrue((staged / EXE_NAME).is_file())
            self.assertTrue((staged / "_internal" / "mod.dll").is_file())

            # Bad SHA-256 must fail loudly
            def bad_download(url, dest, **kwargs):
                if url.endswith(".sha256"):
                    dest.write_text("0" * 64 + f"  {ASSET_NAME}\n", encoding="utf-8")
                else:
                    dest.write_bytes(zip_bytes)

            with patch("core.updater._download_with_mirrors", side_effect=bad_download):
                with self.assertRaises(RuntimeError):
                    download_and_stage_update(info, install_dir=install_dir)

    def test_apply_script_preserves_user_data(self):
        script = build_apply_script(
            install_dir=Path(r"D:\app"),
            staged_app_dir=Path(r"D:\app\.update_staging\extracted\星临图志助手"),
            pid=12345,
        )
        self.assertIn("$_.Name -eq 'user_data'", script)
        self.assertIn("_internal.update_bak", script)
        self.assertIn("Start-Process", script)


if __name__ == "__main__":
    unittest.main()
