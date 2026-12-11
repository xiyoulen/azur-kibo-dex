import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from core import user_data
from core.image_files import read_image, write_image


class UserDataTests(unittest.TestCase):
    def test_image_cache_supports_windows_paths_with_chinese_names(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "用户数据"
            folder.mkdir()
            file = folder / "奇波.png"
            sprite = np.full((2, 2, 4), (50, 100, 200, 255), dtype=np.uint8)

            write_image(file, sprite)

            np.testing.assert_array_equal(read_image(file, cv2.IMREAD_UNCHANGED), sprite)

    def test_first_launch_migrates_legacy_files_even_if_log_directory_exists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "user_data"
            (profile / "logs").mkdir(parents=True)
            (root / "data").mkdir()
            (root / "config.json").write_text('{"team_preset_number":8}', encoding="utf-8")
            progress = root / "data" / "dex_status.json"
            progress.write_text('{"records":{"1":{}}}', encoding="utf-8")
            sprites = root / "assets" / "pixel_sprites" / "auto_dex"
            sprites.mkdir(parents=True)
            (sprites / "NO_1.png").write_bytes(b"old sprite")

            with patch.multiple(user_data, APP_DIR=root, USER_DIR=profile):
                user_data.prepare_user_data()
                user_data.prepare_user_data()

            self.assertEqual((profile / "config.json").read_bytes(), (root / "config.json").read_bytes())
            self.assertEqual((profile / "data" / "dex_status.json").read_bytes(), progress.read_bytes())
            self.assertEqual((profile / "auto_dex" / "NO_1.png").read_bytes(), b"old sprite")

    def test_import_from_portable_folder_preserves_existing_profile_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "old"
            old_data = old / "用户数据"
            new_data = root / "new" / "user_data"
            (old_data / "data").mkdir(parents=True)
            new_data.mkdir(parents=True)
            (old_data / "config.json").write_text("old settings", encoding="utf-8")
            (old_data / "data" / "dex_status.json").write_text("old progress", encoding="utf-8")
            (new_data / "config.json").write_text("new settings", encoding="utf-8")

            result = user_data.migrate_user_data(old, new_data)

            self.assertEqual(result, [new_data / "data" / "dex_status.json"])
            self.assertEqual((new_data / "config.json").read_text(encoding="utf-8"), "new settings")
            self.assertEqual((new_data / "data" / "dex_status.json").read_text(encoding="utf-8"), "old progress")
            self.assertEqual((old_data / "config.json").read_text(encoding="utf-8"), "old settings")
