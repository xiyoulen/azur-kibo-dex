import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

import win32con

import numpy as np

from core.capture import GameCapture, WindowRect
from core.progress_overlay import ProgressOverlay


class CaptureOverlayTests(unittest.TestCase):
    def test_refresh_restores_overlay_behind_the_game_without_a_layout_change(self):
        overlay = ProgressOverlay.__new__(ProgressOverlay)
        overlay._game_hwnd = 42
        overlay._status = {"phase": "扫描图鉴"}
        overlay._painted_status = overlay._status
        overlay._suppressed = False
        overlay._layout = (18, 108, 410, 90)
        rect = WindowRect(42, "Game", 0, 0, 2560, 1440)

        with (
            patch.object(GameCapture, "get_window_rect", return_value=rect),
            patch("win32gui.GetForegroundWindow", return_value=42),
            patch("win32gui.GetWindowLong", return_value=win32con.WS_EX_TOPMOST),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.GetWindow", return_value=0),
            patch("win32gui.SetWindowPos") as set_position,
            patch("win32gui.InvalidateRect"),
        ):
            overlay._refresh(73)

        set_position.assert_called_once_with(
            73, win32con.HWND_TOPMOST, 18, 108, 410, 90,
            win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW | win32con.SWP_NOOWNERZORDER,
        )

    def test_only_desktop_fallback_hides_the_progress_overlay(self):
        capture = GameCapture.__new__(GameCapture)
        capture._hwnd = 42
        rect = WindowRect(42, "Game", 0, 0, 2560, 1440)
        capture.get_window_rect = Mock(return_value=rect)
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        order = []

        @contextmanager
        def hide():
            order.append("hide")
            try:
                yield
            finally:
                order.append("restore")

        def desktop(_):
            order.append("desktop")
            return frame

        capture.progress_overlay = Mock(hide_for_desktop_capture=hide)
        capture._grab_desktop = Mock(side_effect=desktop)
        capture._grab_print_window = Mock(side_effect=[frame, None])

        self.assertIs(capture.grab()[0], frame)
        self.assertEqual(order, [])
        self.assertIs(capture.grab()[0], frame)
        self.assertEqual(order, ["hide", "desktop", "restore"])
