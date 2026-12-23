"""Windows interactive app: one running GUI per Windows logon session.
The OS releases the mutex even if a previous process crashes. Headless runs
and CLI invocations do not use it."""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

MUTEX_NAME = r"Local\YamoonAIDetector_GUI"
APP_TITLE = "글탐정 · 야문 AI 문장 판독기"


class Instance:
    def __init__(self, name=MUTEX_NAME):
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k32.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
        self.k32.CreateMutexW.restype = wintypes.HANDLE
        self.k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.k32.WaitForSingleObject.restype = wintypes.DWORD
        self.k32.ReleaseMutex.argtypes = (wintypes.HANDLE,)
        self.k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.handle = self.k32.CreateMutexW(None, False, name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.owned = False

    def try_acquire(self, timeout=0):
        if self.owned:
            return True
        result = self.k32.WaitForSingleObject(self.handle, timeout)
        if result in (0, 0x80):     # WAIT_OBJECT_0 / WAIT_ABANDONED
            self.owned = True
            return True
        if result == 0x102:        # WAIT_TIMEOUT
            return False
        raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            if self.owned:
                self.k32.ReleaseMutex(self.handle)
            self.k32.CloseHandle(self.handle)
            self.handle = None
            self.owned = False


def is_app_title(title: str) -> bool:
    """판독기 앱 창의 제목인지. 사용설명서도 같은 이름으로 시작하므로 구별한다."""
    return title.startswith(APP_TITLE) and "사용 설명서" not in title


def find_window():
    """Find the dedicated browser window, including minimized windows."""
    u = ctypes.WinDLL("user32", use_last_error=True)
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    u.EnumWindows.argtypes = (callback, wintypes.LPARAM)
    u.IsWindowVisible.argtypes = (wintypes.HWND,)
    u.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    u.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    matches = []

    @callback
    def visit(hwnd, _):
        if not u.IsWindowVisible(hwnd):
            return True
        title = ctypes.create_unicode_buffer(512)
        cls = ctypes.create_unicode_buffer(128)
        u.GetWindowTextW(hwnd, title, len(title))
        u.GetClassNameW(hwnd, cls, len(cls))
        if is_app_title(title.value) and (cls.value.startswith("Chrome_WidgetWin_") or cls.value == "MozillaWindowClass"):
            matches.append(hwnd)
            return False
        return True

    u.EnumWindows(visit, 0)
    return matches[0] if matches else None


def focus_existing():
    hwnd = find_window()
    if not hwnd:
        return False
    u = ctypes.WinDLL("user32", use_last_error=True)
    u.IsIconic.argtypes = (wintypes.HWND,)
    u.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
    u.SetForegroundWindow.argtypes = (wintypes.HWND,)
    u.FlashWindow.argtypes = (wintypes.HWND, wintypes.BOOL)
    if u.IsIconic(hwnd):
        u.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
    # Windows may deny foreground activation; flash the existing taskbar button instead.
    if not u.SetForegroundWindow(hwnd):
        u.FlashWindow(hwnd, True)
    return True


def acquire_or_focus(instance, wait_seconds=12):
    """First launch owns mutex; repeats restore existing window.
    Also allow new start when the old window has just closed and server is exiting."""
    end = time.monotonic() + wait_seconds
    while True:
        if instance.try_acquire():
            return True
        if focus_existing():
            return False
        if time.monotonic() >= end:
            return False
        time.sleep(.25)
