"""Native Windows mouse and keyboard primitives using SendInput."""

import ctypes
import ctypes.wintypes as wt
import time

user32 = ctypes.windll.user32

# Constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_XDOWN = 0x0080
MOUSEEVENTF_XUP = 0x0100
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

XBUTTON1 = 0x0001
XBUTTON2 = 0x0002

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _INPUT_UNION)]


VK_MAP = {
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "shift": 0x10,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "alt": 0x12,
    "menu": 0x12,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "win": 0x5B,
    "super": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "tab": 0x09,
    "space": 0x20,
    "backspace": 0x08,
    "bs": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    "ins": 0x2D,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pgup": 0x21,
    "pageup": 0x21,
    "pgdn": 0x22,
    "pagedown": 0x22,
    "capslock": 0x14,
    "numlock": 0x90,
    "scrolllock": 0x91,
    "printscreen": 0x2C,
    "pause": 0x13,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    "minus": 0xBD,
    "-": 0xBD,
    "equals": 0xBB,
    "=": 0xBB,
    "lbracket": 0xDB,
    "[": 0xDB,
    "rbracket": 0xDD,
    "]": 0xDD,
    "backslash": 0xDC,
    "\\": 0xDC,
    "semicolon": 0xBA,
    ";": 0xBA,
    "quote": 0xDE,
    "'": 0xDE,
    "comma": 0xBC,
    ",": 0xBC,
    "period": 0xBE,
    ".": 0xBE,
    "slash": 0xBF,
    "/": 0xBF,
    "grave": 0xC0,
    "`": 0xC0,
}

EXTENDED_VKS: set[int] = {
    0x21,
    0x22,
    0x23,
    0x24,
    0x25,
    0x26,
    0x27,
    0x28,
    0x2D,
    0x2E,
    0x5B,
    0x5C,
    0xA3,
    0xA5,
    0x6F,
    0x90,
}

_HELD_KEYS: set[int] = set()
_HELD_BUTTONS: set[str] = set()


def _send_inputs(items: list[INPUT]) -> int:
    if not items:
        return 0
    arr = (INPUT * len(items))(*items)
    sent = int(user32.SendInput(len(items), arr, ctypes.sizeof(INPUT)))
    if sent != len(items):
        raise OSError(f"SendInput accepted {sent}/{len(items)} events")
    return sent


def _virtual_screen_bounds():
    vx = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
    vy = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
    vw = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
    vh = user32.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
    return vx, vy, max(1, vw - 1), max(1, vh - 1)


def _norm_abs(x: int, y: int):
    vx, vy, vw, vh = _virtual_screen_bounds()
    ax = round((x - vx) * 65535.0 / vw)
    ay = round((y - vy) * 65535.0 / vh)
    return ax, ay


def resolve_vk(key: str) -> int:
    k = key.strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1:
        ch = k.upper()
        if ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
            return ord(ch)
        res = user32.VkKeyScanW(ord(k))
        if res != -1:
            return res & 0xFF
    raise ValueError(f"Unknown key: {key}")


def _btn_flags(button: str, is_down: bool):
    b = button.lower()
    if b == "right":
        return (MOUSEEVENTF_RIGHTDOWN if is_down else MOUSEEVENTF_RIGHTUP), 0
    if b == "middle":
        return (MOUSEEVENTF_MIDDLEDOWN if is_down else MOUSEEVENTF_MIDDLEUP), 0
    if b == "x1":
        return (MOUSEEVENTF_XDOWN if is_down else MOUSEEVENTF_XUP), XBUTTON1
    if b == "x2":
        return (MOUSEEVENTF_XDOWN if is_down else MOUSEEVENTF_XUP), XBUTTON2
    return (MOUSEEVENTF_LEFTDOWN if is_down else MOUSEEVENTF_LEFTUP), 0


def move_abs(x: int, y: int):
    ax, ay = _norm_abs(x, y)
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = MOUSEINPUT(
        dx=ax,
        dy=ay,
        mouseData=0,
        dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        time=0,
        dwExtraInfo=0,
    )
    _send_inputs([inp])


def move_rel(dx: int, dy: int):
    """Relative mouse movement (compatible with 3D/FPS raw camera input)."""
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = MOUSEINPUT(
        dx=int(dx), dy=int(dy), mouseData=0, dwFlags=MOUSEEVENTF_MOVE, time=0, dwExtraInfo=0
    )
    _send_inputs([inp])


def mouse_down(button: str = "left", x: int | None = None, y: int | None = None):
    if x is not None and y is not None:
        move_abs(x, y)
        time.sleep(0.01)
    flags, data = _btn_flags(button, True)
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = MOUSEINPUT(dx=0, dy=0, mouseData=data, dwFlags=flags, time=0, dwExtraInfo=0)
    _send_inputs([inp])
    _HELD_BUTTONS.add(button.lower())


def mouse_up(button: str = "left"):
    flags, data = _btn_flags(button, False)
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = MOUSEINPUT(dx=0, dy=0, mouseData=data, dwFlags=flags, time=0, dwExtraInfo=0)
    _send_inputs([inp])
    _HELD_BUTTONS.discard(button.lower())


def click(
    x: int | None = None,
    y: int | None = None,
    button: str = "left",
    count: int = 1,
    interval_s: float = 0.035,
):
    if x is not None and y is not None:
        move_abs(x, y)
        time.sleep(0.012)
    for i in range(max(1, count)):
        mouse_down(button)
        time.sleep(0.018)
        mouse_up(button)
        if i + 1 < count:
            time.sleep(interval_s)


def drag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    button: str = "left",
    duration_ms: int = 120,
    steps: int = 16,
):
    """Smooth interpolated drag-and-drop via SendInput (works on windows, sliders, canvas, games)."""
    move_abs(x1, y1)
    time.sleep(0.02)
    mouse_down(button)
    time.sleep(0.025)
    steps = max(2, int(steps))
    dt = max(0.0, duration_ms / 1000.0) / steps
    for i in range(1, steps + 1):
        t = i / steps
        # Smoothstep easing feels natural to UI widgets
        e = t * t * (3.0 - 2.0 * t)
        cx = round(x1 + (x2 - x1) * e)
        cy = round(y1 + (y2 - y1) * e)
        move_abs(cx, cy)
        if dt > 0:
            time.sleep(dt)
    time.sleep(0.02)
    mouse_up(button)


def scroll(delta: int = -360, horizontal: bool = False):
    flag = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = MOUSEINPUT(
        dx=0, dy=0, mouseData=int(delta) & 0xFFFFFFFF, dwFlags=flag, time=0, dwExtraInfo=0
    )
    _send_inputs([inp])


def key_down(key: str):
    vk = resolve_vk(key)
    scan = user32.MapVirtualKeyW(vk, 0)
    flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
    _send_inputs([inp])
    _HELD_KEYS.add(vk)


def key_up(key: str):
    vk = resolve_vk(key)
    scan = user32.MapVirtualKeyW(vk, 0)
    flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
    _send_inputs([inp])
    _HELD_KEYS.discard(vk)


def key_hold(key: str, duration_ms: int = 200):
    key_down(key)
    time.sleep(max(0.01, duration_ms / 1000.0))
    key_up(key)


def hotkey(keys_str: str, hold_ms: int = 25):
    parts = [p.strip() for p in keys_str.split("+") if p.strip()]
    for p in parts:
        key_down(p)
        time.sleep(0.012)
    time.sleep(max(0.01, hold_ms / 1000.0))
    for p in reversed(parts):
        key_up(p)
        time.sleep(0.012)


def type_unicode_direct(text: str, press_enter: bool = False):
    """Inject arbitrary Unicode/CJK characters directly via KEYEVENTF_UNICODE (zero clipboard touch)."""
    items: list[INPUT] = []
    data = text.encode("utf-16-le")
    for i in range(0, len(data), 2):
        code = int.from_bytes(data[i : i + 2], "little")
        if code == 0x0A:  # newline -> Enter
            for fl in (0, KEYEVENTF_KEYUP):
                inp = INPUT(type=INPUT_KEYBOARD)
                inp.u.ki = KEYBDINPUT(wVk=0x0D, wScan=0x1C, dwFlags=fl, time=0, dwExtraInfo=0)
                items.append(inp)
            continue
        down = INPUT(type=INPUT_KEYBOARD)
        down.u.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0)
        up = INPUT(type=INPUT_KEYBOARD)
        up.u.ki = KEYBDINPUT(
            wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0
        )
        items.append(down)
        items.append(up)
    # Chunk sends to keep input queue smooth
    for i in range(0, len(items), 64):
        _send_inputs(items[i : i + 64])
    if press_enter:
        time.sleep(0.03)
        hotkey("enter", hold_ms=18)


def release_all():
    """Emergency reset: release all held keys and mouse buttons."""
    for vk in list(_HELD_KEYS):
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
        _send_inputs([inp])
    _HELD_KEYS.clear()
    for btn in list(_HELD_BUTTONS):
        mouse_up(btn)
    _HELD_BUTTONS.clear()
