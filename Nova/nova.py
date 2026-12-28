"""
NOVA - voice assistant (Gemini) + hand-gesture mouse + on-screen keyboard, in one file.

Run:   python krishna.py
Needs: Ollama running (ollama pull <model>). GEMINI_API_KEY is optional (cloud fallback/boost):
       https://aistudio.google.com/apikey      pip install -U google-genai ollama

Voice:    say "Hey NOVA ..."  (e.g. "Hey NOVA, open downloads")
Gesture:  see GESTURE CHEAT SHEET in the README / bottom of this docstring.

GESTURE CHEAT SHEET
  Move cursor ........ index fingertip (keep hand relaxed, NOT a flat open palm)
  Left click ......... thumb + index touch (quick tap). Hold ~0.6s to drag.
  Right click ........ thumb + middle touch
  Scroll ............. hold index + middle fingers up TOGETHER (ring/pinky curled).
                       The angle you hold them at when you start is "neutral";
                       tilt right = scroll down, tilt left = scroll up
                       (more tilt = faster).
  Keyboard on/off .... hold an open palm (all 5 fingers) still for 1.5 s.
                       While the keyboard is up, move the cursor over a key and
                       pinch (thumb+index) to type it. Pinch anywhere else to
                       click normally (e.g. to focus a text box).
  Video controls ..... while a video is open: fist = play/pause; thumbs up/down = speed.
  Voice extras ....... clap to wake from sleep; say "go to sleep", "Mute yourself",
                       "Stop processing", "daily highlights", "open This PC", or
                       "close downloads folder".
  Quit ............... press q in the camera preview window, or say
                       "Hey NOVA, shut down", or Ctrl+C in the terminal.
"""

import ctypes
import difflib
import functools
import inspect
import json
import math
import os
import queue
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import tempfile
import time
import tkinter as tk
import urllib.request
import urllib.parse
import webbrowser
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# Make screen coordinates consistent on high-DPI Windows displays
# --------------------------------------------------------------------------- #
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pyttsx3
import speech_recognition as sr
try:
    from google import genai
    from google.genai import types
    from google.genai import errors as genai_errors
except ImportError:
    genai = None
    types = None
    genai_errors = None

import httpx
import ollama
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0



# --------------------------------------------------------------------------- #
# Windows/PyInstaller SpeechRecognition FLAC workaround
# --------------------------------------------------------------------------- #
def _krishna_safe_flac_data(self, convert_rate=None, convert_width=None):
    """
    Encode AudioData to FLAC using temporary files instead of subprocess pipes.
    This avoids a Windows/PyInstaller pipe-handle inheritance failure that can
    surface as OSError [WinError 50] inside SpeechRecognition.get_flac_data().
    """
    if convert_width is None and self.sample_width > 3:
        convert_width = 3

    wav_bytes = self.get_wav_data(
        convert_rate=convert_rate,
        convert_width=convert_width
    )
    converter = sr.get_flac_converter()

    with tempfile.TemporaryDirectory(prefix="krishna_flac_") as temp_dir:
        wav_path = Path(temp_dir) / "input.wav"
        flac_path = Path(temp_dir) / "output.flac"
        wav_path.write_bytes(wav_bytes)

        startup_info = None
        creation_flags = 0
        if sys.platform == "win32":
            startup_info = subprocess.STARTUPINFO()
            startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup_info.wShowWindow = subprocess.SW_HIDE
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        # Do not redirect stdin/stdout/stderr to PIPE: the failing Windows
        # build was raising while Python tried to make pipe handles inheritable.
        result = subprocess.run(
            [
                converter,
                "--silent",
                "--force",
                "--output-name",
                str(flac_path),
                str(wav_path),
            ],
            stdin=None,
            stdout=None,
            stderr=None,
            startupinfo=startup_info,
            creationflags=creation_flags,
            check=False,
        )

        if result.returncode != 0 or not flac_path.is_file():
            raise OSError(
                "Krishna could not encode microphone audio to FLAC. "
                f"FLAC converter exit code: {result.returncode}"
            )
        return flac_path.read_bytes()


# SpeechRecognition calls this method internally from recognize_google().
# Replace only the FLAC conversion implementation; keep the recognizer/API flow.
sr.AudioData.get_flac_data = _krishna_safe_flac_data


# --------------------------------------------------------------------------- #
# CONFIG - tweak these
# --------------------------------------------------------------------------- #
# Ollama is the primary conversational model. Start Ollama before launching NOVA.
OLLAMA_MODEL = os.environ.get("KRISHNA_OLLAMA_MODEL", "qwen3.5:0.8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_KEEP_ALIVE = os.environ.get("KRISHNA_KEEP_ALIVE", "10m")
OLLAMA_NUM_CTX = int(os.environ.get("KRISHNA_NUM_CTX", "4096"))
OLLAMA_NUM_PREDICT = int(os.environ.get("KRISHNA_NUM_PREDICT", "160"))

# Gemini is optional: the fallback when Ollama fails (or the primary, see KRISHNA_ROUTING).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("KRISHNA_GEMINI_MODEL", "gemini-3.8-flash")
# Server spikes (503) are often per-model, so a second model gives another chance.
GEMINI_MODELS = [GEMINI_MODEL] + [m.strip() for m in os.environ.get(
    "KRISHNA_GEMINI_FALLBACK_MODELS", "gemini-3.6-flash").split(",")
    if m.strip() and m.strip() != GEMINI_MODEL]
# Gemini 3.x uses thinking LEVELS (low | medium | high). thinking_budget, temperature,
# top_p and top_k are no longer accepted. "low" keeps a voice assistant snappy.
GEMINI_THINKING_LEVEL = os.environ.get("KRISHNA_GEMINI_THINKING", "low")
GEMINI_TIMEOUT_MS = 15000
GEMINI_RETRIES = 3               # attempts per model for temporary errors (503 / 429 / timeouts)
GEMINI_BACKOFF = 1.0             # seconds; waits 1, 2, 4 ... plus a little random jitter
GEMINI_DEADLINE = 25             # max seconds spent on a request when Gemini is the fallback
GEMINI_PRIMARY_DEADLINE = 8      # ...and when Gemini is tried first, so Ollama can step in fast
BREAKER_FAILS = 2                # failed requests in a row before Gemini is paused
BREAKER_COOLDOWN = 60            # seconds Gemini stays paused, then it is tried again
# Who answers first: "ollama" (default) | "gemini" | "auto" (Gemini for long/complex questions).
ROUTING = os.environ.get("KRISHNA_ROUTING", "ollama").lower()
MAX_CHAT_MESSAGES = 14       # bounded short-term conversation history
MAX_TOOL_ROUNDS = 3          # prevents repeated tool-call loops

SPEECH_LANGUAGE = "en-IN"    # speech recognition language (en-US, hi-IN, kn-IN ...)
FOLLOWUP_WINDOW = 25.0        # seconds NOVA keeps listening after a reply
WAKE_WORDS = {"nova", "novah", "noba"}

CAMERA_INDEX = 0
SHOW_PREVIEW = sys.platform != "darwin"   # cv2.imshow from a thread crashes on macOS
# Camera area (fraction of frame) that maps to the whole screen. Smaller = less arm movement.
ACTIVE_X = (0.15, 0.85)
ACTIVE_Y = (0.12, 0.72)
PINCH_ON = 0.28        # fingertip distance / palm size below which a pinch starts
PINCH_OFF = 0.40       # ...and above which it ends (hysteresis)
FREEZE_BELOW = 0.45    # cursor freezes while a pinch is forming (prevents click drift)
DRAG_HOLD = 0.6        # seconds of holding a left pinch before it becomes a drag
PALM_HOLD = 1.5        # seconds of open palm to toggle keyboard
SCROLL_ENTER = 0.3     # seconds to hold the 2-finger pose before scrolling starts
SCROLL_DEADZONE = 15   # degrees of tilt ignored around the neutral angle
SCROLL_TILT_RIGHT_IS_DOWN = True
SCROLL_UNIT = 40 if sys.platform == "win32" else 1   # wheel units per step

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"

SYSTEM_PROMPT = (
    "You are NOVA, a friendly, witty voice assistant running on the user's computer. "
    "Have brief natural conversations and remember the recent conversation context. "
    "Replies are spoken aloud: use one or two concise sentences, plain text, no markdown "
    "or emojis. Use tools for computer actions and Google searches. For a Google search, "
    "call search_web with a short useful query; it opens Google results in the browser. "
    "Do not claim to have read search results: you only opened the results page. "
    "For computer actions, call the matching tool and confirm what actually happened. "
    "If a folder is not mentioned, assume Downloads. Never invent completed actions."
)

# --------------------------------------------------------------------------- #
# Speech output
# --------------------------------------------------------------------------- #
# ---- shared channel to the futuristic interface (see class HUD) ----
HUD_BUS = queue.Queue()
HUD_STATE = {"state": "idle", "gesture": "STARTING", "kb": False, "palm": 0.0, "model": ""}
VLC_RC_HOST = "127.0.0.1"
VLC_RC_PORT = 4212
VLC_RC_ENABLED = threading.Event()
VIDEO_RATE = {"value": 1.0}
_VIDEO_RATE_LOCK = threading.Lock()


def vlc_command(command: str) -> bool:
    if not VLC_RC_ENABLED.is_set():
        return False
    try:
        with socket.create_connection((VLC_RC_HOST, VLC_RC_PORT), timeout=0.25) as sock:
            sock.sendall((command.strip() + "\\n").encode("utf-8"))
        return True
    except OSError:
        return False


def adjust_video_speed(direction: int) -> str:
    """Adjust VLC playback rate by 10% per gesture, bounded to a practical range."""
    with _VIDEO_RATE_LOCK:
        new_rate = max(0.5, min(2.5, VIDEO_RATE["value"] * (1.1 if direction > 0 else (1 / 1.1))))
        if vlc_command(f"rate {new_rate:.3f}"):
            VIDEO_RATE["value"] = new_rate
            return f"Playback speed {new_rate:.2f}x"
    # Fallback uses VLC's standard faster/slower hotkeys (step size depends on VLC settings).
    pyautogui.press("]" if direction > 0 else "[")
    return "Increased playback speed" if direction > 0 else "Decreased playback speed"


def log(kind: str, text: str):
    """kind: you | krishna | heard | tool | ok | error | sys. Shown in the HUD (and echoed to the terminal)."""
    print(f"[{kind}] {text}")
    HUD_BUS.put(("log", kind, str(text)))


def set_state(state: str):
    """idle | listening | thinking | speaking  -> changes the sphere's colour and motion."""
    HUD_STATE["state"] = state


_speak_lock = threading.Lock()
_SPEECH_MUTED = threading.Event()
_CURRENT_TTS = {"engine": None}
_CURRENT_TTS_LOCK = threading.Lock()


def _select_female_voice(engine):
    """Select an installed female-sounding Windows voice when one is available."""
    try:
        voices = engine.getProperty("voices") or []
        preferred = ("zira", "hazel", "jenny", "aria", "susan", "heera",
                     "samantha", "michelle", "eva", "female")
        for voice in voices:
            name = (getattr(voice, "name", "") or "").lower()
            voice_id = (getattr(voice, "id", "") or "").lower()
            if any(tag in name or tag in voice_id for tag in preferred):
                engine.setProperty("voice", voice.id)
                log("sys", f"NOVA voice selected: {getattr(voice, 'name', voice.id)}")
                return True

        for voice in voices:
            gender = str(getattr(voice, "gender", "") or "").lower()
            if "female" in gender:
                engine.setProperty("voice", voice.id)
                log("sys", f"NOVA female voice selected: {getattr(voice, 'name', voice.id)}")
                return True

        available = [getattr(v, "name", getattr(v, "id", "Unknown")) for v in voices]
        log("warn", "No female-sounding installed voice was identified. Available voices: "
                    + (", ".join(available) if available else "none"))
    except Exception as e:
        log("warn", f"Could not select a female voice: {e}")
    return False


def speak(text: str):
    text = re.sub(r"[*_#`>]", "", text or "").strip()
    if not text:
        return
    log("nova", text)
    if _SPEECH_MUTED.is_set():
        log("sys", "Voice output is muted.")
        return
    set_state("speaking")
    with _speak_lock:
        engine = None
        try:
            if _SPEECH_MUTED.is_set():
                return
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            _select_female_voice(engine)
            with _CURRENT_TTS_LOCK:
                _CURRENT_TTS["engine"] = engine
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            log("error", f"TTS error: {e}")
        finally:
            with _CURRENT_TTS_LOCK:
                _CURRENT_TTS["engine"] = None
            set_state("idle")


def mute_speech(muted: bool):
    if muted:
        _SPEECH_MUTED.set()
        with _CURRENT_TTS_LOCK:
            engine = _CURRENT_TTS.get("engine")
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
    else:
        _SPEECH_MUTED.clear()


# --------------------------------------------------------------------------- #
# On-screen keyboard (Tk, runs on the main thread)
# --------------------------------------------------------------------------- #
SHIFT_MAP = dict(zip("`1234567890-=[]\\;',./", '~!@#$%^&*()_+{}|:"<>?'))
SPECIAL_KEYS = {"Backspace": "backspace", "Enter": "enter", "Tab": "tab", "Esc": "esc",
                "Space": "space", "Left": "left", "Right": "right"}
LAYOUT = [
    [(c, 1) for c in "`1234567890-="] + [("Backspace", 2)],
    [("Tab", 1.5)] + [(c, 1) for c in "qwertyuiop[]"] + [("\\", 1.5)],
    [("Caps", 1.75)] + [(c, 1) for c in "asdfghjkl;'"] + [("Enter", 2.25)],
    [("Shift", 2.25)] + [(c, 1) for c in "zxcvbnm,./"] + [("Shift", 2.75)],
    [("Esc", 2), ("Left", 1.5), ("Space", 7.5), ("Right", 1.5), ("Close", 2.5)],
]
C_BG, C_KEY, C_HOVER, C_PRESS, C_ON = "#1e1e2e", "#313244", "#6c7086", "#a6e3a1", "#89b4fa"


class OnScreenKeyboard:
    """Never takes focus: keys are 'typed' into whatever window is active."""

    def __init__(self, master: tk.Tk, sw: int, sh: int):
        root = tk.Toplevel(master)
        self.root = root
        self.q = queue.Queue()
        self.shift = False
        self.caps = False
        self.visible = False
        self.hover = None
        self.pressed = set()

        total_units = 15
        self.W = min(1250, int(sw * 0.78))
        unit = self.W / total_units
        row_h = unit * 0.9
        pad = 10
        self.H = int(row_h * len(LAYOUT) + pad * 2)
        self.x0 = (sw - self.W) // 2
        self.y0 = sh - self.H - 60

        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.93)
        except tk.TclError:
            pass
        root.geometry(f"{self.W}x{self.H}+{self.x0}+{self.y0}")
        self.canvas = tk.Canvas(root, width=self.W, height=self.H, bg=C_BG, highlightthickness=0)
        self.canvas.pack()

        self.keys = []
        font = ("Segoe UI", max(10, int(unit * 0.26)), "bold")
        gap = 4
        for r, row in enumerate(LAYOUT):
            x = 0.0
            for label, w in row:
                wu = w * unit
                x1, y1 = x + gap / 2, pad + r * row_h + gap / 2
                x2, y2 = x + wu - gap / 2, pad + (r + 1) * row_h - gap / 2
                rect = self.canvas.create_rectangle(x1, y1, x2, y2, fill=C_KEY, outline="#45475a")
                txt = self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=label,
                                              fill="white", font=font)
                self.keys.append({"label": label, "rect": (x1, y1, x2, y2),
                                  "rid": rect, "tid": txt})
                x += wu

    # ---- called from any thread ------------------------------------------------
    def request(self, cmd: str):
        self.q.put((cmd,))

    def hit_test(self, sx: int, sy: int):
        lx, ly = sx - self.x0, sy - self.y0
        for i, k in enumerate(self.keys):
            x1, y1, x2, y2 = k["rect"]
            if x1 <= lx <= x2 and y1 <= ly <= y2:
                return i
        return None

    def _char_for(self, label: str) -> str:
        if label.isalpha() and len(label) == 1:
            return label.upper() if (self.shift ^ self.caps) else label
        return SHIFT_MAP.get(label, label) if self.shift else label

    def press(self, idx: int):
        """Type the key at idx. Returns 'close' if the Close key was hit."""
        label = self.keys[idx]["label"]
        self.q.put(("flash", idx))
        if label == "Close":
            return "close"
        if label == "Shift":
            self.shift = not self.shift
            self.q.put(("labels",))
            return None
        if label == "Caps":
            self.caps = not self.caps
            self.q.put(("labels",))
            return None
        if label in SPECIAL_KEYS:
            pyautogui.press(SPECIAL_KEYS[label])
        else:
            pyautogui.write(self._char_for(label))
        if self.shift:
            self.shift = False
            self.q.put(("labels",))
        return None

    # ---- main-thread only --------------------------------------------------------
    def _paint(self, idx):
        k = self.keys[idx]
        on = (k["label"] == "Shift" and self.shift) or (k["label"] == "Caps" and self.caps)
        if idx in self.pressed:
            color, fg = C_PRESS, "black"
        elif on:
            color, fg = C_ON, "black"
        elif idx == self.hover:
            color, fg = C_HOVER, "white"
        else:
            color, fg = C_KEY, "white"
        self.canvas.itemconfig(k["rid"], fill=color)
        self.canvas.itemconfig(k["tid"], fill=fg)

    def _no_activate(self):
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.windll.user32
            wid = self.root.winfo_id()
            hwnd = user32.GetParent(wid) or wid
            GWL_EXSTYLE, NOACT, TOOL = -20, 0x08000000, 0x00000080
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | NOACT | TOOL)
        except Exception:
            pass

    def _tick(self, stop: threading.Event):
        try:
            while True:
                cmd = self.q.get_nowait()
                name = cmd[0]
                if name == "show":
                    self.root.deiconify()
                    self.root.lift()
                    self.root.attributes("-topmost", True)
                    self.root.update_idletasks()
                    self._no_activate()
                    self.visible = True
                elif name == "hide":
                    self.root.withdraw()
                    self.visible = False
                elif name == "flash":
                    idx = cmd[1]
                    self.pressed.add(idx)
                    self._paint(idx)
                    self.root.after(130, lambda i=idx: (self.pressed.discard(i), self._paint(i)))
                elif name == "labels":
                    for i, k in enumerate(self.keys):
                        if len(k["label"]) == 1:
                            self.canvas.itemconfig(k["tid"], text=self._char_for(k["label"]))
                        self._paint(i)
        except queue.Empty:
            pass

        if self.visible:
            px, py = self.root.winfo_pointerxy()
            h = self.hit_test(px, py)
            if h != self.hover:
                old, self.hover = self.hover, h
                if old is not None:
                    self._paint(old)
                if h is not None:
                    self._paint(h)

        if stop.is_set():
            self.root.quit()
            return
        self.root.after(35, lambda: self._tick(stop))

    def run(self, stop: threading.Event):
        self.root.after(35, lambda: self._tick(stop))
        self.root.mainloop()


# --------------------------------------------------------------------------- #
# Futuristic HUD: animated Jarvis-style sphere + conversation / system log
# --------------------------------------------------------------------------- #
def _rgb(h: str):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(min(255, max(0, v))) for v in rgb)


class HUD:
    BG = "#040913"
    PANEL = "#08111f"
    EDGE = "#0f3350"
    ACCENTS = {"idle": "#00d9ff", "listening": "#00ff9c", "thinking": "#ffb300",
               "speaking": "#7b93ff", "error": "#ff4d4d"}
    LABELS = {"idle": 'S T A N D B Y',
              "listening": "L I S T E N I N G",
              "thinking": "P R O C E S S I N G",
              "speaking": "R E S P O N D I N G"}
    MIC = {"idle": "STANDBY", "listening": "LISTENING", "thinking": "PROCESSING", "speaking": "SPEAKING"}
    TAGS = {"you": ("#00ff9c", "YOU"), "krishna": ("#8fd3ff", "KRISHNA"), "heard": ("#44596b", "heard"),
            "tool": ("#ffb300", "TOOL"), "ok": ("#00ff9c", "OK"), "error": ("#ff5c5c", "ERR"),
            "sys": ("#6c8ba3", "SYS")}

    def __init__(self, root: tk.Tk, stop: threading.Event):
        self.root, self.stop = root, stop
        root.title("KRISHNA")
        root.configure(bg=self.BG)
        root.geometry("1060x660+80+60")
        root.minsize(320, 380)
        root.protocol("WM_DELETE_WINDOW", stop.set)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.compact = False
        self.bg_rgb = _rgb(self.BG)
        self.col = _rgb(self.ACCENTS["idle"])
        self.last_col = self.col + 100
        self.yaw = 0.0
        self.amp = 0.0
        self.flash_until = 0.0
        self.t0 = self.last_t = time.time()
        self.clock_txt = self.chip_txt = ""

        # --- header
        header = tk.Frame(root, bg=self.BG)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(header, text="K R I S H N A", fg="#00d9ff", bg=self.BG,
                 font=("Consolas", 16, "bold")).pack(side="left", padx=(16, 8), pady=8)
        tk.Label(header, text="//  AI ASSISTANT  //  ONLINE", fg="#2f9fd0", bg=self.BG,
                 font=("Consolas", 9)).pack(side="left")
        self.clock = tk.Label(header, text="", fg="#6c8ba3", bg=self.BG, font=("Consolas", 11))
        self.clock.pack(side="right", padx=16)

        # --- sphere canvas
        self.canvas = tk.Canvas(root, bg=self.BG, highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Double-Button-1>", self.toggle_compact)

        # --- side panels
        self.side = tk.Frame(root, bg=self.BG, width=470)
        self.side.grid(row=1, column=1, sticky="ns")
        self.side.pack_propagate(False)
        self.chat = self._panel("CONVERSATION", 12)
        self.logbox = self._panel("SYSTEM LOG  /  PROCESSING", 12)
        self.chip = tk.Label(self.side, text="", fg="#6c8ba3", bg=self.BG, font=("Consolas", 9),
                             anchor="w", justify="left")
        self.chip.pack(fill="x", pady=(8, 10))

        self._build_scene()
        root.after(33, self._frame)

    # ---------------- panels ----------------
    def _panel(self, title, height):
        tk.Label(self.side, text=title, fg="#2f9fd0", bg=self.BG, anchor="w",
                 font=("Consolas", 9, "bold")).pack(fill="x", padx=(0, 14), pady=(10, 2))
        box = tk.Text(self.side, height=height, bg=self.PANEL, fg="#cfe9ff", bd=0, wrap="word",
                      highlightthickness=1, highlightbackground=self.EDGE, highlightcolor=self.EDGE,
                      font=("Consolas", 10), padx=8, pady=6, state="disabled", cursor="arrow")
        box.pack(fill="both", expand=True, padx=(0, 14))
        for kind, (color, _) in self.TAGS.items():
            box.tag_configure(kind, foreground=color)
        box.tag_configure("stamp", foreground="#2c4256")
        return box

    def _write(self, kind, text):
        box = self.chat if kind in ("you", "krishna", "heard") else self.logbox
        box.configure(state="normal")
        box.insert("end", time.strftime("%H:%M:%S "), "stamp")
        box.insert("end", f"{self.TAGS.get(kind, self.TAGS['sys'])[1]} > {text}\n", kind)
        if int(box.index("end-1c").split(".")[0]) > 300:
            box.delete("1.0", "80.0")
        box.configure(state="disabled")
        box.see("end")
        if kind == "error":
            self.flash_until = time.time() + 1.2

    def toggle_compact(self, _event=None):
        self.compact = not self.compact
        if self.compact:
            self.side.grid_remove()
            self.root.geometry("340x430")
            self.root.attributes("-topmost", True)       # small floating orb
        else:
            self.side.grid()
            self.root.geometry("1060x660")
            self.root.attributes("-topmost", False)

    # ---------------- sphere scene ----------------
    def _build_scene(self):
        c = self.canvas
        n = 170
        i = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * i / n)
        theta = np.pi * (1 + 5 ** 0.5) * i
        self.P = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)
        self.phase = np.random.default_rng(7).uniform(0, 6.28, n)

        t = np.linspace(0, 2 * np.pi, 56)
        self.rings = []
        for lat in (-60, -30, 0, 30, 60):
            a = math.radians(lat)
            self.rings.append(np.stack([np.cos(a) * np.cos(t), np.full_like(t, np.sin(a)),
                                        np.cos(a) * np.sin(t)], 1))
        for lon in range(0, 180, 30):
            a = math.radians(lon)
            self.rings.append(np.stack([np.cos(t) * np.cos(a), np.sin(t), np.cos(t) * np.sin(a)], 1))

        mk_oval = lambda **kw: c.create_oval(0, 0, 0, 0, **kw)
        self.glows = [mk_oval(fill=self.BG, outline="") for _ in range(4)]
        self.core = mk_oval(fill=self.BG, width=2)
        self.ripples = [mk_oval(outline=self.BG, width=2) for _ in range(3)]
        self.tick = mk_oval(outline=self.BG, dash=(2, 8))
        self.arcs = [c.create_arc(0, 0, 0, 0, style="arc", outline=self.BG, width=w, start=0, extent=e)
                     for w, e in ((2, 80), (1, 140), (3, 50))]
        self.palm_arc = c.create_arc(0, 0, 0, 0, style="arc", outline=self.BG, width=5, start=90, extent=-0.1)
        self.back = [c.create_line(0, 0, 0, 0, fill=self.BG, tags="back") for _ in self.rings]
        self.front = [c.create_line(0, 0, 0, 0, fill=self.BG, width=1, tags="front") for _ in self.rings]
        self.pitems = [mk_oval(fill=self.BG, outline="") for _ in range(len(self.P))]
        self.bucket = [-1] * len(self.P)
        self.label = c.create_text(0, 0, text="", fill=self.BG, font=("Consolas", 13, "bold"))
        self.sub = c.create_text(0, 0, text="", fill="#6c8ba3", font=("Consolas", 9))

    @staticmethod
    def _split(front):
        n = len(front)
        if front.all():
            return np.arange(n), np.array([], int)
        if not front.any():
            return np.array([], int), np.arange(n)
        s = np.where(front & ~np.roll(front, 1))[0][0]
        order = np.roll(np.arange(n), -s)
        cnt = int(front[order].sum())
        return order[:cnt], order[cnt:]

    def _set_line(self, item, xs, ys, idx):
        if len(idx) < 2:
            self.canvas.coords(item, -9, -9, -9, -9)
            return
        flat = np.empty(len(idx) * 2)
        flat[0::2], flat[1::2] = xs[idx], ys[idx]
        self.canvas.coords(item, *flat.tolist())

    def _frame(self):
        if self.stop.is_set():
            return
        c = self.canvas
        now = time.time()
        dt = min(0.1, now - self.last_t)
        self.last_t = now
        tt = now - self.t0

        for _ in range(60):                                    # drain log messages
            try:
                msg = HUD_BUS.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "log":
                self._write(msg[1], msg[2])

        w, h = c.winfo_width(), c.winfo_height()
        if w < 60 or h < 60:
            self.root.after(33, self._frame)
            return
        state = HUD_STATE["state"]
        shown = "error" if now < self.flash_until else state
        self.col += (_rgb(self.ACCENTS[shown]) - self.col) * 0.14
        acc = self.col

        # dynamics
        target_amp = {"speaking": 0.5 + 0.5 * abs(math.sin(tt * 9) * 0.6 + math.sin(tt * 13.7) * 0.4),
                      "listening": 0.45 + 0.25 * math.sin(tt * 5),
                      "thinking": 0.35 + 0.2 * math.sin(tt * 12)}.get(state, 0.15 + 0.1 * math.sin(tt * 1.5))
        self.amp += (target_amp - self.amp) * 0.3
        speed = {"idle": 0.35, "listening": 0.6, "thinking": 1.9, "speaking": 0.9}.get(state, 0.35)
        self.yaw += speed * dt
        spin = 5.0 if state == "thinking" else 1.0

        cx, cy = w / 2, h * 0.44
        R = min(w, h * 0.78) * 0.24 * (1 + 0.05 * self.amp)

        cyw, syw, ct, st = math.cos(self.yaw), math.sin(self.yaw), math.cos(0.35), math.sin(0.35)
        Ry = np.array([[cyw, 0, syw], [0, 1, 0], [-syw, 0, cyw]])
        Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        M = Rx @ Ry

        mix = lambda k: _hex(self.bg_rgb + (acc - self.bg_rgb) * k)

        # glow + core
        for gi, (rf, k) in enumerate(((1.30, 0.03), (1.20, 0.05), (1.11, 0.07), (1.04, 0.10))):
            r = R * rf
            c.coords(self.glows[gi], cx - r, cy - r, cx + r, cy + r)
            c.itemconfig(self.glows[gi], fill=mix(k))
        c.coords(self.core, cx - R, cy - R, cx + R, cy + R)
        c.itemconfig(self.core, fill=mix(0.14), outline=mix(0.75))

        # listening ripples
        for ri, rp in enumerate(self.ripples):
            if state == "listening":
                p = (tt * 0.7 + ri / 3) % 1
                r = R * (1.05 + 0.9 * p)
                c.coords(rp, cx - r, cy - r, cx + r, cy + r)
                c.itemconfig(rp, outline=mix(0.9 * (1 - p)))
            else:
                c.coords(rp, -9, -9, -8, -8)

        # HUD arcs
        r = R * 1.70
        c.coords(self.tick, cx - r, cy - r, cx + r, cy + r)
        c.itemconfig(self.tick, outline=mix(0.3))
        for ai, (rf, sp, k) in enumerate(((1.30, 40, 0.7), (1.42, -28, 0.5), (1.56, 62, 0.4))):
            r = R * rf
            c.coords(self.arcs[ai], cx - r, cy - r, cx + r, cy + r)
            c.itemconfig(self.arcs[ai], start=(tt * sp * spin) % 360, outline=mix(k))
        r = R * 1.85
        c.coords(self.palm_arc, cx - r, cy - r, cx + r, cy + r)
        palm = HUD_STATE["palm"]
        if palm > 0.02:
            c.itemconfig(self.palm_arc, outline="#ffb300", extent=-360 * min(palm, 0.999))
        else:
            c.itemconfig(self.palm_arc, outline=self.BG, extent=-0.1)

        # wireframe rings (front bright, back dim)
        for k, ring in enumerate(self.rings):
            q = ring @ M.T
            xs, ys = cx + R * q[:, 0], cy - R * q[:, 1]
            fidx, bidx = self._split(q[:, 2] >= 0)
            self._set_line(self.front[k], xs, ys, fidx)
            self._set_line(self.back[k], xs, ys, bidx)
        c.itemconfig("front", fill=mix(0.8))
        c.itemconfig("back", fill=mix(0.22))

        # particles
        q = self.P @ M.T
        q = q * (1 + 0.10 * self.amp * np.sin(self.phase + tt * 7))[:, None]
        px, py, pz = cx + R * q[:, 0], cy - R * q[:, 1], q[:, 2]
        recolor = np.abs(acc - self.last_col).max() > 3
        if recolor:
            self.last_col = acc.copy()
        shades = [mix(0.25), mix(0.5), mix(0.8), mix(1.0)]
        buckets = np.clip(((pz + 1) / 2 * 4).astype(int), 0, 3)
        radii = 0.9 + 1.9 * (pz + 1) / 2
        for i, item in enumerate(self.pitems):
            rr = radii[i]
            c.coords(item, px[i] - rr, py[i] - rr, px[i] + rr, py[i] + rr)
            b = int(buckets[i])
            if recolor or b != self.bucket[i]:
                c.itemconfig(item, fill=shades[b])
                self.bucket[i] = b

        # texts
        gest = HUD_STATE["gesture"]
        c.coords(self.label, cx, cy + R * 2.15)
        c.itemconfig(self.label, text=self.LABELS[state], fill=_hex(acc))
        c.coords(self.sub, cx, cy + R * 2.15 + 24)
        c.itemconfig(self.sub, text=f"GESTURE: {gest}   |   KEYBOARD: {'ON' if HUD_STATE['kb'] else 'OFF'}")

        # clock + chips (only touch widgets when the text changed)
        clk = time.strftime("%a %d %b  %H:%M:%S")
        if clk != self.clock_txt:
            self.clock_txt = clk
            self.clock.configure(text=clk)
        chip = (f"MIC: {self.MIC[state]:<11} GESTURE: {gest}\n"
                f"KEYBOARD: {'ON ' if HUD_STATE['kb'] else 'OFF'}        MODEL: {HUD_STATE['model'] or '-'}")
        if chip != self.chip_txt:
            self.chip_txt = chip
            self.chip.configure(text=chip)

        self.root.after(33, self._frame)


# --------------------------------------------------------------------------- #
# Gesture controller (webcam + MediaPipe Hand Landmarker)
# --------------------------------------------------------------------------- #
def ensure_model() -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        log("sys", "Downloading hand_landmarker.task (one time, ~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def set_cursor(x: int, y: int):
    if sys.platform == "win32":
        ctypes.windll.user32.SetCursorPos(int(x), int(y))     # much faster than pyautogui.moveTo
    else:
        pyautogui.moveTo(int(x), int(y))


class GestureController(threading.Thread):
    def __init__(self, stop: threading.Event, kb: OnScreenKeyboard):
        super().__init__(daemon=True)
        self.stop_event = stop
        self.kb = kb
        self.enabled = threading.Event()
        self.enabled.set()
        self.kb_mode = False
        self.sw, self.sh = pyautogui.size()
        self.cx = self.cy = None
        self.dragging = False
        self.left_pinched = False
        self.left_start = 0.0
        self.left_consumed = False
        self.right_pinched = False
        self.palm_start = None
        self.palm_anchor = None
        self.palm_last = 0.0
        self.palm_armed = True
        self.palm_progress = 0.0
        self.scroll_since = None
        self.scroll_ref = None
        self.last_scroll = 0.0
        self.media_mode = False
        self.media_gesture_last = 0.0
        self.media_gesture_name = ""

    # ---- public controls -----------------------------------------------------------
    def set_keyboard(self, visible: bool):
        self.kb_mode = visible
        self.kb.request("show" if visible else "hide")

    def set_enabled(self, on: bool):
        if on:
            self.enabled.set()
        else:
            self.enabled.clear()
            self.on_hand_lost()

    def set_media_mode(self, on: bool):
        self.media_mode = bool(on)
        self.media_gesture_last = 0.0
        self.media_gesture_name = ""

    # ---- helpers ---------------------------------------------------------------------
    def on_hand_lost(self):
        if self.dragging:
            pyautogui.mouseUp()
            self.dragging = False
        self.left_pinched = self.right_pinched = self.left_consumed = False
        self.palm_start = None
        self.palm_progress = 0.0
        self.palm_armed = True
        self.scroll_since = self.scroll_ref = None
        self.cx = None

    def move_cursor(self, pts, w, h):
        nx, ny = pts[8][0] / w, pts[8][1] / h
        tx = clamp((nx - ACTIVE_X[0]) / (ACTIVE_X[1] - ACTIVE_X[0]), 0, 1)
        ty = clamp((ny - ACTIVE_Y[0]) / (ACTIVE_Y[1] - ACTIVE_Y[0]), 0, 1)
        sx, sy = tx * (self.sw - 1), ty * (self.sh - 1)
        if self.cx is None:
            self.cx, self.cy = pyautogui.position()
        dist = math.hypot(sx - self.cx, sy - self.cy)
        alpha = min(0.85, 0.12 + dist / 600)       # heavy smoothing at rest, snappy when moving
        self.cx += (sx - self.cx) * alpha
        self.cy += (sy - self.cy) * alpha
        set_cursor(self.cx, self.cy)

    def try_key_press(self) -> bool:
        """If keyboard is up and cursor is over a key, press it. Returns True if consumed."""
        if not self.kb_mode:
            return False
        x, y = pyautogui.position()
        idx = self.kb.hit_test(x, y)
        if idx is None:
            return False
        if self.kb.press(idx) == "close":
            self.set_keyboard(False)
        return True

    # ---- per-frame gesture logic -------------------------------------------------------
    def handle(self, pts, now, w, h) -> str:
        def d(a, b):
            return math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])

        size = max(d(0, 9), 1.0)
        r_left = d(4, 8) / size       # thumb-index
        r_right = d(4, 12) / size     # thumb-middle
        ext = {n: d(0, tip) > d(0, pip) * 1.2
               for n, (tip, pip) in {"i": (8, 6), "m": (12, 10), "r": (16, 14), "p": (20, 18)}.items()}
        thumb_open = d(4, 5) / size > 0.65

        palm = (all(ext.values()) and thumb_open and r_left > 0.6 and r_right > 0.6)
        scroll_pose = (ext["i"] and ext["m"] and not ext["r"] and not ext["p"]
                       and d(8, 12) / size < 0.45 and r_left > 0.45 and r_right > 0.45)

        # Media gestures are active only after NOVA has opened a video.
        if self.media_mode:
            curled = not any(ext.values())
            thumb_up = (curled and pts[4][1] < pts[3][1] - 0.18 * size)
            thumb_down = (curled and pts[4][1] > pts[3][1] + 0.18 * size)
            gesture_name = "THUMBS UP" if thumb_up else "THUMBS DOWN" if thumb_down else ""
            if gesture_name and now - self.media_gesture_last > 0.9:
                adjust_video_speed(1 if thumb_up else -1)
                self.media_gesture_last = now
                self.media_gesture_name = gesture_name
                return gesture_name + " / SPEED"
            fist = curled and not thumb_up and not thumb_down
            if fist and now - self.media_gesture_last > 0.9:
                if not vlc_command("pause"):
                    pyautogui.press("space")
                self.media_gesture_last = now
                self.media_gesture_name = "FIST / PLAY-PAUSE"
                return self.media_gesture_name

        # ---------- 1) open palm: toggle keyboard -------------------------------------
        if palm:
            if self.palm_start is None:
                self.palm_start, self.palm_anchor = now, pts[0]
            elif math.hypot(pts[0][0] - self.palm_anchor[0], pts[0][1] - self.palm_anchor[1]) > 0.8 * size:
                self.palm_start, self.palm_anchor = now, pts[0]    # hand is moving: restart
            held = now - self.palm_start
            self.palm_progress = min(held / PALM_HOLD, 1.0)
            self.palm_last = now
            if held >= PALM_HOLD and self.palm_armed:
                self.set_keyboard(not self.kb_mode)
                self.palm_armed = False
                self.palm_start = None
                self.palm_progress = 0.0
            return "PALM"
        if self.palm_start is not None and now - self.palm_last > 0.25:
            self.palm_start, self.palm_progress = None, 0.0
        if not self.palm_armed and now - self.palm_last > 0.4:
            self.palm_armed = True

        # ---------- 2) two-finger scroll ---------------------------------------------------
        if scroll_pose:
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
            if self.scroll_since is None:
                self.scroll_since = now
            if now - self.scroll_since < SCROLL_ENTER:
                return "SCROLL (hold...)"
            vx = (pts[8][0] + pts[12][0]) / 2 - (pts[5][0] + pts[9][0]) / 2
            vy = (pts[8][1] + pts[12][1]) / 2 - (pts[5][1] + pts[9][1]) / 2
            ang = math.degrees(math.atan2(vx, -vy))          # 0 = up, + = tilted right
            if self.scroll_ref is None:
                self.scroll_ref = ang
            delta = (ang - self.scroll_ref + 180) % 360 - 180
            self.cx = None
            if abs(delta) > SCROLL_DEADZONE and now - self.last_scroll > 0.03:
                speed = clamp((abs(delta) - SCROLL_DEADZONE) / 8, 0.25, 6)
                amount = max(1, int(speed * SCROLL_UNIT))
                down = (delta > 0) == SCROLL_TILT_RIGHT_IS_DOWN
                pyautogui.scroll(-amount if down else amount)
                self.last_scroll = now
                return "SCROLL DOWN" if down else "SCROLL UP"
            return "SCROLL (neutral)"
        self.scroll_since = self.scroll_ref = None

        # ---------- 3) pinch clicks ----------------------------------------------------------
        # Left pinch (thumb + index)
        if not self.left_pinched:
            if r_left < PINCH_ON and r_left < r_right and not self.right_pinched:
                self.left_pinched, self.left_start, self.left_consumed = True, now, False
                if self.try_key_press():            # typing on the on-screen keyboard: instant
                    self.left_consumed = True
        else:
            if r_left > PINCH_OFF:
                if self.dragging:
                    pyautogui.mouseUp()
                    self.dragging = False
                elif not self.left_consumed:
                    pyautogui.click()
                self.left_pinched = False
            elif (not self.dragging and not self.left_consumed
                  and now - self.left_start > DRAG_HOLD):
                pyautogui.mouseDown()
                self.dragging = True

        # Right pinch (thumb + middle)
        if not self.right_pinched:
            if r_right < PINCH_ON and r_right < r_left and not self.left_pinched:
                self.right_pinched = True
                pyautogui.rightClick()
        elif r_right > PINCH_OFF:
            self.right_pinched = False

        # ---------- 4) move cursor -------------------------------------------------------------
        freezing = (min(r_left, r_right) < FREEZE_BELOW or self.right_pinched
                    or (self.left_pinched and not self.dragging))
        if not freezing:
            self.move_cursor(pts, w, h)
        else:
            self.cx = None if not self.left_pinched else self.cx
        if self.dragging:
            return "DRAG"
        if self.left_pinched:
            return "LEFT CLICK"
        if self.right_pinched:
            return "RIGHT CLICK"
        return "CURSOR"

    # ---- thread main --------------------------------------------------------------------------
    def run(self):
        try:
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6)
            landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            log("error", f"Gesture: could not start Hand Landmarker: {e}")
            return

        cap, last_ts, window = None, 0, "NOVA - gesture view (q to quit)"
        while not self.stop_event.is_set():
            if not self.enabled.is_set():
                HUD_STATE.update(gesture="OFF", palm=0.0)
                if cap is not None:
                    cap.release()
                    cap = None
                    if SHOW_PREVIEW:
                        cv2.destroyAllWindows()
                time.sleep(0.2)
                continue
            if cap is None:
                cap = (cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if sys.platform == "win32"
                       else cv2.VideoCapture(CAMERA_INDEX))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)            # always process the newest frame
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                if not cap.isOpened():
                    log("error", "Gesture: cannot open the camera")
                    self.enabled.clear()
                    cap = None
                    continue
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)                       # mirror so it feels natural
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            now = time.monotonic()

            status = "NO HAND"
            if result.hand_landmarks:
                pts = [(p.x * w, p.y * h) for p in result.hand_landmarks[0]]
                try:
                    status = self.handle(pts, now, w, h)
                except Exception as e:
                    status = f"ERR {e}"
                for i in (4, 8, 12):
                    cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 8, (0, 255, 120), -1)
            else:
                self.on_hand_lost()

            HUD_STATE.update(gesture=status, kb=self.kb_mode, palm=self.palm_progress)
            if SHOW_PREVIEW:
                x0, x1 = int(ACTIVE_X[0] * w), int(ACTIVE_X[1] * w)
                y0, y1 = int(ACTIVE_Y[0] * h), int(ACTIVE_Y[1] * h)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 180, 0), 1)
                mode = "KEYBOARD | " if self.kb_mode else ""
                cv2.putText(frame, mode + status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
                if self.palm_progress > 0:
                    cv2.rectangle(frame, (10, 40), (10 + int(200 * self.palm_progress), 54),
                                  (0, 200, 0), -1)
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.stop_event.set()

        if cap is not None:
            cap.release()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Computer-control tools exposed to Gemini (function calling)
# --------------------------------------------------------------------------- #
HOME = Path.home()
KNOWN_FOLDERS = {"download": "Downloads", "downloads": "Downloads", "document": "Documents",
                 "documents": "Documents", "docs": "Documents", "desktop": "Desktop",
                 "picture": "Pictures", "pictures": "Pictures", "photos": "Pictures",
                  "video": "Videos", "videos": "Videos", "music": "Music", "home": ""}


def _resolve_top(name: str) -> Path:
    key = re.sub(r"\s*folder$", "", (name or "downloads").strip().lower())
    if key in KNOWN_FOLDERS:
        sub = KNOWN_FOLDERS[key]
        for base in (HOME, HOME / "OneDrive"):            # OneDrive often redirects these
            p = base / sub
            if p.is_dir():
                return p
    p = Path(name).expanduser()
    if p.is_dir():
        return p
    for base in [HOME] + [HOME / v for v in set(KNOWN_FOLDERS.values()) if v]:
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and child.name.lower() == key:
                    return child
    raise FileNotFoundError(f"Folder '{name}' not found")


def resolve_folder(name: str) -> Path:
    """Accepts 'downloads', a full path, or a nested path like 'downloads/projects/2026'."""
    raw = (name or "downloads").strip()
    p = Path(raw).expanduser()
    if p.is_absolute() and p.is_dir():
        return p
    parts = [x.strip() for x in re.split(r"[\\/]|\binside\b", raw) if x.strip()]
    cur = _resolve_top(parts[0])
    for part in parts[1:]:
        cur = find_item(part, cur, dirs_only=True)
    return cur


STOP_WORDS = {"the", "my", "a", "an", "file", "folder", "document"}
EXT_ALIASES = {"pdf": {".pdf"}, "word": {".doc", ".docx"}, "doc": {".doc", ".docx"},
               "docx": {".docx"}, "excel": {".xls", ".xlsx"}, "xlsx": {".xlsx"},
               "ppt": {".ppt", ".pptx"}, "pptx": {".pptx"}, "powerpoint": {".ppt", ".pptx"},
               "text": {".txt"}, "txt": {".txt"}, "csv": {".csv"}, "zip": {".zip"},
               "image": {".png", ".jpg", ".jpeg", ".gif", ".webp"}, "photo": {".png", ".jpg", ".jpeg"},
               "png": {".png"}, "jpg": {".jpg", ".jpeg"}, "video": {".mp4", ".mkv", ".mov"},
               "mp3": {".mp3"}, "song": {".mp3", ".wav"}}
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "appdata", "$recycle.bin", "venv", ".venv"}


def _tokens(s: str):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def _walk(folder: Path, max_depth: int = 3, cap: int = 4000):
    """Yield (depth, path) breadth-first, shallow items first."""
    level, seen = [folder], 0
    for depth in range(1, max_depth + 1):
        nxt = []
        for d in level:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                if e.name.startswith(".") or e.name.lower() in SKIP_DIRS:
                    continue
                seen += 1
                if seen > cap:
                    return
                p = Path(e.path)
                yield depth, p
                if e.is_dir(follow_symlinks=False):
                    nxt.append(p)
        level = nxt


def find_item(name: str, folder: Path, dirs_only: bool = False) -> Path:
    """Find a file/folder by approximate name. Searches the folder first, then up to 3 levels deep.
    Understands 'latest', 'latest pdf', 'newest image', and 'resume pdf' (extension as a word)."""
    low = name.lower().strip()
    children = [p for p in folder.iterdir() if not p.name.startswith(".")]
    if dirs_only:
        children = [p for p in children if p.is_dir()]
    if not children:
        raise FileNotFoundError(f"{folder.name} is empty")

    m = re.fullmatch(r"(?:the )?(?:latest|newest|last|most recent|recent)(?: (\w+))?(?: file| folder)?", low)
    if m:
        pool = [p for p in children if p.is_file()] or children
        exts = EXT_ALIASES.get((m.group(1) or "").lower())
        if exts:
            pool = [p for p in children if p.suffix.lower() in exts]
            if not pool:
                raise FileNotFoundError(f"No {m.group(1)} files in {folder.name}")
        return max(pool, key=lambda p: p.stat().st_mtime)

    q = [t for t in _tokens(low) if t not in STOP_WORDS]
    if not q:
        raise FileNotFoundError("I didn't catch the name")
    exact = [p for p in children if low in (p.name.lower(), p.stem.lower())]
    if exact:
        return exact[0]

    best = None                                             # (depth, -mtime, path)
    for depth, p in _walk(folder):
        if dirs_only and not p.is_dir():
            continue
        toks = _tokens(p.name)
        if all(t in toks or any(t in x for x in toks) for t in q):
            try:
                key = (depth, -p.stat().st_mtime)
            except OSError:
                continue
            if best is None or key < best[0]:
                best = (key, p)
    if best:
        return best[1]

    close = difflib.get_close_matches(low, [p.name.lower() for p in children], n=1, cutoff=0.55)
    if close:
        return next(p for p in children if p.name.lower() == close[0])
    raise FileNotFoundError(f"No item like '{name}' in {folder.name}")


def open_path(p):
    if sys.platform == "win32":
        os.startfile(str(p))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    n = 1
    while True:
        cand = dest.with_name(f"{dest.stem} ({n}){dest.suffix}")
        if not cand.exists():
            return cand
        n += 1


def safe(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        shown = ", ".join([repr(x) for x in a] + [f"{n}={v!r}" for n, v in k.items()])
        log("tool", f"{fn.__name__}({shown[:90]})")
        try:
            result = fn(*a, **k)
        except Exception as e:
            result = f"Error: {e}"
        log("error" if str(result).startswith("Error") else "ok", str(result)[:140])
        return result
    return wrapper


def build_tools(gesture: GestureController, stop: threading.Event):
    clipboard = {"items": [], "mode": None}     # for cut / copy -> paste

    @safe
    def open_this_pc() -> str:
        """Open This PC in Windows File Explorer."""
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", "shell:MyComputerFolder"])
            return "Opened This PC"
        open_path(HOME)
        return "Opened the home folder"

    @safe
    def close_folder(folder_name: str = "downloads") -> str:
        """Close an open File Explorer window whose title matches a folder name."""
        if sys.platform != "win32":
            return "Closing folder windows by title is currently supported on Windows."
        target = (folder_name or "downloads").strip().lower().replace(" folder", "")
        matches = []
        user32 = ctypes.windll.user32
        EnumWindows = user32.EnumWindows
        EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def visit(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if not length:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.lower()
            if "file explorer" in title or "explorer" in title or target in title:
                if target in title or (target in ("downloads", "download") and "downloads" in title):
                    matches.append(hwnd)
            return True
        EnumWindows(EnumProc(visit), 0)
        if not matches:
            return f"I couldn't find an open Explorer window for {folder_name}."
        for hwnd in matches:
            user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
        return f"Closed the {folder_name} folder window."

    @safe
    def open_video(item_name: str, folder_name: str = "videos") -> str:
        """Find and open a video file. VLC is preferred so playback speed gestures work."""
        item = find_item(item_name, resolve_folder(folder_name))
        if item.suffix.lower() not in {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".webm", ".m4v"}:
            return f"{item.name} does not look like a supported video file."
        gesture.set_media_mode(True)
        vlc = shutil.which("vlc")
        if sys.platform == "win32":
            candidates = [
                os.path.expandvars(r"%ProgramFiles%\\VideoLAN\\VLC\\vlc.exe"),
                os.path.expandvars(r"%ProgramFiles(x86)%\\VideoLAN\\VLC\\vlc.exe")
            ]
            vlc = vlc or next((x for x in candidates if os.path.isfile(x)), None)
        if vlc:
            VIDEO_RATE["value"] = 1.0
            try:
                subprocess.Popen([vlc, "--extraintf", "rc", "--rc-host",
                                  f"{VLC_RC_HOST}:{VLC_RC_PORT}", str(item)])
                VLC_RC_ENABLED.set()
            except Exception:
                VLC_RC_ENABLED.clear()
                subprocess.Popen([vlc, str(item)])
            return f"Opened {item.name} in VLC. Fist toggles play and pause; thumbs up/down change speed by 10% when the VLC remote interface is available."
        open_path(item)
        return f"Opened {item.name} in your default video player. Play and pause gesture uses Space; speed gestures require VLC."

    @safe
    def open_folder(folder_name: str = "downloads") -> str:
        """Open a folder in the file manager. Accepts downloads, documents, desktop, pictures, videos, music, a full path, or a nested path such as 'downloads/projects/2026'."""
        p = resolve_folder(folder_name)
        open_path(p)
        return f"Opened {p}"

    @safe
    def list_folder(folder_name: str = "downloads", limit: int = 10) -> str:
        """List the most recently modified items in a folder."""
        p = resolve_folder(folder_name)
        items = sorted((x for x in p.iterdir() if not x.name.startswith(".")),
                       key=lambda x: x.stat().st_mtime, reverse=True)[:limit]
        return ", ".join(x.name for x in items) or "The folder is empty"

    @safe
    def open_item(item_name: str, folder_name: str = "downloads") -> str:
        """Open a file (PDF, doc, image, ...) or sub-folder by approximate name, searching inside folder_name and its sub-folders. Examples: 'resume pdf', 'latest pdf', 'invoices'. folder_name may be a nested path."""
        item = find_item(item_name, resolve_folder(folder_name))
        open_path(item)
        return f"Opened {item.name}"

    @safe
    def cut_item(item_name: str, folder_name: str = "downloads") -> str:
        """Cut a file or folder (to be moved later with paste_item). 'latest' means the newest item."""
        item = find_item(item_name, resolve_folder(folder_name))
        clipboard.update(items=[item], mode="cut")
        return f"Cut {item.name}. Say where to paste it."

    @safe
    def copy_item(item_name: str, folder_name: str = "downloads") -> str:
        """Copy a file or folder (to be pasted later with paste_item)."""
        item = find_item(item_name, resolve_folder(folder_name))
        clipboard.update(items=[item], mode="copy")
        return f"Copied {item.name}. Say where to paste it."

    @safe
    def paste_item(destination_folder: str) -> str:
        """Paste the previously cut or copied item into the destination folder."""
        if not clipboard["items"]:
            return "Nothing has been cut or copied yet."
        dest_dir = resolve_folder(destination_folder)
        done = []
        for src in clipboard["items"]:
            dest = unique_dest(dest_dir / src.name)
            if clipboard["mode"] == "cut":
                shutil.move(str(src), str(dest))
            elif src.is_dir():
                shutil.copytree(src, dest)
            else:
                shutil.copy2(src, dest)
            done.append(dest.name)
        verb = "Moved" if clipboard["mode"] == "cut" else "Copied"
        if clipboard["mode"] == "cut":
            clipboard.update(items=[], mode=None)
        return f"{verb} {', '.join(done)} to {dest_dir.name}"

    @safe
    def create_folder(folder_name: str, parent_folder: str = "documents") -> str:
        """Create a new folder inside a parent folder."""
        path = resolve_folder(parent_folder) / folder_name
        path.mkdir(parents=True, exist_ok=True)
        return f"Created {path}"

    @safe
    def take_screenshot() -> str:
        """Take a screenshot of the whole screen and save it in Pictures/Krishna_Screenshots."""
        out_dir = HOME / "Pictures" / "Krishna_Screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
        pyautogui.screenshot().save(path)
        return f"Saved screenshot to {path}"

    @safe
    def open_application(app_name: str) -> str:
        """Open an application by name, e.g. notepad, calculator, chrome, vs code."""
        name = app_name.strip().lower()
        if sys.platform == "win32":
            apps = {"notepad": "notepad.exe", "calculator": "calc.exe", "paint": "mspaint.exe",
                    "file explorer": "explorer.exe", "explorer": "explorer.exe",
                    "command prompt": "cmd.exe", "task manager": "taskmgr.exe",
                    "settings": "ms-settings:", "chrome": "chrome", "edge": "msedge",
                    "firefox": "firefox", "word": "winword", "excel": "excel",
                    "powerpoint": "powerpnt", "vs code": "code", "spotify": "spotify"}
            subprocess.Popen(f'start "" "{apps.get(name, name)}"', shell=True)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-a", app_name])
        else:
            subprocess.Popen([name.replace(" ", "-")])
        return f"Opening {app_name}"

    @safe
    def open_website(url: str) -> str:
        """Open a website URL in the default browser."""
        if not re.match(r"^https?://", url):
            url = "https://" + url
        webbrowser.open(url)
        return f"Opened {url}"

    @safe
    def search_web(query: str) -> str:
        """Search Google for a query in the default browser."""
        webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
        return f"Searching for {query}"

    @safe
    def search_edge(query: str) -> str:
        """Search the web in Microsoft Edge."""
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)
        if sys.platform == "win32":
            subprocess.Popen(["cmd", "/c", "start", "", "msedge", url], shell=False)
        else:
            webbrowser.open(url)
        return f"Searching Edge for {query}"

    @safe
    def daily_highlights() -> str:
        """Ask Gemini with Google Search grounding for today's important headlines."""
        return "DAILY_HIGHLIGHTS_REQUEST"

    @safe
    def type_text(text: str) -> str:
        """Type text into whichever window is currently focused (dictation)."""
        time.sleep(0.3)
        pyautogui.write(text, interval=0.01)
        return "Typed it"

    @safe
    def press_keys(keys: str) -> str:
        """Press a key or shortcut such as 'enter', 'ctrl+c', 'ctrl+v', 'alt+tab', 'win+d'."""
        pyautogui.hotkey(*[k.strip() for k in keys.lower().split("+")])
        return f"Pressed {keys}"

    @safe
    def get_current_time() -> str:
        """Get the current local date and time."""
        return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

    @safe
    def set_gesture_control(enabled: bool) -> str:
        """Turn the webcam hand-gesture mouse control on or off."""
        gesture.set_enabled(enabled)
        return "Gesture control " + ("on" if enabled else "off")

    @safe
    def show_keyboard(visible: bool) -> str:
        """Show or hide the on-screen keyboard."""
        gesture.set_keyboard(visible)
        return "Keyboard " + ("shown" if visible else "hidden")

    @safe
    def shutdown_assistant() -> str:
        """Shut down NOVA completely (voice assistant and gesture control)."""
        threading.Timer(2.5, stop.set).start()    # let the goodbye be spoken first
        return "Shutting down"

    return [open_this_pc, close_folder, open_video, open_folder, list_folder, open_item,
            cut_item, copy_item, paste_item, create_folder, take_screenshot,
            open_application, open_website, search_web, search_edge,
            type_text, press_keys, get_current_time, set_gesture_control, show_keyboard,
            shutdown_assistant]


# --------------------------------------------------------------------------- #
# Voice assistant
# --------------------------------------------------------------------------- #
def find_wake(text: str):
    """Return the text after the wake word, or None if 'NOVA' was not heard."""
    tokens = re.findall(r"[a-z']+", text.lower())
    for i, t in enumerate(tokens):
        if t in WAKE_WORDS or difflib.SequenceMatcher(None, t, "nova").ratio() >= 0.8:
            return " ".join(tokens[i + 1:])
    return None


FILLER = re.compile(r"\b(please|nova|can you|could you|would you|will you|kindly|for me|now)\b")
FOLDER_RE = r"(downloads?|documents?|docs|desktop|pictures?|photos|videos?|music|home|this pc)"
APP_RE = (r"(notepad|calculator|paint|chrome|edge|firefox|word|excel|powerpoint|vs code|spotify|"
          r"file explorer|explorer|settings|task manager|command prompt)")



GEMINI_RETRYABLE = {408, 429, 500, 502, 503, 504}
COMPLEX_RE = re.compile(r"\b(explain|why|how does|how do|write|summari[sz]e|compare|difference|"
                        r"translate|essay|story|plan|calculate|code|poem)\b")


def strip_think(text: str) -> str:
    """Remove <think>...</think> reasoning that some Qwen builds leak into the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"^.*?</think>", "", text, flags=re.S).strip()


def _is_transport_error(e: Exception) -> bool:
    return isinstance(e, (httpx.TransportError, TimeoutError, ConnectionError, OSError))


def classify_gemini(e: Exception) -> str:
    """'retry' (temporary) | 'next_model' | 'no_thinking' | 'fatal' (retrying is pointless)."""
    msg = str(e).lower()
    if genai_errors is not None and isinstance(e, genai_errors.APIError):
        code = getattr(e, "code", None)
        if "api key not valid" in msg or "api_key_invalid" in msg or code in (401, 403):
            return "fatal"
        if code in GEMINI_RETRYABLE:
            if code == 429 and ("limit: 0" in msg or "per day" in msg or "perday" in msg):
                return "next_model"              # daily quota gone for this model
            return "retry"
        if code == 400 and "thinking" in msg:
            return "no_thinking"
        return "next_model"                      # 404 model not found, other 400s
    return "retry" if _is_transport_error(e) else "next_model"


def diagnose_gemini(e: Exception, model: str) -> str:
    msg, low, code = str(e), str(e).lower(), getattr(e, "code", None)
    if "api key not valid" in low or "api_key_invalid" in low:
        why = "API key rejected - create a new one at aistudio.google.com/apikey."
    elif code == 403:
        why = "Access denied (403) - key lacks permission, or the API isn't available in your region."
    elif code == 401:
        why = "Not authenticated (401) - API key missing or wrong."
    elif code == 404:
        why = f"Model '{model}' not found - check KRISHNA_GEMINI_MODEL / KRISHNA_GEMINI_FALLBACK_MODELS."
    elif code == 400 and ("thinking" in low or "temperature" in low):
        why = "Gemini 3.x rejected a generation setting (thinking / sampling)."
    elif code == 429:
        why = "Rate or quota limit (429) - wait a minute or check your limits."
    elif code in (500, 502, 503, 504):
        why = f"Gemini server spike / overload ({code}) - temporary."
    elif _is_transport_error(e):
        why = "Cannot reach Google's servers - check internet, VPN or firewall."
    else:
        why = "Unexpected error."
    return f"{why} [{type(e).__name__}: {msg[:200]}]"


class VoiceAssistant(threading.Thread):
    """Hybrid assistant: local Ollama (Qwen) and Gemini, each covering for the other.

    One shared conversation memory (self.messages) is used by both, so switching
    models mid-conversation keeps context. Gemini calls use retries with exponential
    backoff, a second model, and a circuit breaker so a server spike never makes
    every request slow."""
    def __init__(self, stop: threading.Event, gesture: GestureController):
        super().__init__(daemon=True)
        self.stop_event = stop
        self.gesture = gesture
        self.processing = threading.Event()
        self.cancel_current = threading.Event()
        self.sleeping = False
        self.whatsapp_state = None
        self.whatsapp_contact = None
        self.whatsapp_message = None
        self.contacts_file = APP_DIR / "krishna_contacts.json"
        self.ollama_client = ollama.Client(host=OLLAMA_HOST, timeout=30)
        self.ollama_think_ok = True
        self.tool_list = build_tools(gesture, stop)
        self.tools = {f.__name__: f for f in self.tool_list}
        self.ollama_tool_specs = [self._ollama_tool_spec(fn) for fn in self.tool_list]
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self.gemini_client = None
        self.gemini_thinking_ok = True
        self.gemini_fails = 0
        self.gemini_down_until = 0.0
        if GEMINI_API_KEY and genai is not None and types is not None:
            try:
                self.gemini_client = genai.Client(
                    api_key=GEMINI_API_KEY,
                    http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
                log("sys", f"Gemini configured: {', '.join(GEMINI_MODELS)} "
                      f"(thinking={GEMINI_THINKING_LEVEL}, routing={ROUTING})")
            except Exception as e:
                log("error", f"Gemini unavailable: {e}")

    @staticmethod
    def _ollama_tool_spec(fn):
        properties, required = {}, []
        for name, param in inspect.signature(fn).parameters.items():
            ann = param.annotation
            typ = "boolean" if ann is bool else "integer" if ann is int else "number" if ann is float else "string"
            properties[name] = {"type": typ}
            if param.default is inspect.Parameter.empty:
                required.append(name)
        return {"type": "function", "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or fn.__name__,
            "parameters": {"type": "object", "properties": properties, "required": required}
        }}

    def _trim_history(self):
        # Trim whole conversation turns, never leave orphaned tool-call messages.
        while len(self.messages) > MAX_CHAT_MESSAGES + 1:
            next_user = next(
                (i for i in range(2, len(self.messages))
                 if self.messages[i].get("role") == "user"),
                None
            )
            if next_user is None:
                break
            self.messages = [self.messages[0]] + self.messages[next_user:]

    def listen(self, rec, mic, timeout=4, limit=6):
        try:
            with mic as source:
                audio = rec.listen(source, timeout=timeout, phrase_time_limit=limit)
            raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if self.sleeping and samples.size:
                peak = float(np.max(np.abs(samples)))
                rms = float(np.sqrt(np.mean(samples * samples)))
                # A clap is a short, high-peak transient; tune threshold for room noise.
                if peak > 14000 and rms > 1800 and peak / max(rms, 1) > 4.0:
                    self.sleeping = False
                    log("ok", "Clap detected: waking NOVA.")
                    return "__CLAP_WAKE__"
            text = rec.recognize_google(audio, language=SPEECH_LANGUAGE)
            return text
        except (sr.WaitTimeoutError, sr.UnknownValueError):
            return None
        except sr.RequestError as e:
            log("error", f"Speech service error: {e}")
            time.sleep(1)
            return None
        except OSError as e:
            log("error", f"Speech audio conversion/process error: {e}")
            time.sleep(1)
            return None

    def _load_whatsapp_contacts(self):
        """Load a user-maintained {display_name: international_phone_number} JSON map."""
        if not self.contacts_file.exists():
            template = {}
            self.contacts_file.write_text(
                json.dumps(template, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8")
            return None
        try:
            data = json.loads(self.contacts_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            return {
                str(name).strip().casefold(): {
                    "name": str(name).strip(),
                    "phone": str(phone).strip()
                }
                for name, phone in data.items()
                if str(name).strip()
            }
        except (OSError, json.JSONDecodeError):
            return {}

    def _send_whatsapp_desktop(self, phone: str, message: str):
        """Open the recipient in WhatsApp Desktop using its registered URI protocol."""
        if sys.platform != "win32":
            return "WhatsApp Desktop automation is currently configured for Windows only."

        digits = re.sub(r"\D", "", phone)
        if not digits:
            return "The saved contact number is invalid."

        # WhatsApp Desktop registers the whatsapp:// protocol on supported installations.
        # The URI opens the chat and pre-fills the message; Enter submits it after confirmation.
        query = urllib.parse.urlencode({"phone": digits, "text": message})
        desktop_uri = "whatsapp://send?" + query

        try:
            os.startfile(desktop_uri)
        except Exception as e:
            log("error", f"Could not open WhatsApp Desktop URI: {e}")
            return ("I couldn't launch WhatsApp Desktop. Check that the desktop app is installed "
                    "and registered for the whatsapp:// link. Nothing was sent by NOVA.")

        # Give the desktop client time to activate and load the target chat.
        time.sleep(8)

        try:
            user32 = ctypes.windll.user32
            candidates = []
            EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

            def visit(hwnd, _):
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if "whatsapp" in buf.value.lower():
                    candidates.append(hwnd)
                return True

            user32.EnumWindows(EnumProc(visit), 0)
            if not candidates:
                return ("I opened the WhatsApp Desktop link, but couldn't verify its window. "
                        "Please check the desktop app; the message may be pre-filled but not sent.")

            hwnd = candidates[0]
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
            time.sleep(1.0)
            pyautogui.press("enter")
            time.sleep(1.5)
            return ("I opened the chat in WhatsApp Desktop and pressed Enter to submit the "
                    "confirmed message. Please verify it appears in the conversation.")
        except Exception as e:
            log("error", f"WhatsApp Desktop interaction failed: {e}")
            return ("WhatsApp Desktop opened, but I couldn't complete the send action. "
                    "Please check the chat; the message may still be pre-filled.")

    def _whatsapp_command(self, raw: str):
        """Small, confirmation-gated, send-only WhatsApp voice workflow."""
        t = " ".join(re.sub(r"[^a-z0-9+ ]", " ", raw.lower()).split())

        if re.fullmatch(r"(?:cancel|cancel message|cancel whatsapp|never mind)", t):
            self.whatsapp_state = self.whatsapp_contact = self.whatsapp_message = None
            return "WhatsApp message cancelled."

        start_whatsapp = (
            re.fullmatch(r"(?:send )?(?:a |the )?whatsapp message", t)
            or re.fullmatch(r"send message on whatsapp", t)
            or re.fullmatch(r"send whatsapp", t)
            or ("whatsapp" in t and any(word in t.split() for word in ("send", "message")))
        )
        if self.whatsapp_state is None and start_whatsapp:
            contacts = self._load_whatsapp_contacts()
            if contacts is None:
                return (f"I created {self.contacts_file.name}. Add your contacts and their full "
                        "international phone numbers, then ask me to send a WhatsApp message.")
            if not contacts:
                return "Your contacts file is empty or invalid. Please edit krishna_contacts.json."
            self.whatsapp_state = "recipient"
            return "Who should I send the WhatsApp message to? Use a name from your contacts file."

        if self.whatsapp_state == "recipient":
            contacts = self._load_whatsapp_contacts() or {}
            contact = contacts.get(t.casefold())
            if not contact:
                names = ", ".join(v["name"] for v in contacts.values())
                return f"I couldn't find {raw} in your contacts. Available names: {names}. Say the contact name, or cancel."
            phone = re.sub(r"[\s().-]", "", contact["phone"])
            if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
                return f"The phone number saved for {contact['name']} is not in international format. Fix it in krishna_contacts.json."
            self.whatsapp_contact = {"name": contact["name"], "phone": phone}
            self.whatsapp_state = "message"
            return f"What message should I send to {contact['name']}?"

        if self.whatsapp_state == "message":
            if len(raw.strip()) < 1:
                return "I didn't catch the message. Please say it again, or say cancel."
            self.whatsapp_message = raw.strip()
            self.whatsapp_state = "confirm"
            return (f"Please review. Recipient: {self.whatsapp_contact['name']}. "
                    f"Message: {self.whatsapp_message}. Say 'confirm send' to send, "
                    "or say 'change message' or 'cancel'.")

        if self.whatsapp_state == "confirm":
            if t in ("change message", "edit message", "change the message"):
                self.whatsapp_state = "message"
                return "Okay. Tell me the revised message."
            if t in ("confirm send", "yes send", "send it"):
                contact = self.whatsapp_contact
                message = self.whatsapp_message
                self.whatsapp_state = self.whatsapp_contact = self.whatsapp_message = None
                log("sys", f"Using WhatsApp Desktop for {contact['name']}.")
                return self._send_whatsapp_desktop(contact["phone"], message)
            return "I haven't sent anything. Say 'confirm send', 'change message', or 'cancel'."

        return None

    def local_command(self, raw: str):
        t = re.sub(r"[^a-z0-9 ]", " ", raw.lower())
        t = " ".join(FILLER.sub(" ", t).split())
        T = self.tools

        whatsapp_reply = self._whatsapp_command(raw)
        if whatsapp_reply is not None:
            return whatsapp_reply

        def run(name, ok=None, **kw):
            result = str(T[name](**kw))
            return result if result.startswith("Error") or ok is None else ok

        if re.fullmatch(r"(?:mute yourself|mute|be quiet)", t):
            mute_speech(True)
            return "Voice output muted."
        if re.fullmatch(r"(?:unmute yourself|unmute|speak again)", t):
            mute_speech(False)
            return "Voice output restored."
        if re.fullmatch(r"(?:go to sleep|sleep|sleep mode)", t):
            self.sleeping = True
            return "Going to sleep. Clap or say Hey NOVA to wake me."
        if re.fullmatch(r"(?:wake up|wake yourself)", t):
            self.sleeping = False
            return "I'm awake."
        if re.fullmatch(r"(?:stop processing|cancel that|cancel request)", t):
            self.cancel_current.set()
            return "Stopping the current request."
        if re.fullmatch(r"(?:daily highlights|today.s highlights|news highlights)", t):
            return self._gemini_daily_highlights()
        if re.fullmatch(r"(?:open|show|go to) (?:this pc|my computer|computer)", t):
            return run("open_this_pc")
        m = re.fullmatch(rf"(?:close|shut) (?:the )?{FOLDER_RE}(?: folder)?", t)
        if m:
            return run("close_folder", folder_name=m.group(1))
        m = re.fullmatch(r"(?:open|play) (?:the )?video (?:file )?(.+?)(?: from| in)?(?: the)? (videos?|downloads?|desktop)?", t)
        if m:
            return run("open_video", item_name=m.group(1), folder_name=m.group(2) or "videos")
        m = re.fullmatch(r"(?:open|play) (?:the )?(.+?) video(?: file)?(?: in| from)?(?: the)? (videos?|downloads?|desktop)?", t)
        if m:
            return run("open_video", item_name=m.group(1), folder_name=m.group(2) or "videos")
        if re.fullmatch(r"(?:pause|play|resume) (?:the )?(?:video|player)", t):
            if not vlc_command("pause"):
                pyautogui.press("space")
            return "Toggled video playback."
        edge_match = re.fullmatch(r"(?:search )?(?:edge|microsoft edge) (?:for )?(.+)", t)
        if edge_match:
            return run("search_edge", query=edge_match.group(1).strip())
        search_match = re.fullmatch(r"(?:search|google) (?:google )?(?:for )?(.+)", t)
        if search_match:
            return run("search_web", query=search_match.group(1).strip())
        if re.search(r"\bscreen ?shot\b", t):
            return run("take_screenshot", "Screenshot saved.")
        if re.fullmatch(r"(?:show|open|bring up|turn on|start|display)(?: the)?(?: on screen)? keyboard", t):
            return run("show_keyboard", "Keyboard is up.", visible=True)
        if re.fullmatch(r"(?:hide|close|turn off|stop|remove)(?: the)?(?: on screen)? keyboard", t):
            return run("show_keyboard", "Keyboard hidden.", visible=False)
        if re.fullmatch(r"(?:turn on|start|enable|activate)(?: the)? gesture(?: control)?", t):
            return run("set_gesture_control", "Gesture control on.", enabled=True)
        if re.fullmatch(r"(?:turn off|stop|disable|deactivate)(?: the)? gesture(?: control)?", t):
            return run("set_gesture_control", "Gesture control off.", enabled=False)
        if re.fullmatch(r"(what time is it|what is the time|what s the time|tell me the time|current time|time)", t):
            return run("get_current_time")
        if re.fullmatch(r"(?:shut ?down|quit|exit)(?: assistant)?", t):
            run("shutdown_assistant")
            return "Shutting down. Goodbye."
        if re.fullmatch(r"(?:open|show|go to)(?: the)? this pc", t):
            return run("open_this_pc")
        m = re.fullmatch(rf"(?:open|show|go to)(?: the)? {FOLDER_RE}(?: folder)?", t)
        if m:
            return run("open_folder", f"Opening {m.group(1)}.", folder_name=m.group(1))
        m = re.fullmatch(rf"open {APP_RE}", t)
        if m:
            return run("open_application", f"Opening {m.group(1)}.", app_name=m.group(1))
        m = re.fullmatch(rf"(cut|copy) (?:the )?(.+?)(?: (?:from|in|of)(?: the)? {FOLDER_RE}(?: folder)?)?", t)
        if m:
            fn = "cut_item" if m.group(1) == "cut" else "copy_item"
            return run(fn, item_name=m.group(2), folder_name=m.group(3) or "downloads")
        m = re.fullmatch(rf"paste(?: it| that| the file)?(?: in| into| to| on| at)?(?: the)? {FOLDER_RE}(?: folder)?", t)
        if m:
            return run("paste_item", destination_folder=m.group(1))
        m = re.fullmatch(r"open (?:the |my )?(.+?)(?: (?:from|in|inside|of|within)(?: the)? (.+?))?", t)
        if m:
            try:
                result = str(T["open_item"](item_name=m.group(1), folder_name=m.group(2) or "downloads"))
            except Exception:
                return None
            return None if result.startswith("Error") else result
        return None

    def handle_command(self, command: str) -> str:
        try:
            reply = self.local_command(command)
        except Exception as e:
            log("error", f"Local command error: {e}")
            reply = None
        if reply == "DAILY_HIGHLIGHTS_REQUEST":
            return self._gemini_daily_highlights()
        return reply if reply else self.ask(command)

    # ------------------------------------------------------------------ Ollama
    @staticmethod
    def _coerce_args(fn, args):
        """Small local models often send 'true' as a string or add unknown keys: tidy that up."""
        params = inspect.signature(fn).parameters
        out = {}
        for k, v in (args or {}).items():
            if k not in params:
                continue
            ann = params[k].annotation
            try:
                if ann is bool and isinstance(v, str):
                    v = v.strip().lower() in ("true", "yes", "1", "on")
                elif ann is int and not isinstance(v, int):
                    v = int(float(v))
                elif ann is float and not isinstance(v, float):
                    v = float(v)
                elif ann is str and not isinstance(v, str):
                    v = str(v)
            except (TypeError, ValueError):
                pass
            out[k] = v
        return out

    def _ollama_chat(self):
        kw = dict(model=OLLAMA_MODEL, messages=self.messages, tools=self.ollama_tool_specs,
                  keep_alive=OLLAMA_KEEP_ALIVE,
                  options={"temperature": 0.3, "num_ctx": OLLAMA_NUM_CTX,
                           "num_predict": OLLAMA_NUM_PREDICT})
        for attempt in range(2):                      # one quick retry covers a cold model load
            try:
                if self.ollama_think_ok:              # skip Qwen's slow "thinking" phase
                    try:
                        return self.ollama_client.chat(think=False, **kw)
                    except TypeError:                 # old ollama-python without `think`
                        self.ollama_think_ok = False
                    except ollama.ResponseError as e:
                        if "think" not in str(e).lower():
                            raise
                        self.ollama_think_ok = False  # this model has no thinking mode
                return self.ollama_client.chat(**kw)
            except (ConnectionError, TimeoutError, httpx.TransportError) as e:
                if attempt == 1:
                    raise
                log("error", f"Ollama not answering ({type(e).__name__}), retrying once...")
                time.sleep(1.5)

    def _ollama_round(self) -> str:
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._ollama_chat()
            msg = response.message
            calls = getattr(msg, "tool_calls", None)
            if calls:
                self.messages.append({"role": "assistant", "content": msg.content or "",
                                      "tool_calls": [c.model_dump(exclude_none=True) for c in calls]})
                for call in calls:
                    name = call.function.name
                    fn = self.tools.get(name)
                    try:
                        if fn is None:
                            result = f"Unknown tool: {name}"
                        else:
                            result = str(fn(**self._coerce_args(fn, call.function.arguments)))
                    except Exception as e:
                        result = f"Error running {name}: {e}"
                    self.messages.append({"role": "tool", "name": name, "content": result})
                continue
            return strip_think(msg.content or "")
        return "I couldn't complete that request. Please try again more simply."

    def _ollama_warmup(self):
        """Load the model into memory now so the first real question isn't slow."""
        try:
            self.ollama_client.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": "hi"}],
                                    keep_alive=OLLAMA_KEEP_ALIVE, options={"num_predict": 1})
            log("ok", "Ollama model warmed up.")
        except Exception as e:
            log("error", f"Ollama warm-up skipped: {e}")

    # ------------------------------------------------------------------ Gemini
    def _gemini_ok(self):
        self.gemini_fails, self.gemini_down_until = 0, 0.0

    def _gemini_fail(self, hard=False):
        self.gemini_fails += 1
        if hard or self.gemini_fails >= BREAKER_FAILS:
            pause = 3600 if hard else BREAKER_COOLDOWN
            self.gemini_down_until = time.monotonic() + pause
            log("error", f"Gemini paused for {pause}s" + (" (fix the API key and restart)" if hard else
                  " after repeated errors - local model only until then."))

    def _gemini_contents(self):
        """Rebuild a clean user/model turn list from the shared memory (text only)."""
        turns = []
        for m in self.messages[1:]:
            text = (m.get("content") or "").strip()
            if m.get("role") not in ("user", "assistant") or not text:
                continue
            role = "user" if m["role"] == "user" else "model"
            if turns and turns[-1][0] == role:
                turns[-1][1] += "\n" + text          # Gemini 3 wants strictly alternating turns
            else:
                turns.append([role, text])
        while turns and turns[0][0] != "user":
            turns.pop(0)
        return [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in turns]

    def _gemini_config(self, with_tools=True):
        cfg = {"max_output_tokens": 1024}            # thinking tokens count toward this limit
        if with_tools:
            cfg.update(system_instruction=SYSTEM_PROMPT, tools=self.tool_list,
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(
                           maximum_remote_calls=MAX_TOOL_ROUNDS + 3))
        if self.gemini_thinking_ok and GEMINI_THINKING_LEVEL:
            try:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=GEMINI_THINKING_LEVEL)
            except Exception:                         # old SDK: run `pip install -U google-genai`
                self.gemini_thinking_ok = False
                log("error", "Your google-genai is too old for thinking_level; run: pip install -U google-genai")
        return types.GenerateContentConfig(**cfg)

    def _gemini_round(self, deadline_s: float) -> str:
        if self.gemini_client is None:
            raise RuntimeError("Gemini is not configured")
        if time.monotonic() < self.gemini_down_until:
            raise RuntimeError("Gemini is paused after repeated errors")
        deadline = time.monotonic() + deadline_s
        contents = self._gemini_contents()
        last = None
        for model in GEMINI_MODELS:
            for attempt in range(GEMINI_RETRIES):
                try:
                    resp = self.gemini_client.models.generate_content(
                        model=model, contents=contents, config=self._gemini_config())
                    text = (resp.text or "").strip()
                    if not text:
                        raise RuntimeError("Gemini returned no text")
                    self._gemini_ok()
                    return text
                except Exception as e:
                    last, kind = e, classify_gemini(e)
                    log("error", f"Gemini {model} try {attempt + 1}/{GEMINI_RETRIES}: {diagnose_gemini(e, model)}")
                    if kind == "fatal":
                        self._gemini_fail(hard=True)
                        raise
                    if kind == "no_thinking":
                        self.gemini_thinking_ok = False
                        continue
                    if kind == "next_model" or attempt == GEMINI_RETRIES - 1:
                        break
                    delay = GEMINI_BACKOFF * (2 ** attempt) + random.uniform(0, 0.5)
                    if time.monotonic() + delay > deadline:
                        break
                    time.sleep(delay)
            if time.monotonic() >= deadline:
                break
        self._gemini_fail()
        raise last or RuntimeError("Gemini failed")

    def _gemini_daily_highlights(self) -> str:
        if self.gemini_client is None:
            return "Gemini is not configured, so I can't fetch grounded daily highlights yet."
        try:
            search_tool = types.Tool(google_search=types.GoogleSearch())
            cfg = types.GenerateContentConfig(
                tools=[search_tool], max_output_tokens=700,
                system_instruction="Summarize current news accurately. Include dates and distinguish confirmed facts from developing reports.")
            prompt = ("Give me 5 concise daily highlights for today, covering major world, "
                      "India, technology/science and business developments. Use Google Search "
                      "grounding, prioritize reliable recent sources, and mention the date.")
            resp = self.gemini_client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt, config=cfg)
            return (resp.text or "I couldn't retrieve today's highlights.").strip()
        except Exception as e:
            log("error", f"Daily highlights failed: {e}")
            return "I couldn't retrieve daily highlights from Gemini right now."

    def _gemini_selftest(self):
        """Background check at startup: prints exactly why Gemini works or doesn't."""
        for i, model in enumerate(GEMINI_MODELS):
            for attempt in range(2 if i == 0 else 1):
                try:
                    r = self.gemini_client.models.generate_content(
                        model=model, contents="Reply with the single word: OK",
                        config=self._gemini_config(with_tools=False))
                    log("ok", f"Gemini OK with {model}: {(r.text or '').strip()[:20]!r}")
                    return
                except Exception as e:
                    kind = classify_gemini(e)
                    log("error", f"Gemini test {model}: {diagnose_gemini(e, model)}")
                    if kind == "fatal":
                        self._gemini_fail(hard=True)
                        return
                    if kind == "no_thinking":
                        self.gemini_thinking_ok = False
                    elif kind != "retry":
                        break
                    time.sleep(GEMINI_BACKOFF * (attempt + 1))
        log("error", "Gemini is not responding right now; Ollama will handle everything until it recovers.")

    # ------------------------------------------------------------------ routing
    def _route(self, text: str):
        gem_ok = self.gemini_client is not None and time.monotonic() >= self.gemini_down_until
        complex_q = len(text.split()) > 14 or bool(COMPLEX_RE.search(text.lower()))
        if gem_ok and (ROUTING == "gemini" or (ROUTING == "auto" and complex_q)):
            return ["gemini", "ollama"]
        return ["ollama", "gemini"]

    def ask(self, text: str) -> str:
        started = time.perf_counter()
        base = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        errors = {}
        for i, backend in enumerate(self._route(text)):
            mark = len(self.messages)
            try:
                if backend == "ollama":
                    answer = self._ollama_round()
                else:
                    answer = self._gemini_round(GEMINI_PRIMARY_DEADLINE if i == 0 else GEMINI_DEADLINE)
                if self.cancel_current.is_set():
                    del self.messages[mark:]
                    return "Request cancelled."
                if not answer.strip():
                    raise RuntimeError("empty reply")
                self.messages.append({"role": "assistant", "content": answer})
                self._trim_history()
                label = f"Ollama {OLLAMA_MODEL}" if backend == "ollama" else "Gemini"
                HUD_STATE["model"] = label
                log("sys", f"{label}: {time.perf_counter() - started:.2f}s")
                return answer
            except Exception as e:
                del self.messages[mark:]              # drop half-finished tool chatter
                errors[backend] = e
                log("error", f"{backend} failed: {type(e).__name__}: {e}")
        del self.messages[base:]                      # forget the unanswered question
        if self.gemini_client is None:
            return "I'm having trouble reaching Ollama. Please check that Ollama is running."
        return ("Both Ollama and Gemini are unavailable right now, but quick commands like "
                "opening folders or taking screenshots still work.")

    def _watch_interrupts(self):
        """Listen for emergency voice controls only while a model request is running."""
        rec = sr.Recognizer()
        rec.pause_threshold = 0.45
        rec.non_speaking_duration = 0.25
        try:
            mic = sr.Microphone()
        except Exception as e:
            log("error", f"Interrupt microphone unavailable: {e}")
            return
        while self.processing.is_set() and not self.stop_event.is_set():
            try:
                with mic as source:
                    audio = rec.listen(source, timeout=1.0, phrase_time_limit=3)
                heard = rec.recognize_google(audio, language=SPEECH_LANGUAGE).lower()
                if "stop processing" in heard or "cancel that" in heard:
                    self.cancel_current.set()
                    log("ok", "Voice interrupt received.")
                    return
                if "mute yourself" in heard:
                    mute_speech(True)
                    self.cancel_current.set()
                    log("ok", "Assistant muted and current response cancelled.")
                    return
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                continue
            except Exception as e:
                log("error", f"Interrupt listener: {e}")
                return

    def run(self):
        try:
            listing = self.ollama_client.list()
            names = [getattr(m, "model", "") or "" for m in getattr(listing, "models", [])]
            if names and OLLAMA_MODEL not in names and f"{OLLAMA_MODEL}:latest" not in names:
                log("error", f"Ollama is running but '{OLLAMA_MODEL}' isn't installed. Run: ollama pull {OLLAMA_MODEL}")
            else:
                log("ok", f"Ollama ready: {OLLAMA_MODEL} at {OLLAMA_HOST}")
            threading.Thread(target=self._ollama_warmup, daemon=True).start()
        except Exception as e:
            log("error", f"Ollama is not reachable: {e}")
            if self.gemini_client is None:
                log("sys", "Start Ollama and run: ollama pull " + OLLAMA_MODEL)
        if self.gemini_client is not None:
            threading.Thread(target=self._gemini_selftest, daemon=True).start()

        rec = sr.Recognizer()
        rec.dynamic_energy_threshold = True
        rec.pause_threshold = 0.6
        rec.non_speaking_duration = 0.4
        try:
            mic = sr.Microphone()
            with mic as source:
                rec.adjust_for_ambient_noise(source, duration=1)
        except Exception as e:
            log("error", f"Microphone problem: {e}")
            return

        speak("NOVA is ready. Say hey NOVA to wake me up.")
        active_until = 0.0
        while not self.stop_event.is_set():
            set_state("listening" if time.time() < active_until else "idle")
            text = self.listen(rec, mic, timeout=2 if self.sleeping else 4, limit=6)
            if not text:
                continue
            if text == "__CLAP_WAKE__":
                speak("I'm awake.")
                active_until = time.time() + FOLLOWUP_WINDOW
                continue
            remainder = find_wake(text)
            if remainder is not None:
                command = remainder
                self.sleeping = False
            elif self.sleeping:
                log("heard", text)
                continue
            elif time.time() < active_until:          # follow-up in an ongoing conversation
                command = text
            else:
                log("heard", text)                    # not for me: show dimmed, ignore
                continue
            if not command.strip():
                speak("Yes?")
                set_state("listening")
                command = self.listen(rec, mic, timeout=6, limit=10)
                if not command:
                    continue
            log("you", command)
            set_state("thinking")
            self.cancel_current.clear()
            self.processing.set()
            watcher = threading.Thread(target=self._watch_interrupts, daemon=True)
            watcher.start()
            try:
                response = self.handle_command(command)
            finally:
                self.processing.clear()
            watcher.join(timeout=0.2)
            if self.cancel_current.is_set():
                log("ok", "Current processing cancelled.")
                active_until = time.time() + FOLLOWUP_WINDOW
                continue
            speak(response)
            active_until = time.time() + FOLLOWUP_WINDOW


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    stop = threading.Event()
    root = tk.Tk()
    sw, sh = pyautogui.size()
    HUD(root, stop)
    keyboard = OnScreenKeyboard(root, sw, sh)
    HUD_STATE["model"] = f"Ollama {OLLAMA_MODEL}"
    log("sys", f"NOVA online. Primary: Ollama {OLLAMA_MODEL}. Routing: {ROUTING}. "
               f"Gemini: {', '.join(GEMINI_MODELS) if GEMINI_API_KEY else 'off (no API key)'}")
    log("sys", "Double-click the sphere to shrink it to an orb.")
    gesture = GestureController(stop, keyboard)
    assistant = VoiceAssistant(stop, gesture)

    gesture.start()
    assistant.start()
    try:
        keyboard.run(stop)          # Tk must own the main thread
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        gesture.on_hand_lost()
        print("Bye!")


if __name__ == "__main__":
    main()
