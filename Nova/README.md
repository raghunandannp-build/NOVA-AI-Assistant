# NOVA AI Assistant

NOVA is a Windows-focused, Python desktop voice assistant that combines local AI, optional Gemini access, webcam hand-gesture controls, speech output, and WhatsApp Desktop message launching.

> **Project status:** Personal/experimental project. Hardware, Windows speech voices, camera drivers, Ollama models, and WhatsApp Desktop versions can affect behavior. Test actions before relying on them.

## Features

- **Voice interaction:** Wake phrase `Hey NOVA`, speech recognition, spoken replies, sleep/wake, mute, and stop-processing commands.
- **AI responses:** Ollama is the default local model backend. Gemini is optional and can be configured as a fallback or selected as the preferred route.
- **Gesture controls:** MediaPipe hand tracking and OpenCV for cursor movement, clicking, dragging, scrolling, and an on-screen keyboard.
- **Video gestures:** Play/pause and playback-speed gestures, with VLC integration where available and keyboard fallbacks.
- **Windows actions:** Open folders and applications, browse/search, and perform supported desktop actions.
- **WhatsApp Desktop:** Uses the registered `whatsapp://` URI to open a chat with a prepared message. The user confirms before the send workflow proceeds.

## Platform and requirements

NOVA is designed primarily for **Windows 10/11**.

Recommended:
- 64-bit Windows
- Python 3.11 (64-bit)
- A working microphone and speakers/headphones
- A webcam for gesture controls
- [Ollama](https://ollama.com/) for local AI responses
- WhatsApp Desktop installed and signed in for WhatsApp integration

Some features depend on permissions and installed software. Tkinter is part of the standard Windows Python installer; ensure the Tcl/Tk option is included.

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/NOVA-AI-Assistant.git
cd NOVA-AI-Assistant
```

Replace `YOUR_USERNAME` with the GitHub account/repository owner.

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, you can run the interpreter directly with `.venv\Scripts\python.exe` or adjust the execution policy for your user according to your organization's policy.

### 3. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

**Microphone note:** SpeechRecognition uses PyAudio for microphone access. If the PyAudio install fails, use a compatible PyAudio wheel for your Python 3.11 x64 installation, then rerun the requirements command. Do not switch to a different Python version without checking package compatibility.

### 4. Install and start Ollama

Install [Ollama for Windows](https://ollama.com/download/windows), then open PowerShell:

```powershell
ollama pull qwen3.5:0.8b
ollama serve
```

If Ollama is already running in the background, you do not need to start a second server. The default NOVA model is `qwen3.5:0.8b` and the default endpoint is `http://127.0.0.1:11434`.

### 5. Run NOVA

```powershell
python nova.py
```

The first launch downloads the MediaPipe hand-landmarker model into a local `models` folder. An internet connection is required for this first download and for Google speech recognition.

## Optional Gemini configuration

NOVA can run with Ollama alone. To enable Gemini, create an API key in [Google AI Studio](https://aistudio.google.com/apikey), then set it as a user environment variable. Do not paste the key into source code or commit it to GitHub.

For the current PowerShell session:

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
python nova.py
```

To persist it for your Windows user:

```powershell
[Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "YOUR_API_KEY", "User")
```

Close and reopen the terminal after setting a persistent variable.

Optional configuration variables supported by the current source:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | unset | Enables Gemini |
| `KRISHNA_OLLAMA_MODEL` | `qwen3.5:0.8b` | Ollama model name |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server URL |
| `KRISHNA_KEEP_ALIVE` | `10m` | Ollama model keep-alive |
| `KRISHNA_NUM_CTX` | `4096` | Ollama context size |
| `KRISHNA_NUM_PREDICT` | `160` | Maximum generated tokens |
| `KRISHNA_GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model name |
| `KRISHNA_GEMINI_FALLBACK_MODELS` | `gemini-3.6-flash` | Comma-separated fallback models |
| `KRISHNA_GEMINI_THINKING` | `low` | Gemini thinking level |
| `KRISHNA_ROUTING` | `ollama` | `ollama`, `gemini`, or `auto` |

The `KRISHNA_` prefix is retained in these environment variable names for compatibility with the existing source configuration.

## WhatsApp Desktop setup

1. Install and sign in to WhatsApp Desktop.
2. Make sure Windows opens `whatsapp://` links with WhatsApp.
3. Run NOVA once. It creates `krishna_contacts.json` beside the Python file if the file does not already exist.
4. Add contacts using international phone numbers, including the country code:

```json
{
  "Alex": "+919876543210",
  "Sam": "+447700900123"
}
```

Keep this file private. It contains personal contact information and should not be committed to a public repository.

The voice flow asks for the recipient and message, reads the message back, and requires an explicit confirmation. NOVA then opens the WhatsApp Desktop chat and attempts to submit the prepared message. This is UI automation, not a delivery receipt. Always verify the message in WhatsApp. Do not use it for emergency or time-critical communication.

## Voice and female voice selection

NOVA tries to select an installed female-sounding Windows speech voice by checking known voice names and metadata. The selected voice depends on what Windows has installed. If no matching voice is available, install a suitable speech voice in Windows Settings and restart NOVA.

## Gesture cheat sheet

The current source documents these gestures:

| Action | Gesture |
|---|---|
| Move cursor | Move index fingertip |
| Left click | Touch thumb and index finger |
| Drag | Hold the left pinch |
| Right click | Touch thumb and middle finger |
| Scroll | Hold index and middle fingers up; tilt to scroll |
| Toggle on-screen keyboard | Hold an open palm still |
| Type on on-screen keyboard | Move over a key and pinch |
| Video play/pause | Make a fist |
| Video speed | Thumbs up/down |

Gesture behavior can vary with camera position, lighting, and hand visibility. Keep the camera view clear and use the keyboard/mouse as a fallback.

## Voice commands

Examples include:

- `Hey NOVA, open downloads`
- `Hey NOVA, open This PC`
- `Hey NOVA, close downloads folder`
- `go to sleep`
- `Mute yourself`
- `Stop processing`
- `daily highlights`
- `Hey NOVA, shut down`

The speech recognizer is configured for `en-IN` in the current source. Recognition is performed through Google's online speech-recognition service, so internet access is required for voice transcription.

## Troubleshooting

### `ModuleNotFoundError`
Activate the `.venv` and reinstall dependencies:

```powershell
python -m pip install -r requirements.txt
```

Make sure `python --version` reports Python 3.11.

### Microphone is unavailable
Check Windows microphone privacy permissions, the selected input device, and PyAudio installation. Close other applications that may be exclusively using the microphone.

### Ollama is unavailable
Check that Ollama is installed and running, then verify the model is present:

```powershell
ollama list
ollama run qwen3.5:0.8b
```

### No speech output
Check Windows output device and volume. NOVA uses `pyttsx3`; the available voice is selected from installed Windows speech voices. Run the Python script from a terminal to inspect its TTS logs.

### Camera or gesture controls do not work
Allow camera access in Windows privacy settings, close other applications using the webcam, and check that the correct camera index is configured in `nova.py`.

### WhatsApp does not open
Confirm WhatsApp Desktop is installed, signed in, and registered as the Windows handler for `whatsapp://` links. Verify the international phone number in `krishna_contacts.json`.

## Privacy and security

- Never commit API keys, `.env` files, phone-number contact files, credentials, logs containing private data, or personal recordings.
- Keep `krishna_contacts.json` local and private.
- Voice transcription uses Google's online recognition service.
- Gemini sends prompts to Google's API when enabled.
- Ollama runs locally by default, but its model and server configuration are user-controlled.
- Desktop automation can interact with open windows. Review commands and confirm sensitive actions.
- Use a private repository if you are unsure whether the source contains personal information.

## Repository hygiene

Before pushing changes, check:

```powershell
git status
git diff --cached
```

If a secret was committed, deleting it in a later commit is not enough. Revoke/rotate the exposed key and remove it from repository history.

## License

No license is granted unless a `LICENSE` file is added to this repository. If you want others to use, modify, and redistribute NOVA, choose and add an appropriate open-source license before publishing.
