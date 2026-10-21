"""Read the final answer aloud with a text-to-speech voice.

Only the prose is spoken: code blocks, markdown markup and URLs are
dropped (inline code keeps its text), and an answer that is nothing but
code is not read at all.

The voice is Piper's French "pierre" (fr_FR-upmc-medium, `make voice`
downloads it into ~/.cache/jarvis/piper), a little quicker than normal.
Without it, the system voice reads: `say` on macOS (Thomas, or the one
named by JARVIS_VOICE), `espeak` elsewhere.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from functools import cache
from pathlib import Path
from typing import Any

TTS_COMMANDS = ("say", "espeak-ng", "espeak")
PLAYERS = ("afplay", "paplay", "aplay")
MAX_SPOKEN_CHARS = 1500
DEFAULT_VOICE = {"say": "Thomas", "espeak-ng": "fr", "espeak": "fr"}
VOICE_ENV = "JARVIS_VOICE"
# Words per minute: a little quicker than the default, like an assistant.
SAY_RATE = "190"
PIPER_DIR = Path(os.environ.get("JARVIS_PIPER_DIR",
                                Path.home() / ".cache" / "jarvis" / "piper"))
PIPER_MODEL = PIPER_DIR / "fr_FR-upmc-medium.onnx"
PIPER_SPEAKER = 1  # "pierre"; 0 is "jessica"
# Below 1 speaks faster: 0.9 is about 10% quicker, still easy to follow.
PIPER_LENGTH_SCALE = 0.9
CODE_BLOCK = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]*)`")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
MARKUP = re.compile(r"^\s*(?:#+|>|[-*+]|\d+[.)]|\|)\s*|[*_~|]+", re.MULTILINE)
TAG = re.compile(r"^\s*\[(?:verified|not verified)[^\]]*\]\s*", re.IGNORECASE)

_lock = threading.Lock()
_player: subprocess.Popen[bytes] | None = None
# Bumped by stop(): a Piper thread of an older answer stops on its own.
_generation = 0
# Why the last reading failed, shown by /voice; "" when it worked.
_last_error = ""


def tts_command() -> str | None:
    """What reads the answers: "piper", a system command, or None."""
    if piper_ready():
        return "piper"
    return system_command()


def system_command() -> str | None:
    return next((name for name in TTS_COMMANDS if shutil.which(name)), None)


def status() -> str:
    """Engine, player and last failure, for /voice."""
    command = tts_command()
    if command is None:
        return "aucune synthese vocale (make voice, say ou espeak)"
    text = command if command != "piper" else (
        f"piper ({PIPER_MODEL.name}, lecteur {audio_player()})")
    if not PIPER_MODEL.exists():
        text += f", modele absent de {PIPER_DIR} (make voice)"
    return text + (f"\nderniere erreur : {_last_error}" if _last_error else "")


def audio_player() -> str | None:
    return next((name for name in PLAYERS if shutil.which(name)), None)


def piper_ready() -> bool:
    if not PIPER_MODEL.exists() or audio_player() is None:
        return False
    try:
        import piper  # noqa: F401
    except ImportError:
        return False
    return True


@cache
def piper_voice() -> Any:
    """Loaded once: loading the model takes about a second."""
    from piper import PiperVoice
    return PiperVoice.load(str(PIPER_MODEL))


def voice_args(command: str) -> list[str]:
    """Options choosing the voice; none when `say` lacks the voice."""
    voice = os.environ.get(VOICE_ENV) or DEFAULT_VOICE[command]
    if command != "say":
        return ["-v", voice]
    voices = subprocess.run(["say", "-v", "?"], capture_output=True,
                            text=True, check=False).stdout
    known = any(line.startswith(voice + " ") for line in voices.splitlines())
    return (["-v", voice] if known else []) + ["-r", SAY_RATE]


def spoken_text(answer: str) -> str:
    """The prose of `answer`, without code or markdown; "" if none."""
    text = TAG.sub("", answer)
    text = CODE_BLOCK.sub(" ", text)
    text = INLINE_CODE.sub(r"\1", text)
    text = LINK.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = MARKUP.sub("", text)
    text = " ".join(text.split())
    if len(text) > MAX_SPOKEN_CHARS:
        text = text[:MAX_SPOKEN_CHARS].rsplit(" ", 1)[0] + "..."
    return text if re.search(r"[^\W\d_]{2}", text) else ""


def stop() -> None:
    """Cut the answer being read, if any."""
    global _player, _generation
    with _lock:
        _generation += 1
        if _player is not None and _player.poll() is None:
            _player.terminate()
        _player = None


def play_safely(command: list[str], generation: int) -> None:
    """play() from a thread of its own: a failure is kept for /voice."""
    global _last_error
    try:
        play(command, generation)
    except Exception as error:  # noqa: BLE001  (must not stop a turn)
        _last_error = f"{command[0]} : {type(error).__name__}: {error}"


def play(command: list[str], generation: int) -> bool:
    """Run `command` unless stop() was called since `generation`; wait
    for it from a Piper thread. False once the reading was stopped."""
    global _player
    with _lock:
        if generation != _generation:
            return False
        _player = subprocess.Popen(
            command, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        player = _player
    player.wait()
    return generation == _generation


def read_with_piper(text: str, generation: int) -> None:
    """Synthesize sentence by sentence and play each one as it is ready,
    so a long answer starts at once. When Piper fails before any sound,
    the system voice reads instead."""
    global _last_error
    player = audio_player()
    spoke = False
    with tempfile.TemporaryDirectory(prefix="jarvis-voice-") as tmp:
        try:
            from piper import SynthesisConfig
            config = SynthesisConfig(speaker_id=PIPER_SPEAKER,
                                     length_scale=PIPER_LENGTH_SCALE)
            chunks = piper_voice().synthesize(text, syn_config=config)
            for index, chunk in enumerate(chunks):
                if not chunk.audio_int16_bytes:
                    continue
                path = Path(tmp) / f"{index}.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setframerate(chunk.sample_rate)
                    wav.setsampwidth(chunk.sample_width)
                    wav.setnchannels(chunk.sample_channels)
                    wav.writeframes(chunk.audio_int16_bytes)
                spoke = True
                if not play([str(player), str(path)], generation):
                    return
            if not spoke:
                _last_error = ("piper n'a produit aucun son (donnees "
                               "espeak-ng introuvables ?)")
        except Exception as error:  # noqa: BLE001  (must not stop a turn)
            _last_error = f"piper : {type(error).__name__}: {error}"
    command = system_command()
    if not spoke and command is not None:
        play_safely([command, *voice_args(command), text], generation)


def speak(answer: str) -> bool:
    """Start reading `answer` in the background; False if nothing is read."""
    command = tts_command()
    text = spoken_text(answer)
    if command is None or not text:
        return False
    global _last_error
    stop()
    generation = _generation
    _last_error = ""
    if command == "piper":
        threading.Thread(target=read_with_piper, args=(text, generation),
                         daemon=True).start()
    else:
        threading.Thread(target=play_safely, daemon=True, args=(
            [command, *voice_args(command), text], generation)).start()
    return True
