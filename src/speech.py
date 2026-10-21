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
# Each sentence starts on its first word: Piper's leading silence is cut,
# its trailing one shortened to a breath (seconds).
SILENCE_LEVEL = 300
LEAD_SECONDS = 0.01
TAIL_SECONDS = 0.12
# Silence added between two sentences: a pause, not a gap.
PAUSE_SECONDS = 0.25
CODE_BLOCK = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]*)`")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
MARKUP = re.compile(r"^\s*(?:#+|>|[-*+]|\d+[.)]|\|)\s*|[*_~|]+", re.MULTILINE)
# Words the French voice says wrong, mostly English ones, written the way
# they sound in French. Keys are lowercase; the longest match wins.
PRONUNCIATIONS = {
    "jarvis": "Jarvice",
    # git
    "git": "guite", "github": "guite heub", "commit": "commite",
    "commits": "commites", "push": "pouche", "pull": "poule",
    "pull request": "poule ricouest", "merge": "meurdje",
    "branch": "branntche", "feature": "fitcheur", "release": "rilize",
    "readme": "ride mi",
    # code
    "bug": "beug", "bugs": "beugues", "debug": "dibeug", "fix": "fixe",
    "build": "bilde", "deploy": "diploï", "framework": "frèmeweurk",
    "backend": "bakènde", "frontend": "fronnte ènde",
    "workflow": "weurkflo", "update": "eupdéte", "check": "tchèque",
    "refactor": "rifactor", "token": "tokène", "tokens": "tokènes",
    "prompt": "prommpte", "log": "logue", "logs": "logues",
    "string": "strinng", "array": "arré", "callback": "colbak",
    "endpoint": "ènndpoïnte", "timeout": "taïmaoute", "thread": "srède",
    "worker": "weurkeur", "hook": "houk", "lint": "linnte",
    "linter": "linnteur", "input": "inepoute", "output": "aoutepoute",
    "layout": "léaoute", "design": "dizaïne", "provider": "provaïdeur",
    "rate limit": "réte limite", "sandbox": "sannde boxe",
    "true": "trou", "false": "folse",
    # tools
    "python": "païtonne", "javascript": "djavascripte",
    "typescript": "taïpscripte", "shell": "chèle", "docker": "dokeur",
    "api": "A P I", "json": "djé sonne", "email": "imèle",
}
WORDS = re.compile(r"\b(" + "|".join(
    sorted(map(re.escape, PRONUNCIATIONS), key=len, reverse=True))
    + r")\b", re.IGNORECASE)
TAG = re.compile(r"^\s*\[(?:verified|not verified)[^\]]*\]\s*", re.IGNORECASE)

_lock = threading.Lock()
_player: subprocess.Popen[bytes] | None = None
# Bumped by stop(): a Piper thread of an older answer stops on its own.
_generation = 0


def tts_command() -> str | None:
    """What reads the answers: "piper", a system command, or None."""
    if piper_ready():
        return "piper"
    return next((name for name in TTS_COMMANDS if shutil.which(name)), None)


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


def warm_up() -> None:
    """Load the Piper voice in the background, so the first answer is
    read as soon as it arrives."""
    if piper_ready():
        threading.Thread(target=piper_voice, daemon=True).start()


def trimmed(chunk: Any) -> bytes:
    """The sentence's audio without the silence around it."""
    audio = chunk.audio_int16_array.reshape(-1)
    loud = (abs(audio) > SILENCE_LEVEL).nonzero()[0]
    if not len(loud):
        return b""
    rate = chunk.sample_rate * chunk.sample_channels
    start = max(0, int(loud[0]) - int(LEAD_SECONDS * rate))
    end = min(len(audio), int(loud[-1]) + int(TAIL_SECONDS * rate))
    return audio[start:end].tobytes()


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
    text = WORDS.sub(lambda word: PRONUNCIATIONS[word[0].lower()], text)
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


def start(command: list[str],
          generation: int) -> subprocess.Popen[bytes] | None:
    """Run `command` unless stop() was called since `generation`."""
    global _player
    with _lock:
        if generation != _generation:
            return None
        _player = subprocess.Popen(
            command, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return _player


def play(command: list[str], generation: int) -> bool:
    """start() and wait for the end; False once the reading was stopped."""
    player = start(command, generation)
    if player is None:
        return False
    player.wait()
    return generation == _generation


def write_wav(path: Path, chunk: Any, frames: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setframerate(chunk.sample_rate)
        wav.setsampwidth(chunk.sample_width)
        wav.setnchannels(chunk.sample_channels)
        wav.writeframes(frames)


def read_with_piper(text: str, generation: int) -> None:
    """Play the first sentence as soon as it is ready, and synthesize the
    rest into one file meanwhile: starting the player costs over half a
    second, so one player per sentence would leave a gap before each."""
    from piper import SynthesisConfig
    config = SynthesisConfig(speaker_id=PIPER_SPEAKER,
                             length_scale=PIPER_LENGTH_SCALE)
    player = str(audio_player())
    with tempfile.TemporaryDirectory(prefix="jarvis-voice-") as tmp:
        try:
            chunks = iter(piper_voice().synthesize(text, syn_config=config))
            first = next(chunks, None)
            if first is None:
                return
            write_wav(Path(tmp) / "first.wav", first, trimmed(first))
            playing = start([player, str(Path(tmp) / "first.wav")],
                            generation)
            if playing is None:
                return
            rest = [chunk for chunk in chunks]
            if rest:
                pause = bytes(2 * int(PAUSE_SECONDS * first.sample_rate
                                      * first.sample_channels))
                write_wav(Path(tmp) / "rest.wav", first,
                          pause.join(trimmed(chunk) for chunk in rest))
            playing.wait()
            if rest:
                play([player, str(Path(tmp) / "rest.wav")], generation)
        except Exception:  # noqa: BLE001  (the voice must not stop a turn)
            return


def speak(answer: str) -> bool:
    """Start reading `answer` in the background; False if nothing is read."""
    command = tts_command()
    text = spoken_text(answer)
    if command is None or not text:
        return False
    stop()
    generation = _generation
    if command == "piper":
        threading.Thread(target=read_with_piper, args=(text, generation),
                         daemon=True).start()
    else:
        threading.Thread(target=play, daemon=True, args=(
            [command, *voice_args(command), text], generation)).start()
    return True
