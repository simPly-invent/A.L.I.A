"""Read the final answer aloud with a text-to-speech voice.

Only the prose is spoken: code blocks, markdown markup and URLs are
dropped (inline code keeps its text), and an answer that is nothing but
code is not read at all.

On Apple Silicon the voice is XTTS-v2's " Black", on the GPU
(about 2 GB, loaded in the background by warm_up(): the TUI shows its
progress), when FRIDAY_TTS=xtts (--tts xtts, /voice xtts). By default it
is Kokoro-82M's French "siwis", light and natural; where Kokoro is not
installed, or with FRIDAY_TTS=piper, Piper's French
"pierre" (fr_FR-upmc-medium). `make voice` downloads them. Without either,
the system voice reads: `say` on macOS (Thomas, or the one named by
FRIDAY_VOICE), `espeak` elsewhere.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import itertools
import json
import logging
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import warnings
import wave
from collections import deque
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from . import latency

TTS_COMMANDS = ("say", "espeak-ng", "espeak")
PLAYERS = ("afplay", "paplay", "aplay")
DEFAULT_VOICE = {"say": "Thomas", "espeak-ng": "fr", "espeak": "fr"}
VOICE_ENV = "FRIDAY_VOICE"
# say's rate, in words per minute.
SAY_RATE = "190"
# Voices: change a name, then run `make voice`. XTTS_VOICE is one of the
# model's built-in voices, listed in xtts_voices.json.
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_VOICE = "Ana Florence"
# A voice to clone instead, when this folder holds .wav files: clean
# French speech, 20 to 90 s in all. The built-in voices speak French
# with an English voice, and drift back to it at the end of sentences;
# a French one does not. Its latents are computed once (a few seconds),
# then kept beside the files until they change.
XTTS_CLONE_DIR = Path(os.environ.get(
    "FRIDAY_VOICE_DIR", Path.home() / ".local" / "share" / "friday" / "voice"))
XTTS_CLONE_FILE = ".latents.pt"
# All of each file is heard (30 s by default), and up to
# XTTS_CLONE_TONE_SECONDS of the whole for the intonation (6 by default).
XTTS_CLONE_SECONDS = 90
XTTS_CLONE_TONE_SECONDS = 30
XTTS_CLONE_RATE = 22050
# Piper voices: https://huggingface.co/rhasspy/piper-voices
PIPER_VOICE = "fr_FR-upmc-medium"
PIPER_SPEAKER = 1  # multi-voice model: 1 is "pierre", 0 "jessica"
PIPER_DIR = Path(os.environ.get("FRIDAY_PIPER_DIR",
                                Path.home() / ".cache" / "friday" / "piper"))
PIPER_MODEL = PIPER_DIR / f"{PIPER_VOICE}.onnx"
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
# Below 1 speaks faster.
PIPER_LENGTH_SCALE = 0.9
# Kokoro-82M (about 330 MB, Apache 2.0): a light neural voice, about six
# times faster than it speaks on a Mac's CPU, more natural than Piper.
# Its French voice is a woman's, "siwis". It gets whole sentences: it
# reads the colons and parentheses itself.
KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_LANG = "f"
KOKORO_VOICE = "ff_siwis"
KOKORO_SPEED = 1.1
KOKORO_RATE = 24000
KOKORO_PAUSE_SECONDS = 0.3
ENGINE_ENV = "FRIDAY_TTS"
# Kokoro, light and natural; Piper where Kokoro is not installed (it is
# only on Apple Silicon) or failed to load. FRIDAY_TTS (--tts, /voice)
# picks another one.
DEFAULT_ENGINE = "kokoro"
XTTS_SPEED = 1.25
# XTTS gets whole sentences, grouped up to XTTS_PIECE_CHARS (its limit
# in French is 273), each piece in one call, never streamed in chunks:
# cut up, it loses its diction. The first pieces are shorter
# (XTTS_FIRST_PIECES), for the voice to start sooner; the next one is
# synthesized while one plays. A last
# piece under XTTS_MIN_CHARS goes with the one before: XTTS hums on very
# short inputs. The audio is capped by the text length, cutting a hum.
XTTS_PIECE_CHARS = 250
XTTS_FIRST_PIECES = (100, 130, 170, 220)
XTTS_MIN_CHARS = 30
# XTTS's limit for French: past it XTTS would cut the text itself, with
# spaCy (not installed, the reading stopped), so a longer sentence is cut
# at its commas, or between words, before.
XTTS_MAX_CHARS = 273
# While the model writes, XTTS starts as soon as the whole sentences
# written fill its first piece, then takes the next ones as they fill
# the next piece: each call still gets whole sentences, as one piece.
# XTTS synthesizes about as fast as it speaks, often a little slower: the
# voice starts once enough is synthesized for the rest to be ready before
# it is needed, at the speed measured on the pieces already done, plus
# this margin. No gap between the pieces then.
XTTS_SMOOTH_MARGIN = 1.1
# Peak of the audio sent to the sound card: a louder XTTS piece is
# scaled down, not clipped (clipping crackles). Each piece fades in and
# out over FADE_SECONDS, so that a cut never clicks.
XTTS_PEAK = 0.95
FADE_SECONDS = 0.01
# XTTS's pauses: after a period it is silent for 0.8 to 1.4 s, and
# crackles softly at the end of the sentence. A pause (quieter than
# SILENCE_LEVEL) longer than XTTS_GATE_SECONDS becomes true silence, cut
# to XTTS_MAX_PAUSE_SECONDS.
XTTS_GATE_SECONDS = 0.08
XTTS_MAX_PAUSE_SECONDS = 0.35
XTTS_TEMPERATURE = 0.65
XTTS_TOP_P = 0.8
XTTS_SECONDS_PER_CHAR = 0.11
XTTS_EXTRA_SECONDS = 1.0
XTTS_SPOKEN_SECONDS_PER_CHAR = 0.055
XTTS_RATE = 24000
# With FRIDAY_TTS_CHECK=1, what XTTS said is checked by Whisper against
# the text (1.5 to 3 s a piece): what follows the text's last word
# (invented syllables, a hum) is cut, and a piece read with a part
# missing (XTTS stopped in the middle, then babbled) or with invented
# words is synthesized again, at most CHECK_RETRIES times; the best
# reading is kept. Off by default: XTTS synthesizes slower than it
# speaks on a Mac (x1.35 on an M-series GPU), and each check or new try
# was a gap of several seconds in the reading. Without Whisper (`make
# voice`) it is off.
CHECK_ENV = "FRIDAY_TTS_CHECK"
CHECK_RATE = 16000
CHECK_RETRIES = 2
# Letters of the text found in what Whisper heard (a good reading:
# 0.94 to 1), and letters heard that are not in the text (up to 0.09):
# Whisper writes "Python" where XTTS read "païtonne", so the bounds are
# loose.
CHECK_MIN_COVER = 0.85
CHECK_MAX_EXTRA = 0.15
# Whisper times the end of a word short: the cut goes to the first
# silence of CHECK_GAP_SECONDS after it, at most CHECK_TAIL_SECONDS later.
CHECK_TAIL_SECONDS = 0.6
CHECK_GAP_SECONDS = 0.06
# Cut when nothing more is heard but the audio goes on this long.
CHECK_HUM_SECONDS = 0.8
# The last word heard must be one of the text's last CHECK_END_WORDS:
# otherwise Whisper misheard the end, and nothing is cut.
CHECK_END_WORDS = 2
# Warm-up steps: label, progress at their end, expected seconds.
WARM_STEPS = (("chargement de PyTorch", 0.1, 5),
              ("chargement du modele XTTS", 0.75, 45),
              ("prechauffage du GPU", 1.0, 8))
WARM_PASSES = 2
# Silence kept around each Piper sentence (seconds).
SILENCE_LEVEL = 300
LEAD_SECONDS = 0.01
TAIL_SECONDS = 0.12
# Pause between two sentences (seconds).
PAUSE_SECONDS = 0.25
# Pauses after titles and sentence ends (long), colons (short), before
# asides; marked with private-use characters in the spoken text.
LONG_PAUSE_SECONDS = 0.5
SHORT_PAUSE_SECONDS = 0.3
ASIDE_PAUSE_SECONDS = 0.2
# Said when the answer is slow to come (acknowledge()): written for each
# message (src/ack.py), synthesized into ACK_DIR as the turn starts.
ACK_DIR = Path(os.environ.get("FRIDAY_ACK_DIR",
                              Path.home() / ".cache" / "friday" / "ack"))
LONG_PAUSE = "\ue000"
SHORT_PAUSE = "\ue001"
ASIDE_PAUSE = "\ue002"
PAUSE_MARKS = re.compile(f"([{LONG_PAUSE}{SHORT_PAUSE}{ASIDE_PAUSE}])")
# Followed by a space: not the dot of main.py or 3.12, nor 8080:8000.
SENTENCE_END = re.compile(r"([.!?])\s+")
COLON = re.compile(r":\s+")
# " (" opening an aside, not main(x).
ASIDE = re.compile(r"\s+\(")
HEADING = re.compile(r"^\s*(?:#{1,6}\s+\S.*|\*\*[^*]+\*\*:?|__[^_]+__:?)\s*$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+•▪|]|\d+[.)])\s")
HEADING_MAX_CHARS = 60
CODE_BLOCK = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]*)`")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
MARKUP = re.compile(r"^\s*(?:#+|>|[-*+]|\d+[.)]|\|)\s*|[*_~|]+", re.MULTILINE)
# Respellings for the French voice: "words" in any case, "acronyms" in
# exact case; plurals included, longest entry first.
PRONUNCIATIONS = json.loads(
    (Path(__file__).parent / "pronunciations.json").read_text("utf-8"))
# Emoji and symbols the voice would describe aloud.
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U000E0000-\U000E007F\u2190-\u21FF"
    "\u2300-\u23FF\u25A0-\u27BF\u2900-\u297F\u2B00-\u2BFF"
    "\u2022\u200D\u20E3\uFE0E\uFE0F]+")
# Formulas: XTTS stumbles on their symbols, humming or skipping the rest
# of the sentence. LaTeX between $ (or $$) and a few plain ones are said.
MATH = re.compile(r"\${1,2}([^$\n]+?)\${1,2}")
MATH_WORDS = [(re.compile(pattern), words) for pattern, words in (
    (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r" \1 sur \2 "),
    (r"\\sqrt\{([^{}]*)\}", r" racine de \1 "),
    (r"\^\{?2\}?", " au carré "),
    (r"\^\{?3\}?", " au cube "),
    (r"\^\{?([^{}\s]+)\}?", r" puissance \1 "),
    (r"_\{?([^{}\s]+)\}?", r" \1 "),
    (r"\\(?:times|cdot)|\*|×", " fois "),
    (r"\\(?:leq?)|≤|<=", " inférieur ou égal à "),
    (r"\\(?:geq?)|≥|>=", " supérieur ou égal à "),
    (r"\\neq|≠|!=", " différent de "),
    (r"=", " égale "),
    (r"<", " inférieur à "),
    (r">", " supérieur à "),
    (r"\+", " plus "),
    (r"(?<=\S)\s*[-−]\s*(?=\S)", " moins "),
    (r"/", " sur "),
    (r"\\pi|π", " pi "),
    (r"[{}]", " "),
)]
# A formula written plainly, operators between spaces: "a + b = c".
OPERATOR = re.compile(r"(?<=[\w²³)])\s+([=+×])\s+(?=[\w(])")
OPERATORS = {"=": " égale ", "+": " plus ", "×": " fois "}
SUPERSCRIPT = re.compile(r"[²³]")
SUPERSCRIPTS = {"²": " au carré", "³": " au cube"}
NEXT_LINE = re.compile(r"^\s*[*_]*\s*Next\s*:", re.IGNORECASE)
# Copied by the model from its history (ChatSession.remember): not said.
TOOLS_NOTE = re.compile(r"\[tools used this turn:.*", re.IGNORECASE)
TAG = re.compile(r"^\s*\[(?:verified|not verified)[^\]]*\]\s*", re.IGNORECASE)
# Where a rewriter takes over the reading (src/voice_rewrite.py): a code
# block or a table.
REWRITTEN_START = re.compile(r"^\s*(?:```|~~~|\|)")

# A text to read and the position in the answer it reads up to; a part of
# audio: 16-bit frames, rate, pause after it, answer position at its end;
# on_progress(answer position, seconds of audio about to play).
Text = tuple[str, int]
Audio = tuple[bytes, int, float, int]
Progress = Callable[[int, float], None]
# The rest of an answer as it is said, from what was said and that rest;
# None to read it as written.
Rewrite = Callable[[str, str], "str | None"]
# Inside a piece, the text shown runs no further than this share of it
# before its audio has ended: the estimate of its length may be short.
READ_SHARE_BEFORE_END = 0.9
# How often the sound card is checked for room, and for stop() (seconds).
WRITE_WAIT_SECONDS = 0.005

_lock = threading.Lock()
# PortAudio is not thread-safe: the voice's output stream and the
# listener's microphone are opened and closed one at a time, and the
# device list is read again (Pa_Terminate, which frees every stream)
# only while no output stream plays; otherwise the voice writes into
# freed memory and the process crashes (SIGSEGV, heap corruption).
portaudio_lock = threading.Lock()
_outputs = 0  # output streams open
_player: subprocess.Popen[bytes] | None = None
# The acknowledgment being said, if any.
_ack: subprocess.Popen[bytes] | None = None
# Bumped by stop() to cancel the readings in progress.
_generation = 0
# Readings in progress, synthesis included.
_reading = 0
# The reading of the turn's answer: its first sound is timed (latency).
_timed_generation = -1
# The last texts given to the voice, acknowledgments included: what the
# microphone hears of them is friday's echo, not the user (src/listen.py).
_voiced: deque[str] = deque(maxlen=40)


def voiced_text() -> str:
    """What friday said or is saying lately (voiced)."""
    return " ".join(list(_voiced))


ENGINES = ("piper", "xtts", "kokoro", "pocket", "supertonic")
# Two engines to compare with Kokoro, chosen only on request.
EXTRA_ENGINES = ("pocket", "supertonic")
EXTRA_MODULES = {"pocket": "pocket_tts", "supertonic": "supertonic"}
EXTRA_VOICES = {"pocket": "estelle", "supertonic": "F1"}
POCKET_LANGUAGE = "french_24l"
_extra: dict[str, Any] = {}
_extra_errors: dict[str, str] = {}
_extra_lock = threading.Lock()


def extra_ready(engine: str) -> bool:
    """`engine` (one of EXTRA_ENGINES) chosen, installed, and its loading
    has not failed."""
    return (os.environ.get(ENGINE_ENV, DEFAULT_ENGINE) == engine
            and engine not in _extra_errors and audio_player() is not None
            and importlib.util.find_spec(EXTRA_MODULES[engine]) is not None)


def extra_model(engine: str) -> tuple[Any, Any]:
    """The model of `engine` and its French voice, loaded once."""
    with _extra_lock:
        if engine not in _extra:
            try:
                quiet_libraries()
                if engine == "pocket":
                    from pocket_tts import TTSModel
                    model = TTSModel.load_model(language=POCKET_LANGUAGE)
                    voice = model.get_state_for_audio_prompt(
                        EXTRA_VOICES[engine])
                else:
                    from supertonic import TTS
                    model = TTS(auto_download=True)
                    voice = model.get_voice_style(
                        voice_name=EXTRA_VOICES[engine])
                _extra[engine] = (model, voice)
            except Exception as error:
                _extra_errors[engine] = str(error)
                raise
        return _extra[engine]


def extra_audio(engine: str, text: str) -> tuple[Any, int]:
    """16-bit mono audio of `text` by `engine`, and its rate."""
    import numpy as np
    model, voice = extra_model(engine)
    with _synth_lock:
        if engine == "pocket":
            wav = model.generate_audio(voice, text).numpy()
        else:
            wav, _ = model.synthesize(text=text, voice_style=voice, lang="fr")
    samples = np.clip(np.asarray(wav).reshape(-1), -1.0, 1.0)
    return (samples * 32767).astype(np.int16), int(model.sample_rate)


def warm_extra(engine: str) -> None:
    try:
        extra_audio(engine, "Bonjour.")
    except Exception:  # noqa: BLE001
        return
# The engines whose audio friday synthesizes and plays itself.
NEURAL = ENGINES


def set_engine(engine: str) -> None:
    """Read the next answers with `engine` (one of ENGINES): the
    choice of FRIDAY_TTS, read again at each sentence."""
    if engine not in ENGINES:
        raise ValueError(f"moteur inconnu : {engine!r} ({', '.join(ENGINES)})")
    os.environ[ENGINE_ENV] = engine


def tts_command() -> str | None:
    """What reads the answers: "xtts", "kokoro", "piper", a system
    command, or None."""
    if xtts_ready():
        return "xtts"
    if kokoro_ready():
        return "kokoro"
    for engine in EXTRA_ENGINES:
        if extra_ready(engine):
            return engine
    if piper_ready():
        return "piper"
    return next((name for name in TTS_COMMANDS if shutil.which(name)), None)


def audio_player() -> str | None:
    return next((name for name in PLAYERS if shutil.which(name)), None)


def xtts_ready() -> bool:
    """Apple Silicon with XTTS installed, unless FRIDAY_TTS says otherwise
    or loading it already failed."""
    return (os.environ.get(ENGINE_ENV, DEFAULT_ENGINE) == "xtts"
            and sys.platform == "darwin" and platform.machine() == "arm64"
            and not _xtts["error"] and audio_player() is not None
            and importlib.util.find_spec("TTS") is not None)


def kokoro_ready() -> bool:
    """Kokoro installed and chosen (FRIDAY_TTS=kokoro), unless loading it
    already failed."""
    return (os.environ.get(ENGINE_ENV, DEFAULT_ENGINE) == "kokoro"
            and not _kokoro["error"] and audio_player() is not None
            and importlib.util.find_spec("kokoro") is not None)


def kokoro_pipeline() -> Any:
    """Kokoro's French pipeline, loaded once (downloaded on first use)."""
    with _kokoro_lock:
        if _kokoro["pipeline"] is None:
            try:
                quiet_libraries()
                from kokoro import KPipeline
                from loguru import logger
                for name in ("kokoro", "misaki"):
                    logger.disable(name)
                _kokoro["pipeline"] = KPipeline(lang_code=KOKORO_LANG,
                                                repo_id=KOKORO_REPO)
            except Exception as error:
                _kokoro["error"] = str(error)
                raise
        return _kokoro["pipeline"]


def piper_ready() -> bool:
    if audio_player() is None:
        return False
    try:
        import piper  # noqa: F401
    except ImportError:
        return False
    return True


@cache
def piper_voice() -> Any:
    """Loaded once: loading the model takes about a second, downloading
    it (the first time) a few more."""
    from piper import PiperVoice
    download_piper()
    return PiperVoice.load(str(PIPER_MODEL))


def download_piper() -> None:
    """Download PIPER_VOICE (model and config) unless it is there."""
    import httpx
    language, dataset, quality = PIPER_VOICE.split("-")
    url = (f"{PIPER_URL}/{language.split('_')[0]}/{language}/{dataset}/"
           f"{quality}/{PIPER_VOICE}")
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    for path in (PIPER_MODEL, PIPER_MODEL.with_suffix(".onnx.json")):
        if path.exists() and path.stat().st_size:
            continue
        partial = path.with_name(path.name + ".part")
        with httpx.stream("GET", f"{url}{path.name[len(PIPER_VOICE):]}",
                          follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as file:
                for data in response.iter_bytes():
                    file.write(data)
        partial.rename(path)


def download_voices() -> None:
    """`make voice`: the Piper voice, Kokoro and XTTS where they run."""
    download_piper()
    print(f"voix Piper {PIPER_VOICE} : {PIPER_DIR}")
    if importlib.util.find_spec("kokoro") is not None:
        print("voix Kokoro (~330 Mo)...", flush=True)
        kokoro_pipeline()
        list(synthesize("kokoro", "Bonjour."))
        print(f"voix Kokoro {KOKORO_VOICE} : prete")
    if xtts_ready():
        print("voix XTTS (~2 Go, licence non commerciale)...", flush=True)
        xtts_model()
        print(f"voix XTTS {xtts_voice()} : prete")


# XTTS model and warm-up state, read by the TUI.
_xtts: dict[str, Any] = {"model": None, "speaker": None, "step": None,
                         "since": 0.0, "error": ""}
_xtts_lock = threading.Lock()
_check_lock = threading.Lock()
# One XTTS synthesis at a time: an answer and the acknowledgments.
_synth_lock = threading.Lock()
_kokoro: dict[str, Any] = {"pipeline": None, "error": ""}
_kokoro_lock = threading.Lock()


def safe_progress_bars() -> None:
    """Downloads show tqdm progress bars, and tqdm's default lock starts
    a multiprocessing helper, which needs a real stderr: inside the TUI
    (Textual replaces stderr) that fails with "bad value(s) in
    fds_to_keep". A plain thread lock avoids it."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from tqdm import tqdm
    tqdm.set_lock(threading.RLock())


def quiet_libraries() -> None:
    """Keep PyTorch, transformers and Hugging Face off the terminal."""
    safe_progress_bars()
    os.environ.setdefault("COQUI_TOS_AGREED", "1")  # non-commercial CPML
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore")
    for name in ("TTS", "transformers", "torch", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)


def xtts_model() -> tuple[Any, Any]:
    """The XTTS model on the GPU and the speaker's latents, loaded and
    warmed up once (about a minute); every thread waits for the same
    loading."""
    with _xtts_lock:
        if _xtts["model"] is None:
            try:
                load_xtts()
            except Exception as error:
                _xtts["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                _xtts["step"] = None
        return _xtts["model"], _xtts["speaker"]


def warm_step(index: int) -> None:
    _xtts["step"], _xtts["since"] = index, time.monotonic()


def load_xtts() -> None:
    quiet_libraries()
    # Library warnings would be drawn over the TUI.
    logging.disable(logging.WARNING)
    try:
        warm_step(0)
        import torch
        from TTS.api import TTS
        warm_step(1)
        model = TTS(XTTS_MODEL, progress_bar=False).synthesizer.tts_model
        clips = clone_clips()
        if clips:
            latents = cloned_latents(model, clips)  # on the CPU
        else:
            voices = model.speaker_manager.speakers
            if XTTS_VOICE not in voices:
                raise ValueError(f"voix XTTS inconnue {XTTS_VOICE!r}, au "
                                 "choix : " + ", ".join(sorted(voices)))
            latents = tuple(voices[XTTS_VOICE].values())
        model = model.to("mps")
        speaker = tuple(value.to("mps") for value in latents)
        warm_step(2)
        for _ in range(WARM_PASSES):
            model.inference("Bonjour, je suis prête.", "fr", *speaker,
                            speed=XTTS_SPEED)
        torch.mps.synchronize()
    finally:
        logging.disable(logging.NOTSET)
    _xtts["model"], _xtts["speaker"] = model, speaker


def clone_clips() -> list[Path]:
    """The .wav files of the voice to clone, if any."""
    return sorted(XTTS_CLONE_DIR.glob("*.wav"))


def clips_key(clips: list[Path]) -> str:
    """Changes when a clip is added, removed or replaced."""
    stamp = "|".join(f"{clip.name}:{clip.stat().st_size}:"
                     f"{clip.stat().st_mtime_ns}" for clip in clips)
    stamp += f"|{XTTS_CLONE_SECONDS}|{XTTS_CLONE_TONE_SECONDS}"
    return hashlib.sha1(stamp.encode()).hexdigest()[:16]


def clone_audio(clip: Path) -> Any:
    """A 16-bit .wav clip as XTTS hears it: mono, at XTTS_CLONE_RATE, at
    most XTTS_CLONE_SECONDS, shaped [1, samples]."""
    import torch
    import torchaudio
    with wave.open(str(clip), "rb") as wav:
        rate, channels = wav.getframerate(), wav.getnchannels()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    audio = audio.reshape(-1, channels).mean(axis=1)
    tensor = torchaudio.functional.resample(
        torch.from_numpy(audio)[None], rate, XTTS_CLONE_RATE)
    return tensor[:, :XTTS_CLONE_RATE * XTTS_CLONE_SECONDS]


def cloned_latents(model: Any, clips: list[Path]) -> tuple[Any, Any]:
    """XTTS's latents of the voice in `clips`: from the cache when the
    clips did not change, else computed and cached."""
    import torch
    key = clips_key(clips)
    cache_path = XTTS_CLONE_DIR / XTTS_CLONE_FILE
    try:
        cached = torch.load(cache_path, weights_only=True)
        if cached.get("key") == key:
            return cached["gpt"], cached["speaker"]
    except Exception:  # noqa: BLE001, S110  (computed again below)
        pass
    # As model.get_conditioning_latents(), whose torchaudio.load() needs
    # FFmpeg: one speaker embedding per clip, averaged, and the
    # intonation from all of them together.
    clips_audio = [clone_audio(clip) for clip in clips]
    with torch.inference_mode():
        speaker = torch.stack([
            model.get_speaker_embedding(audio, XTTS_CLONE_RATE)
            for audio in clips_audio]).mean(dim=0)
        gpt = model.get_gpt_cond_latents(
            torch.cat(clips_audio, dim=-1), XTTS_CLONE_RATE,
            length=XTTS_CLONE_TONE_SECONDS, chunk_length=6)
    try:
        torch.save({"key": key, "gpt": gpt, "speaker": speaker}, cache_path)
    except OSError:
        pass
    return gpt, speaker


def xtts_voice() -> str:
    """The XTTS voice, for the footer and the acknowledgments' cache:
    the cloned one (named after its first file) or XTTS_VOICE."""
    clips = clone_clips()
    if not clips:
        return XTTS_VOICE
    return f"{clips[0].stem} ({clips_key(clips)[:6]})"


def warming() -> tuple[float, str] | None:
    """Progress (0 to 1) and step of the XTTS warm-up, None when idle."""
    step = _xtts["step"]
    if step is None:
        return None
    label, end, seconds = WARM_STEPS[step]
    begin = WARM_STEPS[step - 1][1] if step else 0.0
    spent = min((time.monotonic() - _xtts["since"]) / seconds, 0.95)
    return begin + (end - begin) * spent, label


def warm_up() -> None:
    """Load the voice in the background, so that the first answer is read
    as soon as it arrives."""
    if xtts_ready():
        if _xtts["model"] is None and _xtts["step"] is None:
            warm_step(0)
            threading.Thread(target=warm_xtts, daemon=True).start()
    elif kokoro_ready():
        threading.Thread(target=warm_kokoro, daemon=True).start()
    elif any(map(extra_ready, EXTRA_ENGINES)):
        threading.Thread(target=warm_extra, daemon=True,
                         args=(os.environ[ENGINE_ENV],)).start()
    elif piper_ready():
        threading.Thread(target=warm_piper, daemon=True).start()


def warm_xtts() -> None:
    try:
        xtts_model()
    except Exception:  # noqa: BLE001
        return
    checker()


def warm_kokoro() -> None:
    try:
        kokoro_pipeline()
        # The first synthesis loads the voice and warms the model up.
        list(synthesize("kokoro", "Bonjour."))
    except Exception:  # noqa: BLE001
        return


def warm_piper() -> None:
    try:
        piper_voice()
    except Exception:  # noqa: BLE001, S110
        pass


def ack_file(engine: str, phrase: str) -> Path:
    voice = {**EXTRA_VOICES, "xtts": xtts_voice(), "kokoro": KOKORO_VOICE,
             "piper": f"{PIPER_VOICE}-{PIPER_SPEAKER}"}.get(engine, engine)
    digest = hashlib.sha1(f"{engine}|{voice}|{phrase}".encode())
    return ACK_DIR / f"{digest.hexdigest()[:16]}.wav"


def prepare_ack(phrase: str) -> list[str] | None:
    """The command saying `phrase`, its audio synthesized now with the
    current voice (a neural one writes it into ACK_DIR); None without a
    voice or when the synthesis fails."""
    engine = tts_command()
    if engine is None:
        return None
    if engine not in NEURAL:
        return [engine, *voice_args(engine), phrase]
    player = audio_player()
    if player is None:
        return None
    _voiced.append(phrase)
    path = ack_file(engine, phrase)
    if not path.exists():
        try:
            parts = [(trimmed(audio, rate) if whole else int16_bytes(audio),
                      rate) for audio, rate, whole
                     in synthesize(engine, phrase)]
        except Exception:  # noqa: BLE001
            return None
        if not parts:
            return None
        ACK_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        write_wav(partial, parts[0][1],
                  b"".join(frames for frames, _ in parts))
        partial.rename(path)
    return [str(player), str(path)]


def acknowledge(command: list[str]) -> bool:
    """Run `command` (prepare_ack()), for an answer slow to come: friday
    heard. False when one is being said. stop() cuts it; the answer's
    reading waits for its end."""
    global _ack
    with _lock:
        if _ack is not None and _ack.poll() is None:
            return False
        _ack = subprocess.Popen(
            command, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    latency.mark("ack")
    return True


def acknowledging() -> bool:
    return _ack is not None and _ack.poll() is None


def after_ack(generation: int) -> bool:
    """Wait for the acknowledgment being said to end; False once stop()
    is called."""
    while acknowledging() and generation == _generation:
        time.sleep(WRITE_WAIT_SECONDS)
    return generation == _generation


def sounded(generation: int) -> None:
    """The reading `generation` makes its first sound."""
    if generation == _timed_generation:
        latency.mark("first_sound")


def checker() -> Any:
    """Whisper, to hear what XTTS said; None unless FRIDAY_TTS_CHECK=1, or
    when it was not downloaded: it is never downloaded here. The warm-up
    and the first reading may ask at once: it is loaded only once."""
    with _check_lock:
        return load_checker()


@cache
def load_checker() -> Any:
    if os.environ.get(CHECK_ENV, "0") != "1":
        return None
    try:
        from faster_whisper.utils import download_model

        from .listen import STT_MODEL, whisper_model
        download_model(STT_MODEL, local_files_only=True)
        return whisper_model()
    except Exception:  # noqa: BLE001
        return None


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def next_silence(audio: Any, start: int) -> int:
    """The first silence in `audio` from `start`, or CHECK_TAIL_SECONDS
    after it."""
    gap = int(CHECK_GAP_SECONDS * XTTS_RATE)
    stop = min(len(audio), start + int(CHECK_TAIL_SECONDS * XTTS_RATE))
    quiet = abs(audio[start:stop].astype(np.int32)) < SILENCE_LEVEL
    run = 0
    for index, still in enumerate(quiet):
        run = run + 1 if still else 0
        if run == gap:
            return start + index + 1
    return stop


def heard_words(audio: Any) -> list[tuple[str, float]] | None:
    """The words Whisper hears in `audio`, each with the second it ends
    at; None without Whisper."""
    model = checker()
    if model is None or not len(audio):
        return None
    samples = audio.astype(np.float32) / 32768
    at = np.arange(0, len(samples), XTTS_RATE / CHECK_RATE)
    resampled = np.interp(at, np.arange(len(samples)),
                          samples).astype(np.float32)
    with _check_lock:
        segments, _ = model.transcribe(
            resampled, language="fr", beam_size=1, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=False)
        return [(token, word.end) for segment in segments
                for word in segment.words or []
                for token in words(word.word)]


def letters(text: str) -> str:
    """The letters of `text`, lowercase and without accents."""
    text = unicodedata.normalize("NFD", text.lower())
    return re.sub(r"[^a-z]", "", text)


def reading_score(text: str, heard: list[tuple[str, float]],
                  end: int) -> tuple[float, float]:
    """How well the audio up to `end` reads `text`: the share of the
    text's letters heard, and the share of the letters heard that are
    not in the text."""
    said = letters(" ".join(token for token, second in heard
                            if second * XTTS_RATE <= end))
    expected = letters(text)
    if not expected or not said:
        return (0.0 if expected else 1.0), 0.0
    matcher = difflib.SequenceMatcher(None, expected, said, autojunk=False)
    common = sum(block.size for block in matcher.get_matching_blocks())
    return common / len(expected), 1 - common / len(said)


def spoken_end(audio: Any, text: str,
               heard: list[tuple[str, float]]) -> int | None:
    """Where, in `audio`, XTTS's reading of `text` should stop: just
    after the text's last word, when Whisper hears words after it or the
    audio goes on well past it. None to keep it all, also when Whisper
    did not recognize the end of the text."""
    expected = words(text)
    if not expected or not heard:
        return None
    matcher = difflib.SequenceMatcher(None, expected,
                                      [token for token, _ in heard],
                                      autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    if not blocks:
        return None
    last = blocks[-1]
    if last.a + last.size < len(expected) - CHECK_END_WORDS + 1:
        return None
    # The text's last words Whisper got wrong are the words heard next.
    missing = len(expected) - last.a - last.size
    end = min(len(heard), last.b + last.size + missing)
    cut = next_silence(audio, int(heard[end - 1][1] * XTTS_RATE))
    invented = len(heard) > end
    if cut >= len(audio) or (not invented and len(audio) - cut
                             < CHECK_HUM_SECONDS * XTTS_RATE):
        return None
    return cut


def trimmed(audio: Any, rate: int) -> bytes:
    """The sentence's 16-bit audio without the silence around it."""
    loud = (abs(audio) > SILENCE_LEVEL).nonzero()[0]
    if not len(loud):
        return b""
    start = max(0, int(loud[0]) - int(LEAD_SECONDS * rate))
    end = min(len(audio), int(loud[-1]) + int(TAIL_SECONDS * rate))
    return audio[start:end].astype("<i2").tobytes()


def voice_args(command: str) -> list[str]:
    """Options choosing the voice; none when `say` lacks the voice."""
    voice = os.environ.get(VOICE_ENV) or DEFAULT_VOICE[command]
    if command != "say":
        return ["-v", voice]
    voices = subprocess.run(["say", "-v", "?"], capture_output=True,
                            text=True, check=False).stdout
    known = any(line.startswith(voice + " ") for line in voices.splitlines())
    return (["-v", voice] if known else []) + ["-r", SAY_RATE]


def entries_pattern(entries: dict[str, str],
                    flags: int = 0) -> re.Pattern[str]:
    keys = sorted(map(re.escape, entries), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(keys) + r")s?\b", flags)


WORDS = entries_pattern(PRONUNCIATIONS["words"], re.IGNORECASE)
ACRONYMS = entries_pattern(PRONUNCIATIONS["acronyms"])


def say_like_french(text: str) -> str:
    text = ACRONYMS.sub(
        lambda match: PRONUNCIATIONS["acronyms"][match[1]], text)
    return WORDS.sub(
        lambda match: PRONUNCIATIONS["words"][match[1].lower()], text)


def is_heading(lines: list[str], index: int) -> bool:
    """A markdown title, or a short line alone at the start of a block,
    without final punctuation and followed by text."""
    line = lines[index].strip()
    if not line or index + 1 == len(lines):
        return False
    if HEADING.match(line):
        return True
    return (len(line) <= HEADING_MAX_CHARS and line[-1] not in ".!?;,:"
            and not LIST_ITEM.match(line)
            and (index == 0 or not lines[index - 1].strip()))


def mark_line(lines: list[str], index: int) -> str:
    """The line, a title ended with a full stop and LONG_PAUSE, a list
    item with a full stop, so that items are not read as one sentence."""
    line = lines[index].rstrip()
    end = "" if line[-1:] in (".", "!", "?", ":", ";") else "."
    if is_heading(lines, index):
        return line + end + LONG_PAUSE
    if LIST_ITEM.match(line):
        return line + end
    return line


def mark_headings(text: str) -> str:
    lines = text.splitlines()
    return "\n".join(mark_line(lines, index) for index in range(len(lines)))


def spoken_text(answer: str) -> str:
    """The prose of `answer`, without code or markdown; "" if none.
    Titles and sentence ends are followed by LONG_PAUSE, colons by
    SHORT_PAUSE, and an aside in parentheses is preceded by ASIDE_PAUSE."""
    text = TAG.sub("", answer)
    text = CODE_BLOCK.sub(" ", text)
    text = prose(mark_headings(text))
    return text if re.search(r"[^\W\d_]{2}", text) else ""


def math_words(formula: str) -> str:
    """A formula as it is said in French: "a^2 + b^2 = c^2" is "a au
    carré plus b au carré égale c au carré"."""
    for pattern, words in MATH_WORDS:
        formula = pattern.sub(words, formula)
    return " ".join(formula.replace("\\", " ").split())


def prose(text: str) -> str:
    """Markdown text as it is said: formulas in words, no emoji, markup or
    URL, English words respelled, pause marks after sentences and colons,
    before asides."""
    text = TOOLS_NOTE.sub("", text)
    text = MATH.sub(lambda match: math_words(match[1]), text)
    text = SUPERSCRIPT.sub(lambda match: SUPERSCRIPTS[match[0]], text)
    text = MARKUP.sub("", text)
    text = OPERATOR.sub(lambda match: OPERATORS[match[1]], text)
    text = EMOJI.sub(" ", text)
    text = INLINE_CODE.sub(r"\1", text)
    text = LINK.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = MARKUP.sub("", text)
    text = " ".join(text.split())
    text = say_like_french(text)
    text = SENTENCE_END.sub(r"\1" + LONG_PAUSE + " ", text + " ")
    text = COLON.sub(":" + SHORT_PAUSE + " ", text)
    return ASIDE.sub(ASIDE_PAUSE + " (", text).strip()


def stop(ack: bool = True) -> None:
    """Cut the answer being read, if any: the sound card stream notices
    within a few milliseconds and stops itself (stopping it from another
    thread can leave its blocking write hanging for good on macOS). The
    acknowledgment too, unless `ack` is False."""
    global _player, _generation
    with _lock:
        _generation += 1
        if _player is not None and _player.poll() is None:
            _player.terminate()
        _player = None
        if ack and _ack is not None and _ack.poll() is None:
            _ack.terminate()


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


def write_wav(path: Path, rate: int, frames: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setframerate(rate)
        wav.setsampwidth(2)
        wav.setnchannels(1)
        wav.writeframes(frames)


def int16(audio: Any) -> Any:
    """16-bit audio, scaled down to XTTS_PEAK when louder: never
    clipped."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > XTTS_PEAK:
        audio = audio * (XTTS_PEAK / peak)
    return (audio * 32767).astype(np.int16)


def faded(audio: Any, rate: int) -> Any:
    """`audio` faded in and out over FADE_SECONDS."""
    length = min(int(FADE_SECONDS * rate), len(audio) // 2)
    if not length:
        return audio
    ramp = np.linspace(0.0, 1.0, length, dtype=np.float32)
    audio = audio.astype(np.float32)
    audio[:length] *= ramp
    audio[-length:] *= ramp[::-1]
    return audio.astype(np.int16)


def tightened(audio: Any) -> Any:
    """`audio` with its pauses, the one at its end included, silent and
    none longer than XTTS_MAX_PAUSE_SECONDS; the speech around fades over
    FADE_SECONDS."""
    fade = int(FADE_SECONDS * XTTS_RATE)
    # The level averaged over FADE_SECONDS: a crackle's lone spike does
    # not break the pause it is in.
    level = np.convolve(np.abs(audio.astype(np.float32)),
                        np.full(fade, 1 / fade, np.float32), mode="same")
    quiet = np.concatenate(([0], level < SILENCE_LEVEL, [0])).astype(np.int8)
    edges = np.flatnonzero(np.diff(quiet))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    parts, at = [], 0
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start < XTTS_GATE_SECONDS * XTTS_RATE or start == 0:
            continue
        before = audio[at:start + fade].astype(np.float32)
        before[-fade:] *= ramp[::-1]
        after = (audio[end - fade:end].astype(np.float32) * ramp
                 if end < len(audio) else np.zeros(fade, np.float32))
        pause = min(end - start, int(XTTS_MAX_PAUSE_SECONDS * XTTS_RATE))
        parts += [before, np.zeros(max(pause - 2 * fade, 0), np.float32),
                  after]
        at = end
    if not parts:
        return audio
    parts.append(audio[at:].astype(np.float32))
    return np.concatenate(parts).astype(np.int16)


def checked(text: str, model: Any, speaker: Any, limit: int) -> Any:
    """XTTS's reading of `text`, checked by Whisper (CHECK_MIN_COVER,
    CHECK_MAX_EXTRA) and synthesized again when it is wrong; the best of
    the readings, cut after the text's last word."""
    best: tuple[float, Any] | None = None
    for _ in range(1 + CHECK_RETRIES):
        with _synth_lock:
            wav = model.inference(
                text, "fr", *speaker, speed=XTTS_SPEED,
                temperature=XTTS_TEMPERATURE, top_p=XTTS_TOP_P)["wav"]
        if hasattr(wav, "cpu"):
            wav = wav.detach().cpu()
        said = int16(wav)[:limit]
        try:
            heard = heard_words(said)
            if heard is None:
                return said
            end = spoken_end(said, text, heard) or len(said)
            cover, extra = reading_score(text, heard, end)
        except Exception:  # noqa: BLE001  (unchecked beats unread)
            return said
        if best is None or cover - extra > best[0]:
            best = (cover - extra, said[:end])
        if cover >= CHECK_MIN_COVER and extra <= CHECK_MAX_EXTRA:
            break
    return best[1] if best is not None else said


def synthesize(engine: str, text: str) -> Iterator[tuple[Any, int, bool]]:
    """16-bit mono audio of `text`, its rate, and whether it is a whole
    sentence (Piper) or a piece of several, in one call (XTTS)."""
    if engine == "xtts":
        model, speaker = xtts_model()
        limit = int((XTTS_EXTRA_SECONDS + len(text) * XTTS_SECONDS_PER_CHAR)
                    * XTTS_RATE)
        said = checked(text, model, speaker, limit)
        if len(said):
            yield faded(tightened(said), XTTS_RATE), XTTS_RATE, False
        return
    if engine in EXTRA_ENGINES:
        samples, rate = extra_audio(engine, text)
        yield samples, rate, True
        return
    if engine == "kokoro":
        pipeline = kokoro_pipeline()
        with _synth_lock:
            results = [audio for _, _, audio in pipeline(
                text, voice=KOKORO_VOICE, speed=KOKORO_SPEED)
                if audio is not None]
        for audio in results:
            yield int16(audio), KOKORO_RATE, True
        return
    from piper import SynthesisConfig
    config = SynthesisConfig(speaker_id=PIPER_SPEAKER,
                             length_scale=PIPER_LENGTH_SCALE)
    for chunk in piper_voice().synthesize(text, syn_config=config):
        yield chunk.audio_int16_array.reshape(-1), chunk.sample_rate, True


def pieces(engine: str, text: str, first: int = 0,
           alone: bool = False) -> Iterator[tuple[str, float, int, int]]:
    """The pieces of `text` between pause marks, each with the pause
    after it; for XTTS, its sentences grouped (xtts_pieces), `first`
    pieces of the answer being already read, all in one piece when
    `alone`. Pieces with nothing to say (an empty line, a lone bracket)
    are left out, pause included, so they never make the voice wait."""
    if engine == "xtts":
        yield from xtts_pieces(text, first, alone)
        return
    if engine == "kokoro" or engine in EXTRA_ENGINES:
        start = 0
        for part in text.split(LONG_PAUSE):
            position = min(start + len(part) + 1, len(text))
            piece = " ".join(PAUSE_MARKS.sub(" ", part).split())
            if re.search(r"\w", piece):
                yield piece, KOKORO_PAUSE_SECONDS, start, position
            start = position
        return
    parts = PAUSE_MARKS.split(text)
    start = position = 0
    for index in range(0, len(parts), 2):
        mark = parts[index + 1] if index + 1 < len(parts) else ""
        piece = parts[index]
        position += len(piece) + len(mark)
        if re.search(r"\w", piece):
            yield piece, {LONG_PAUSE: LONG_PAUSE_SECONDS,
                          SHORT_PAUSE: SHORT_PAUSE_SECONDS,
                          ASIDE_PAUSE: ASIDE_PAUSE_SECONDS,
                          }.get(mark, PAUSE_SECONDS), start, position
        start = position


def xtts_pieces(text: str, first: int = 0,
                alone: bool = False) -> Iterator[tuple[str, float, int, int]]:
    """The sentences of `text`, without the pause marks, grouped into
    pieces of at most XTTS_PIECE_CHARS (XTTS_FIRST_PIECES for the first
    ones of the answer, `first` of them being already read), or into one
    piece when `alone` and it fits; a longer sentence is a piece alone,
    cut only past XTTS_MAX_CHARS (cut_long)."""
    parts = PAUSE_MARKS.split(text)
    said: list[tuple[str, int, int]] = []    # (sentence, start, stop)
    pending = ""
    start = position = 0
    for index in range(0, len(parts), 2):
        mark = parts[index + 1] if index + 1 < len(parts) else ""
        pending += parts[index]
        position += len(parts[index]) + len(mark)
        if mark == LONG_PAUSE or index + 2 >= len(parts):
            if re.search(r"\w", pending):
                sentence, begin, done = pending.strip(), start, 0
                for part in cut_long(sentence):
                    done += len(part) + 1
                    cut_at = begin + round((position - begin)
                                           * min(done / len(sentence), 1))
                    said.append((part, start, cut_at))
                    start = cut_at
            pending, start = "", position
    groups: list[list[Any]] = []
    whole = " ".join(sentence for sentence, _, _ in said)
    if alone and said and len(whole) <= XTTS_PIECE_CHARS:
        said = [(whole, said[0][1], said[-1][2])]
    for sentence, begin, end in said:
        sizes = (XTTS_FIRST_PIECES[first + len(groups) - 1:] if groups
                 else (0,))
        limit = sizes[0] if sizes else XTTS_PIECE_CHARS
        if groups and len(groups[-1][0]) + 1 + len(sentence) <= limit:
            groups[-1][0] += " " + sentence
            groups[-1][2] = end
        else:
            groups.append([sentence, begin, end])
    if len(groups) > 1 and len(groups[-1][0]) < XTTS_MIN_CHARS:
        last = groups.pop()
        groups[-1][0] += " " + last[0]
        groups[-1][2] = last[2]
    for piece, begin, end in groups:
        yield piece, PAUSE_SECONDS, begin, end


def cut_long(sentence: str) -> list[str]:
    """`sentence` in parts of at most XTTS_MAX_CHARS, cut after its last
    comma (or semicolon, colon) that fits, else between two words."""
    parts = []
    while len(sentence) > XTTS_MAX_CHARS:
        window = sentence[:XTTS_MAX_CHARS + 1]
        cut = max(window.rfind(mark) for mark in (", ", "; ", ": "))
        if cut < XTTS_MIN_CHARS:
            cut = window.rfind(" ")
        cut = cut + 1 if cut > 0 else XTTS_MAX_CHARS
        parts.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    return [*parts, sentence] if sentence else parts


def sentences(engine: str, text: str, read_up_to: Callable[[int], int],
              first: int = 0, alone: bool = False) -> Iterator[Audio]:
    """The audio of `text` as it comes, its rate, the silence that
    follows each part (the pause after a sentence, none inside one), and
    how far the answer is read once it has played: read_up_to() turns a
    position in `text` into one in the answer. A whole sentence (Piper) is
    trimmed of its own silences, and the pauses are added; XTTS reads the
    punctuation itself, its pauses included, so nothing is added. XTTS's
    audio is held until it can play without a gap (in_time). `first`
    pieces of the answer are already read; `alone`, the text is one."""
    listed = list(pieces(engine, text, first, alone))
    # Once pieces already play (streamed), holding the next ones back
    # would make the gap it avoids.
    held: list[Audio] | None = [] if engine == "xtts" and not first else None
    begun, seconds, done = time.monotonic(), 0.0, 0
    for index, (piece, end, start, stop) in enumerate(listed):
        parts: list[Audio] = []
        rate, pause, played = 0, 0.0, 0.0
        expected = max(len(piece) * XTTS_SPOKEN_SECONDS_PER_CHAR, 0.1)
        for audio, rate, whole in synthesize(engine, piece):
            frames = trimmed(audio, rate) if whole else int16_bytes(audio)
            if frames:
                pause = PAUSE_SECONDS if whole else 0.0
                played += len(frames) / 2 / rate
                share = min(played / expected, READ_SHARE_BEFORE_END)
                parts.append((frames, rate, pause, read_up_to(
                    start + round((stop - start) * share))))
                if held is None:
                    yield parts.pop()
        if rate:
            silence = 0.0 if engine == "xtts" else max(end - pause, 0.0)
            parts.append((b"", rate, silence, read_up_to(stop)))
        if held is None:
            yield from parts
            continue
        held += parts
        seconds += played
        done += len(piece)
        later = [len(other) for other, *_ in listed[index + 1:]]
        if in_time(seconds, time.monotonic() - begun, done, later):
            yield from held
            held = None
    yield from held or []


def in_time(seconds: float, spent: float, done: int,
            later: list[int]) -> bool:
    """Whether the `seconds` of audio of the first `done` characters,
    synthesized in `spent` seconds, can start playing: at the same speed,
    the next piece (of `later`, the lengths of those left) is ready
    before they have played, and the rest before the voice gets there."""
    if not later or not seconds:
        return not later
    per_char = seconds / done
    slowness = spent / seconds * XTTS_SMOOTH_MARGIN
    return (seconds >= slowness * later[0] * per_char
            and seconds >= (slowness - 1) * sum(later) * per_char)


def int16_bytes(audio: Any) -> bytes:
    return bytes(audio.astype("<i2").tobytes())


def ready_part(engine: str, text: str, final: bool,
               first: int = 0) -> tuple[str, str]:
    """What of the text received so far can be synthesized now, and the
    rest: up to a sentence end. For XTTS, the first whole sentences that
    fill its next piece, `first` pieces being already read."""
    if final:
        return text, ""
    if engine != "xtts":
        end = text.rfind(LONG_PAUSE)
        return (text[:end + 1], text[end + 1:]) if end >= 0 else ("", text)
    sizes = XTTS_FIRST_PIECES[first:] or (XTTS_PIECE_CHARS,)
    end = text.find(LONG_PAUSE)
    while end >= 0:
        if len(PAUSE_MARKS.sub("", text[:end + 1]).strip()) >= sizes[0]:
            return text[:end + 1], text[end + 1:]
        end = text.find(LONG_PAUSE, end + 1)
    return "", text


def next_text(texts: queue.Queue[Text | None],
              generation: int) -> Text | None:
    """The next text to read; None at its end, or once stop() was called."""
    while generation == _generation:
        try:
            return texts.get(timeout=0.2)
        except queue.Empty:
            continue
    return None


def produce(engine: str, texts: queue.Queue[Text | None], generation: int,
            ready: queue.Queue[Audio | None]) -> None:
    """Synthesize the texts into `ready` as they arrive, until the end or
    stop(). Each text comes with the position in the answer it reads up
    to; positions in between are interpolated."""
    received = ""
    synthesized = 0                  # characters of `received` done
    done = 0                         # XTTS pieces synthesized
    marks: list[tuple[int, int]] = [(0, 0)]  # (character, answer position)

    def read_up_to(character: int) -> int:
        character += synthesized
        before = max((m for m in marks if m[0] <= character), default=(0, 0))
        after = min((m for m in marks if m[0] >= character), default=before)
        if after[0] == before[0]:
            return before[1]
        share = (character - before[0]) / (after[0] - before[0])
        return round(before[1] + (after[1] - before[1]) * share)

    try:
        while generation == _generation:
            item = next_text(texts, generation)
            final = item is None
            if item is not None:
                received += f" {item[0]}" if item[0] else ""
                marks.append((synthesized + len(received), item[1]))
            while True:
                head, received = ready_part(engine, received, final, done)
                if not head:
                    break
                for sentence in sentences(engine, head, read_up_to, done,
                                          alone=not final):
                    if generation != _generation:
                        return
                    ready.put(sentence)
                done += len(list(pieces(engine, head, done, not final)))
                synthesized += len(head)
            if final:
                return
    except Exception:  # noqa: BLE001
        return
    finally:
        ready.put(None)


def read_aloud(engine: str, texts: queue.Queue[Text | None], generation: int,
               on_progress: Progress | None) -> None:
    """Synthesize in one thread, play in this one, straight to the sound
    card: no player to start, so no gap between sentences. Without a
    sound card stream, through afplay instead. on_progress gets, as each
    part starts playing, how far the answer will be read at its end and
    in how many seconds."""
    ready: queue.Queue[Audio | None] = queue.Queue()
    threading.Thread(target=produce, args=(engine, texts, generation, ready),
                     daemon=True).start()
    first = ready.get()
    if first is None or not after_ack(generation):
        return
    global _outputs
    try:
        import sounddevice
        with portaudio_lock:
            # A large buffer: while XTTS and Whisper load the computer, a
            # small one runs dry, and the voice crackles.
            output = sounddevice.RawOutputStream(
                samplerate=first[1], channels=1, dtype="int16",
                latency="high")
            output.start()
            _outputs += 1
    except Exception:  # noqa: BLE001
        play_files(first, ready, generation, on_progress)
        return
    sounded(generation)
    try:
        item: Audio | None = first
        while item is not None:
            frames, rate, pause, read_to = item
            if on_progress is not None:
                on_progress(read_to, len(frames) / 2 / rate)
            if not write(output, frames + bytes(2 * int(pause * rate)),
                         generation):
                output.abort()
                return
            item = next_audio(ready, generation)
        if generation == _generation:
            output.stop()  # waits for the buffer to drain
    except Exception:  # noqa: BLE001
        return
    finally:
        with portaudio_lock:
            output.close()
            _outputs -= 1


def refresh_devices() -> None:
    """Read the sound devices again, to see one connected or gone since;
    skipped while the voice plays (Pa_Terminate would free its stream).
    The caller holds portaudio_lock."""
    if _outputs:
        return
    import sounddevice
    sounddevice._terminate()
    sounddevice._initialize()


def write(output: Any, data: bytes, generation: int) -> bool:
    """Write `data` to the sound card as room frees up; False as soon as
    stop() is called."""
    view, done = memoryview(data), 0
    while done < len(view):
        if generation != _generation:
            return False
        room = output.write_available * 2
        if not room:
            time.sleep(WRITE_WAIT_SECONDS)
            continue
        output.write(view[done:done + room])
        done += room
    return True


def next_audio(ready: queue.Queue[Audio | None],
               generation: int) -> Audio | None:
    """The next part to play; None at the end, or once stop() is called."""
    while generation == _generation:
        try:
            return ready.get(timeout=0.1)
        except queue.Empty:
            continue
    return None


def play_files(first: Audio, ready: queue.Queue[Audio | None],
               generation: int, on_progress: Progress | None) -> None:
    """Each time the player is free, everything synthesized meanwhile
    plays as one file: starting it costs over half a second."""
    player = str(audio_player())
    batch: list[Audio | None] = [first]
    with tempfile.TemporaryDirectory(prefix="friday-voice-") as tmp:
        for index in itertools.count():
            while batch[-1] is not None and not ready.empty():
                batch.append(ready.get())
            done = batch[-1] is None
            parts = [item for item in batch if item is not None]
            if parts:
                rate = parts[0][1]
                path = Path(tmp) / f"{index}.wav"
                write_wav(path, rate, b"".join(
                    frames + bytes(2 * int(pause * rate))
                    for frames, _, pause, _ in parts))
                if on_progress is not None:
                    on_progress(parts[-1][3], sum(
                        len(frames) / 2 / rate for frames, *_ in parts))
                sounded(generation)
                if not play([player, str(path)], generation):
                    return
            if done:
                return
            batch = [ready.get()]


def read_with_command(command: str, texts: queue.Queue[Text | None],
                      generation: int, on_progress: Progress | None) -> None:
    """`say` or `espeak` take the whole answer at once."""
    parts = []
    while (item := next_text(texts, generation)) is not None:
        if item[0]:
            parts.append(item[0])
        if on_progress is not None:
            on_progress(item[1], 0.0)
    if parts and after_ack(generation):
        sounded(generation)
        play([command, *voice_args(command),
              PAUSE_MARKS.sub(" ", " ".join(parts))], generation)


def speaking() -> bool:
    """Whether an answer is being synthesized or read aloud, or an
    acknowledgment said."""
    return _reading > 0 or acknowledging()


def reading(target: Callable[..., Any], *args: Any) -> None:
    global _reading
    try:
        target(*args)
    finally:
        with _lock:
            _reading -= 1


class SpeechStream:
    """An answer read aloud while it is being written: feed() it the text
    as it arrives, finish() at its end. A line is read once complete (a
    title is only known by the next one), and in the line being written
    every finished sentence, so the voice starts with the first one.

    With `rewrite`, the reading pauses at the first code block or table;
    finish() has the rest rewritten as speech, in a helper thread, and
    reads that, or the rest as written when the rewrite fails."""

    def __init__(self, on_progress: Progress | None = None,
                 timed: bool = False,
                 rewrite: Rewrite | None = None) -> None:
        global _reading, _timed_generation
        stop(ack=False)
        self.engine = tts_command()
        self.rewrite = rewrite
        self.held = False      # paused for the rewrite
        self.generation = _generation
        if timed:
            _timed_generation = self.generation
        self.raw = ""
        self.line = 0          # first line not read yet
        self.line_start = 0    # its position in the answer
        self.offset = 0        # characters of it already read
        self.in_code = False
        self.ended = False     # the closing "Next:" line was reached
        self.texts: queue.Queue[Text | None] = queue.Queue()
        if self.engine is None:
            return
        target = (read_aloud if self.engine in NEURAL
                  else read_with_command)
        with _lock:
            _reading += 1
        threading.Thread(target=reading, daemon=True, args=(
            target, self.engine, self.texts, self.generation,
            on_progress)).start()

    def feed(self, text: str) -> None:
        self.raw += text
        self.read(final=False)

    def finish(self) -> None:
        self.read(final=True)
        if self.held and self.engine is not None:
            threading.Thread(target=self.read_rewritten, daemon=True).start()
            return
        self.texts.put(None)

    def read_rewritten(self) -> None:
        """Queue the rest of the answer as rewritten, or as written."""
        rest = self.raw[self.line_start:]
        lines = rest.split("\n")
        cut = next((index for index, line in enumerate(lines)
                    if NEXT_LINE.match(line)), len(lines))
        rest = "\n".join(lines[:cut])
        end = self.line_start + len(rest)
        spoken = ""
        if self.rewrite is not None and self.generation == _generation:
            said = TAG.sub("", self.raw[:self.line_start])
            spoken = spoken_text(self.rewrite(said, rest) or "")
        if spoken and self.generation == _generation:
            _voiced.append(spoken)
            self.texts.put((spoken, end))
        else:
            self.held, self.rewrite = False, None
            self.read(final=True)
        self.texts.put(None)

    def read(self, final: bool) -> None:
        """Queue what can be read of the text received so far."""
        if self.engine is None or self.ended or self.held:
            return
        lines = self.raw.split("\n")
        complete = len(lines) if final else len(lines) - 1
        while self.line < complete and not self.ended:
            if self.rewrite is not None and not self.in_code and (
                    REWRITTEN_START.match(lines[self.line])):
                self.held = True
                return
            self.say(self.line_text(lines, self.line),
                     self.line_start + len(lines[self.line]))
            self.line_start += len(lines[self.line]) + 1
            self.line, self.offset = self.line + 1, 0
        if final or self.ended or self.in_code or self.line >= len(lines):
            return
        line = lines[self.line]
        if self.rewrite is not None and REWRITTEN_START.match(line):
            self.held = True
            return
        if NEXT_LINE.match(line) or "Next:".startswith(line.strip()[:5]):
            return
        ends = [match.end() for match in SENTENCE_END.finditer(line)
                if match.end() > self.offset]
        if ends and not HEADING.match(line):
            self.say(prose(line[self.offset:ends[-1]]),
                     self.line_start + ends[-1])
            self.offset = ends[-1]

    def line_text(self, lines: list[str], index: int) -> str:
        line = lines[index]
        if line.lstrip().startswith(("```", "~~~")):
            self.in_code = not self.in_code
            return ""
        if self.in_code:
            return ""
        if NEXT_LINE.match(line):
            self.ended = True
            return ""
        if index == 0:
            lines = [TAG.sub("", line), *lines[1:]]
        return prose(mark_line(lines, index)[self.offset:])

    def say(self, text: str, read_to: int) -> None:
        """Queue `text`; one with nothing to say (code, an empty line)
        is queued empty, so that it is shown at once, not read."""
        if not re.search(r"\w", PAUSE_MARKS.sub("", text)):
            text = ""
        if text:
            _voiced.append(text)
        self.texts.put((text, read_to))


class AnswerVoice:
    """A turn's answer read aloud: heard() gets it while the model writes
    it (ChatSession.on_answer), done() at the end of the turn finishes
    that reading, or reads the whole answer if none was streamed. Its
    first sound is timed (latency). `rewrite` says code blocks and
    tables in words (SpeechStream)."""

    def __init__(self, enabled: Callable[[], bool],
                 rewrite: Rewrite | None = None) -> None:
        self.enabled = enabled
        self.rewrite = rewrite
        self.stream: SpeechStream | None = None
        # Set for a spoken turn: how far the answer is read (SpeechStream).
        self.on_progress: Progress | None = None
        # The text being read: on_progress positions point into it.
        self.text = ""

    def heard(self, text: str | None) -> None:
        if not self.enabled():
            return
        if text is None:
            if self.stream is not None:
                stop()
            self.stream = None
            self.text = ""
            return
        if self.stream is None:
            self.text = ""
            self.stream = SpeechStream(self.on_progress, timed=True,
                                       rewrite=self.rewrite)
        self.text += text
        self.stream.feed(text)

    def done(self, answer: str, failed: bool) -> None:
        stream, self.stream = self.stream, None
        if failed or not self.enabled():
            if stream is not None:
                stop()
        elif stream is not None:
            stream.finish()
        else:
            self.text = answer
            speak(answer, self.on_progress, timed=True, rewrite=self.rewrite)


def speak(answer: str, on_progress: Progress | None = None,
          timed: bool = False, rewrite: Rewrite | None = None) -> bool:
    """Read `answer` aloud in the background; False if nothing is read.
    With `rewrite`, an answer of code alone is said in words."""
    rewritten = rewrite is not None and any(
        REWRITTEN_START.match(line) for line in answer.split("\n"))
    if tts_command() is None or not (spoken_text(answer) or rewritten):
        return False
    stream = SpeechStream(on_progress, timed, rewrite)
    stream.feed(answer)
    stream.finish()
    return True
