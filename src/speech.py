"""Read the final answer aloud with a text-to-speech voice.

Only the prose is spoken: code blocks, markdown markup and URLs are
dropped (inline code keeps its text), and an answer that is nothing but
code is not read at all.

On Apple Silicon the voice is XTTS-v2's " Black", on the GPU
(about 2 GB, loaded in the background by warm_up(): the TUI shows its
progress). Elsewhere, or with JARVIS_TTS=piper, it is Piper's French
"pierre" (fr_FR-upmc-medium). `make voice` downloads them. Without either,
the system voice reads: `say` on macOS (Thomas, or the one named by
JARVIS_VOICE), `espeak` elsewhere.
"""
from __future__ import annotations

import contextlib
import gc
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
import warnings
import wave
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

TTS_COMMANDS = ("say", "espeak-ng", "espeak")
PLAYERS = ("afplay", "paplay", "aplay")
DEFAULT_VOICE = {"say": "Thomas", "espeak-ng": "fr", "espeak": "fr"}
VOICE_ENV = "JARVIS_VOICE"
# Words per minute: a little quicker than the default, like an assistant.
SAY_RATE = "190"
# The voices: change a name here, then run `make voice` to download it.
# XTTS_MODEL is a Coqui model of the XTTS family, XTTS_VOICE one of its
# built-in voices (58 for xtts_v2; an unknown name fails with the list).
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_VOICE = "Aaron Dreschner"  # the deepest of its 58 voices (~88 Hz)
# Piper, on the other machines: https://huggingface.co/rhasspy/piper-voices
PIPER_VOICE = "fr_FR-upmc-medium"
PIPER_SPEAKER = 1  # for a model of several voices: "pierre"; 0 is "jessica"
PIPER_DIR = Path(os.environ.get("JARVIS_PIPER_DIR",
                                Path.home() / ".cache" / "jarvis" / "piper"))
PIPER_MODEL = PIPER_DIR / f"{PIPER_VOICE}.onnx"
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
# Below 1 speaks faster: 0.9 is about 10% quicker, still easy to follow.
PIPER_LENGTH_SCALE = 0.9
ENGINE_ENV = "JARVIS_TTS"
XTTS_SPEED = 1.1
# XTTS generates speech like a language model generates text: on a piece
# of a few words it tends to go on humming. So it gets whole sentences,
# shorter ones merged with the next, sampled a little more conservatively
# than its defaults (0.75, 0.85), and a piece much longer than its text
# allows is synthesized again, then cut.
XTTS_MIN_CHARS = 30
XTTS_TEMPERATURE = 0.65
XTTS_TOP_P = 0.8
XTTS_SECONDS_PER_CHAR = 0.11
XTTS_EXTRA_SECONDS = 1.0
# XTTS streams its audio, but on a Mac GPU about a quarter slower than
# it is spoken: a sentence starts playing once that much of its expected
# length is ready (at least XTTS_PREBUFFER_SECONDS), so it never stalls.
XTTS_STREAM_CHUNK = 20
XTTS_PREBUFFER_SECONDS = 0.6
XTTS_PREBUFFER_SHARE = 0.25
XTTS_SPOKEN_SECONDS_PER_CHAR = 0.065
# Warm-up steps: progress reached at their end, and how long they usually
# take (seconds), so the bar keeps moving during the long ones.
WARM_STEPS = (("chargement de PyTorch", 0.1, 5),
              ("chargement du modele XTTS", 0.75, 45),
              ("prechauffage du GPU", 1.0, 8))
WARM_PASSES = 2
# Each sentence starts on its first word: Piper's leading silence is cut,
# its trailing one shortened to a breath (seconds).
SILENCE_LEVEL = 300
LEAD_SECONDS = 0.01
TAIL_SECONDS = 0.12
# Silence added between two sentences: a pause, not a gap.
PAUSE_SECONDS = 0.25
# Titles ("## POST", "**POST**", a short line opening a block) and the end
# of a sentence get the long pause after them, a colon the short one, and
# an aside in parentheses a shorter one before it. Marks, not whitespace,
# so that they survive the joins below.
LONG_PAUSE_SECONDS = 0.5
SHORT_PAUSE_SECONDS = 0.3
ASIDE_PAUSE_SECONDS = 0.2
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
# Words the French voice says wrong, mostly English ones, written the way
# they sound in French: "words" whatever their case, "acronyms" (CRI, not
# cri) as written. A plural "s" is matched too, the longest entry wins.
PRONUNCIATIONS = json.loads(
    (Path(__file__).parent / "pronunciations.json").read_text("utf-8"))
# Emoji, pictograms, arrows and geometric bullets: the voice would describe
# them ("coche blanche", "petit carre noir"), so they are not read.
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U000E0000-\U000E007F\u2190-\u21FF"
    "\u2300-\u23FF\u25A0-\u27BF\u2900-\u297F\u2B00-\u2BFF"
    "\u2022\u200D\u20E3\uFE0E\uFE0F]+")
NEXT_LINE = re.compile(r"^\s*[*_]*\s*Next\s*:", re.IGNORECASE)
TAG = re.compile(r"^\s*\[(?:verified|not verified)[^\]]*\]\s*", re.IGNORECASE)

_lock = threading.Lock()
_player: subprocess.Popen[bytes] | None = None
_output: Any = None  # the sound card stream being played
# Bumped by stop(): a Piper thread of an older answer stops on its own.
_generation = 0
# Readings in progress, synthesis included: /talk mutes the microphone
# meanwhile, so that jarvis does not hear itself.
_reading = 0


def tts_command() -> str | None:
    """What reads the answers: "xtts", "piper", a system command, or None."""
    if xtts_ready():
        return "xtts"
    if piper_ready():
        return "piper"
    return next((name for name in TTS_COMMANDS if shutil.which(name)), None)


def audio_player() -> str | None:
    return next((name for name in PLAYERS if shutil.which(name)), None)


def xtts_ready() -> bool:
    """Apple Silicon with XTTS installed, unless JARVIS_TTS says otherwise
    or loading it already failed."""
    return (os.environ.get(ENGINE_ENV, "xtts") == "xtts"
            and sys.platform == "darwin" and platform.machine() == "arm64"
            and not _xtts["error"] and audio_player() is not None
            and importlib.util.find_spec("TTS") is not None)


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
    """`make voice`: the Piper voice, and XTTS where it runs."""
    download_piper()
    print(f"voix Piper {PIPER_VOICE} : {PIPER_DIR}")
    if xtts_ready():
        print("voix XTTS (~2 Go, licence non commerciale)...", flush=True)
        xtts_model()
        print(f"voix XTTS {XTTS_VOICE} : prete")


# XTTS state, shared with the TUI: the model once loaded, the warm-up step
# running (None when idle) and when it started.
_xtts: dict[str, Any] = {"model": None, "speaker": None, "step": None,
                         "since": 0.0, "error": ""}
_xtts_lock = threading.Lock()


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
            except Exception as error:  # Piper reads instead
                _xtts["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                _xtts["step"] = None
        return _xtts["model"], _xtts["speaker"]


def warm_step(index: int) -> None:
    _xtts["step"], _xtts["since"] = index, time.monotonic()


def load_xtts() -> None:
    quiet_libraries()
    # Loading logs warnings (one about macOS) that would land on the TUI;
    # jarvis itself logs nothing in this process.
    logging.disable(logging.WARNING)
    try:
        warm_step(0)
        import torch
        from TTS.api import TTS
        warm_step(1)
        model = TTS(XTTS_MODEL, progress_bar=False).synthesizer.tts_model
        model = model.to("mps")
        voices = model.speaker_manager.speakers
        if XTTS_VOICE not in voices:
            raise ValueError(f"voix XTTS inconnue {XTTS_VOICE!r}, au choix : "
                             + ", ".join(sorted(voices)))
        latents = voices[XTTS_VOICE]
        speaker = tuple(value.to("mps") for value in latents.values())
        warm_step(2)
        for _ in range(WARM_PASSES):  # the same path as the answers
            for _chunk in model.inference_stream(
                    "Bonjour, je suis prêt.", "fr", *speaker,
                    stream_chunk_size=XTTS_STREAM_CHUNK, speed=XTTS_SPEED):
                pass
        torch.mps.synchronize()
    finally:
        logging.disable(logging.NOTSET)
    _xtts["model"], _xtts["speaker"] = model, speaker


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
            warm_step(0)  # warming() is not None from now on
            threading.Thread(target=warm_xtts, daemon=True).start()
    elif piper_ready():
        threading.Thread(target=piper_voice, daemon=True).start()


def warm_xtts() -> None:
    try:
        xtts_model()
    except Exception:  # noqa: BLE001  (kept in _xtts["error"])
        return


def unload() -> None:
    """Free the XTTS model (about 2 GB) when the voice is turned off; it
    is warmed up again when the voice comes back."""
    stop()
    with _xtts_lock:
        if _xtts["model"] is None:
            return
        _xtts["model"] = _xtts["speaker"] = None
        gc.collect()
        import torch
        torch.mps.empty_cache()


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


def entries_pattern(entries: dict[str, str], flags: int = 0) -> re.Pattern[str]:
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


def prose(text: str) -> str:
    """Markdown text as it is said: no emoji, markup or URL, English words
    respelled, pause marks after sentences and colons, before asides."""
    text = EMOJI.sub(" ", text)
    text = INLINE_CODE.sub(r"\1", text)
    text = LINK.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = MARKUP.sub("", text)
    text = " ".join(text.split())
    text = say_like_french(text)
    # The space added lets the last sentence end with its pause too.
    text = SENTENCE_END.sub(r"\1" + LONG_PAUSE + " ", text + " ")
    text = COLON.sub(":" + SHORT_PAUSE + " ", text)
    return ASIDE.sub(ASIDE_PAUSE + " (", text).strip()


def stop() -> None:
    """Cut the answer being read, if any."""
    global _player, _output, _generation
    with _lock:
        _generation += 1
        if _player is not None and _player.poll() is None:
            _player.terminate()
        _player = None
        if _output is not None:
            with contextlib.suppress(Exception):  # already closed
                _output.abort()
            _output = None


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
    return (np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1, 1)
            * 32767).astype(np.int16)


def synthesize(engine: str, text: str) -> Iterator[tuple[Any, int, bool]]:
    """16-bit mono audio of `text` as it is produced, its rate, and
    whether it is a whole sentence (Piper) or a piece of one (XTTS)."""
    if engine == "xtts":
        model, speaker = xtts_model()
        limit = int((XTTS_EXTRA_SECONDS + len(text) * XTTS_SECONDS_PER_CHAR)
                    * 24000)
        prebuffer = int(max(XTTS_PREBUFFER_SECONDS, XTTS_PREBUFFER_SHARE
                            * XTTS_SPOKEN_SECONDS_PER_CHAR * len(text))
                        * 24000)
        waiting: list[Any] = []
        sent = total = 0
        for chunk in model.inference_stream(
                text, "fr", *speaker, stream_chunk_size=XTTS_STREAM_CHUNK,
                speed=XTTS_SPEED, temperature=XTTS_TEMPERATURE,
                top_p=XTTS_TOP_P, enable_text_splitting=True):
            audio = int16(chunk.detach().cpu())
            if total + len(audio) > limit:  # humming: cut where it goes on
                audio = audio[:max(0, limit - total)]
            total += len(audio)
            waiting.append(audio)
            buffered = sum(len(part) for part in waiting)
            if sent or buffered >= prebuffer:
                yield np.concatenate(waiting), 24000, False
                sent, waiting = sent + buffered, []
            if total >= limit:
                break
        if waiting:
            yield np.concatenate(waiting), 24000, False
        return
    from piper import SynthesisConfig
    config = SynthesisConfig(speaker_id=PIPER_SPEAKER,
                             length_scale=PIPER_LENGTH_SCALE)
    for chunk in piper_voice().synthesize(text, syn_config=config):
        yield chunk.audio_int16_array.reshape(-1), chunk.sample_rate, True


def pieces(engine: str, text: str) -> Iterator[tuple[str, float]]:
    """The pieces of `text` between pause marks, each with the pause
    after it. For XTTS only sentence ends split, and a piece shorter than
    XTTS_MIN_CHARS goes on with the next one. Pieces with nothing to say
    (an empty line, a lone bracket) are left out, pause included, so they
    never make the voice wait."""
    parts = PAUSE_MARKS.split(text)
    pending = ""
    for index in range(0, len(parts), 2):
        mark = parts[index + 1] if index + 1 < len(parts) else ""
        piece = parts[index]
        if engine == "xtts":
            pending += piece
            if mark and (mark != LONG_PAUSE
                         or len(pending.strip()) < XTTS_MIN_CHARS):
                continue
            piece, pending = pending, ""
        if re.search(r"\w", piece):
            yield piece, {LONG_PAUSE: LONG_PAUSE_SECONDS,
                          SHORT_PAUSE: SHORT_PAUSE_SECONDS,
                          ASIDE_PAUSE: ASIDE_PAUSE_SECONDS,
                          }.get(mark, PAUSE_SECONDS)


def sentences(engine: str, text: str) -> Iterator[tuple[bytes, int, float]]:
    """The audio of `text` as it comes, its rate, and the silence that
    follows each part: the pause after a sentence, none inside one. A
    whole sentence (Piper) is trimmed of its own silences."""
    for piece, end in pieces(engine, text):
        rate, pause = 0, 0.0
        for audio, rate, whole in synthesize(engine, piece):
            frames = trimmed(audio, rate) if whole else int16_bytes(audio)
            if frames:  # played at once: the next part may take a while
                pause = PAUSE_SECONDS if whole else 0.0
                yield frames, rate, pause
        if rate and end > pause:
            yield b"", rate, end - pause


def int16_bytes(audio: Any) -> bytes:
    return bytes(audio.astype("<i2").tobytes())


def ready_part(engine: str, text: str, final: bool) -> tuple[str, str]:
    """What of the text received so far can be synthesized now, and the
    rest: up to the last sentence end, and for XTTS only once that is
    long enough not to hum."""
    if final:
        return text, ""
    end = text.rfind(LONG_PAUSE)
    if end < 0:
        return "", text
    head = text[:end + 1]
    if (engine == "xtts"
            and len(PAUSE_MARKS.sub("", head).strip()) < XTTS_MIN_CHARS):
        return "", text
    return head, text[end + 1:]


def next_text(texts: queue.Queue[str | None], generation: int) -> str | None:
    """The next text to read; None at its end, or once stop() was called."""
    while generation == _generation:
        try:
            return texts.get(timeout=0.2)
        except queue.Empty:
            continue
    return None


def produce(engine: str, texts: queue.Queue[str | None], generation: int,
            ready: queue.Queue[tuple[bytes, int, float] | None]) -> None:
    """Synthesize the texts into `ready` as they arrive, until the end or
    stop()."""
    received = ""
    try:
        while generation == _generation:
            text = next_text(texts, generation)
            final = text is None
            received += f" {text}" if text else ""
            head, received = ready_part(engine, received, final)
            for sentence in sentences(engine, head):
                if generation != _generation:
                    return
                ready.put(sentence)
            if final:
                return
    except Exception:  # noqa: BLE001  (the voice must not stop a turn)
        return
    finally:
        ready.put(None)


def read_aloud(engine: str, texts: queue.Queue[str | None],
               generation: int) -> None:
    """Synthesize in one thread, play in this one, straight to the sound
    card: no player to start, so no gap between sentences. Without a
    sound card stream, through afplay instead."""
    global _output
    ready: queue.Queue[tuple[bytes, int, float] | None] = queue.Queue()
    threading.Thread(target=produce, args=(engine, texts, generation, ready),
                     daemon=True).start()
    first = ready.get()
    if first is None:
        return
    try:
        import sounddevice
        output = sounddevice.RawOutputStream(samplerate=first[1], channels=1,
                                             dtype="int16")
        output.start()
    except Exception:  # noqa: BLE001  (no PortAudio: afplay reads)
        play_files(first, ready, generation)
        return
    with _lock:
        if generation != _generation:
            output.close()
            return
        _output = output
    try:
        item: tuple[bytes, int, float] | None = first
        while item is not None and generation == _generation:
            frames, rate, pause = item
            output.write(frames + bytes(2 * int(pause * rate)))
            item = ready.get()
        if generation == _generation:
            output.stop()  # returns once the last sound is played
    except Exception:  # noqa: BLE001  (aborted by stop())
        return
    finally:
        with _lock:
            if _output is output:
                _output = None
        output.close()


def play_files(first: tuple[bytes, int, float],
               ready: queue.Queue[tuple[bytes, int, float] | None],
               generation: int) -> None:
    """Each time the player is free, everything synthesized meanwhile
    plays as one file: starting it costs over half a second."""
    player = str(audio_player())
    batch: list[tuple[bytes, int, float] | None] = [first]
    with tempfile.TemporaryDirectory(prefix="jarvis-voice-") as tmp:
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
                    for frames, _, pause in parts))
                if not play([player, str(path)], generation):
                    return
            if done:
                return
            batch = [ready.get()]


def read_with_command(command: str, texts: queue.Queue[str | None],
                      generation: int) -> None:
    """`say` or `espeak` take the whole answer at once."""
    parts = []
    while (text := next_text(texts, generation)) is not None:
        parts.append(text)
    if parts:
        play([command, *voice_args(command),
              PAUSE_MARKS.sub(" ", " ".join(parts))], generation)


def speaking() -> bool:
    """Whether an answer is being synthesized or read aloud."""
    return _reading > 0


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
    every finished sentence, so the voice starts with the first one."""

    def __init__(self) -> None:
        global _reading
        stop()
        self.engine = tts_command()
        self.generation = _generation
        self.raw = ""
        self.line = 0          # first line not read yet
        self.offset = 0        # characters of it already read
        self.in_code = False
        self.ended = False     # the closing "Next:" line was reached
        self.texts: queue.Queue[str | None] = queue.Queue()
        if self.engine is None:
            return
        target = (read_aloud if self.engine in ("xtts", "piper")
                  else read_with_command)
        with _lock:
            _reading += 1
        threading.Thread(target=reading, daemon=True, args=(
            target, self.engine, self.texts, self.generation)).start()

    def feed(self, text: str) -> None:
        self.raw += text
        self.read(final=False)

    def finish(self) -> None:
        self.read(final=True)
        self.texts.put(None)

    def read(self, final: bool) -> None:
        """Queue what can be read of the text received so far."""
        if self.engine is None or self.ended:
            return
        lines = self.raw.split("\n")
        complete = len(lines) if final else len(lines) - 1
        while self.line < complete and not self.ended:
            self.say(self.line_text(lines, self.line))
            self.line, self.offset = self.line + 1, 0
        if final or self.ended or self.in_code or self.line >= len(lines):
            return
        line = lines[self.line]
        if NEXT_LINE.match(line) or "Next:".startswith(line.strip()[:5]):
            return  # perhaps the closing "Next:" line, not to be read
        ends = [match.end() for match in SENTENCE_END.finditer(line)
                if match.end() > self.offset]
        if ends and not HEADING.match(line):
            self.say(prose(line[self.offset:ends[-1]]))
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

    def say(self, text: str) -> None:
        if re.search(r"\w", PAUSE_MARKS.sub("", text)):
            self.texts.put(text)


class AnswerVoice:
    """A turn's answer read aloud: heard() gets it while the model writes
    it (ChatSession.on_answer), done() at the end of the turn finishes
    that reading, or reads the whole answer if none was streamed."""

    def __init__(self, enabled: Callable[[], bool]) -> None:
        self.enabled = enabled
        self.stream: SpeechStream | None = None

    def heard(self, text: str | None) -> None:
        if not self.enabled():
            return
        if text is None:  # the attempt failed half way: start again
            if self.stream is not None:
                stop()
            self.stream = None
            return
        if self.stream is None:
            self.stream = SpeechStream()
        self.stream.feed(text)

    def done(self, answer: str, failed: bool) -> None:
        stream, self.stream = self.stream, None
        if failed or not self.enabled():
            if stream is not None:
                stop()
        elif stream is not None:
            stream.finish()
        else:
            speak(answer)


def speak(answer: str) -> bool:
    """Read `answer` aloud in the background; False if nothing is read."""
    if tts_command() is None or not spoken_text(answer):
        return False
    stream = SpeechStream()
    stream.feed(answer)
    stream.finish()
    return True
