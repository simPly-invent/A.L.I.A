"""Listen to the microphone and transcribe what is said, for /talk.

The audio is cut at each silence, and at each one the whole message said
so far is transcribed again locally by Whisper (faster-whisper): alone, a
short word like "point" is misheard ("Au revoir", "Pour"), at the end of
its sentence it is not. The TUI shows the text, and the message is sent
when the speaker stays silent for SEND_SILENCE_SECONDS: a spoken "point"
cannot be the signal, Whisper hears it as punctuation or as another word.
Then clear() starts the next message. While
paused (jarvis thinking or speaking) the microphone is ignored, so that
jarvis never hears itself. Each piece is cleaned of the background noise
(fan, keyboard, room) before Whisper hears it, keeping the voice.
"""
from __future__ import annotations

import os
import queue
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

import numpy as np

# The transcription model: change the name, then run `make voice` to
# download it. "small" is a good trade-off in French; "medium" is better
# and about three times slower, "base" quicker and rougher.
STT_MODEL = "small"
LANGUAGE = "fr"
# Words Whisper should expect: it spells them right more often.
PROMPT = ("Conversation avec Jarvis, assistant de programmation : Python, "
          "liste, tuple, dictionnaire, classe, fonction, variable, fichier, "
          "Docker, commit, push, API, terminal.")
SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.03
# A block is speech when it is louder than both MIN_LEVEL and NOISE_RATIO
# times the background noise, measured while nobody speaks.
MIN_LEVEL = 0.01
NOISE_RATIO = 3.0
START_BLOCKS = 3          # ~0.1 s of speech starts a piece
PREROLL_SECONDS = 0.3     # kept before it, not to lose the first syllable
END_SILENCE_SECONDS = 0.4  # a piece ends, the message is transcribed
MIN_SPEECH_SECONDS = 0.2  # a lone "point" lasts about 0.3 s
MAX_PIECE_SECONDS = 20
# Silence put between two pieces of the same message.
GAP_SECONDS = 0.3
# Silent this long after speaking: the message is finished and sent, as
# soon as its transcription (about 1 s, begun at END_SILENCE_SECONDS) is
# ready.
SEND_SILENCE_SECONDS = 1.0
# Whisper's search width: 1 is about a quarter quicker than 5, and as
# good on short French requests.
BEAM_SIZE = 1
# Whisper invents text on silence or noise: those pieces are dropped.
MAX_NO_SPEECH = 0.6
MIN_LOGPROB = -1.0
HALLUCINATIONS = re.compile(
    r"sous-titr|amara\.org|merci d'avoir regard|abonnez-vous|"
    r"merci de votre attention|^\W*(merci|bye)\W*$", re.IGNORECASE)
# Noise reduction: how much of the noise is taken off (1 = all of it; a
# little less keeps the voice natural), measured on the last seconds
# before the piece, while nobody spoke.
DENOISE = 0.9
NOISE_SECONDS = 1.0
# A "point" (or "point final") that Whisper did hear at the end is the
# speaker ending the message: it is taken off, and the message sent.
SEND_WORD = re.compile(r"[\s,.;:!?…-]*\bpoint(?:\s+final)?\W*$",
                       re.IGNORECASE)


@contextmanager
def silent_stderr() -> Iterator[None]:
    """PortAudio prints CoreAudio errors (harmless with AirPods) straight
    to the terminal, over the TUI: it is muted while the stream opens and
    closes."""
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


@cache
def whisper_model() -> Any:
    """Loaded once and warmed up, a few seconds (downloaded the first
    time)."""
    from faster_whisper import WhisperModel

    from .speech import safe_progress_bars
    safe_progress_bars()
    model = WhisperModel(STT_MODEL, device="cpu", compute_type="int8")
    # Loaded now rather than on the first message, which they would slow
    # down by over a second: the noise reduction and Whisper's first run.
    import noisereduce  # noqa: F401
    list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                          language=LANGUAGE, beam_size=BEAM_SIZE)[0])
    return model


def download_model() -> None:
    """`make voice`: the transcription model."""
    whisper_model()
    print(f"ecoute Whisper {STT_MODEL} : prete")


def split_send(text: str) -> tuple[str, bool]:
    """The message without the final "point", and whether it was there."""
    match = SEND_WORD.search(text)
    if match is None:
        return text, False
    return text[:match.start()].strip(), True


def denoised(audio: Any, noise: Any) -> Any:
    """`audio` without the background noise heard in `noise`; as it is
    without a sample of it (guessing the noise takes over a second)."""
    if not len(noise):
        return audio
    import noisereduce
    return noisereduce.reduce_noise(
        y=audio, sr=SAMPLE_RATE, y_noise=noise, stationary=True,
        prop_decrease=DENOISE).astype(np.float32)


def transcribe(audio: Any) -> str:
    segments, _ = whisper_model().transcribe(
        audio, language=LANGUAGE, beam_size=BEAM_SIZE, initial_prompt=PROMPT,
        condition_on_previous_text=False, vad_filter=False)
    kept = [segment.text.strip() for segment in segments
            if segment.no_speech_prob < MAX_NO_SPEECH
            and segment.avg_logprob > MIN_LOGPROB
            and not HALLUCINATIONS.search(segment.text)]
    return " ".join(text for text in kept if text)


class Listener:
    """Microphone to text. One thread cuts the audio into pieces of
    speech, never waiting; another transcribes the message they make, its
    latest version only. `on_text` gets that text after each piece, and
    whether the message is finished: silent for SEND_SILENCE_SECONDS and
    transcribed up to its last piece. `state` is "loading", "listening",
    "hearing", "transcribing", "paused" or "error" (then `error` says
    why), `level` the loudness."""

    def __init__(self, on_text: Callable[[str, bool], None]) -> None:
        self.on_text = on_text
        self.paused = False
        self.state = "loading"
        self.level = 0.0
        self.error = ""
        self.stopping = threading.Event()
        self.clearing = threading.Event()
        self.blocks: queue.Queue[Any] = queue.Queue()
        self.jobs: queue.Queue[tuple[int, int, Any, Any]] = queue.Queue()
        self.lock = threading.Lock()
        # The message being said: its number (a new one after each send),
        # how many pieces it has, and the last transcription (pieces, text).
        self.message_id = 0
        self.pieces = 0
        self.heard: tuple[int, str] = (0, "")

    def clear(self) -> None:
        """Forget the message heard so far: it was sent."""
        self.clearing.set()

    def start(self) -> None:
        threading.Thread(target=self.run, daemon=True).start()

    def stop(self) -> None:
        self.stopping.set()

    def run(self) -> None:
        try:
            import sounddevice
            whisper_model()
            with silent_stderr():
                stream = sounddevice.InputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                    blocksize=int(SAMPLE_RATE * BLOCK_SECONDS),
                    callback=self.record)
                stream.start()
            threading.Thread(target=self.transcribing, daemon=True).start()
            try:
                self.listen()
            finally:
                with silent_stderr():
                    stream.close()
        except Exception as error:  # noqa: BLE001  (shown in the TUI)
            self.error = f"{type(error).__name__}: {error}"
            self.state = "error"

    def record(self, data: Any, frames: int, when: Any, status: Any) -> None:
        self.blocks.put(data[:, 0].copy())

    def transcribing(self) -> None:
        """Transcribe the latest version of the message, skipping older
        ones still waiting."""
        while not self.stopping.is_set():
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            while not self.jobs.empty():
                job = self.jobs.get_nowait()
            message_id, pieces, audio, noise = job
            text = transcribe(denoised(audio, noise))
            with self.lock:
                if message_id != self.message_id:
                    continue  # sent or dropped meanwhile
                self.heard = (pieces, text)
            if text and not self.paused:
                self.on_text(text, False)

    def new_message(self) -> None:
        with self.lock:
            self.message_id += 1
            self.pieces = 0
            self.heard = (0, "")

    def listen(self) -> None:
        """Cut the audio into pieces of speech; hand the message they make
        to transcribing() after each one; send it once finished."""
        block = BLOCK_SECONDS
        noise = MIN_LEVEL / NOISE_RATIO
        gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
        preroll: list[Any] = []
        quiet: list[Any] = []  # the last silent blocks: the noise
        piece: list[Any] = []
        message: list[Any] = []  # the pieces of the message being said
        loud = silent = 0
        waited = 0               # silent blocks since the last piece
        while not self.stopping.is_set():
            try:
                data = self.blocks.get(timeout=0.2)
            except queue.Empty:
                data = None
            if self.clearing.is_set():
                self.clearing.clear()
                message = []
                self.new_message()
            if self.paused:
                piece, preroll, quiet, message = [], [], [], []
                loud = silent = 0
                if self.pieces:
                    self.new_message()
                self.state, self.level = "paused", 0.0
                continue
            if data is None:
                continue
            level = float(np.sqrt(np.mean(data ** 2)))
            self.level = level
            speech = level > max(MIN_LEVEL, noise * NOISE_RATIO)
            if not piece:
                if not speech:
                    noise = 0.95 * noise + 0.05 * level
                    quiet = (quiet + [data])[-int(NOISE_SECONDS / block):]
                preroll = (preroll + [data])[-int(PREROLL_SECONDS / block):]
                loud = loud + 1 if speech else 0
                waited = 0 if speech else waited + 1
                pieces, text = self.heard
                behind = pieces != self.pieces
                self.state = "transcribing" if behind else "listening"
                if (self.pieces and not behind
                        and waited * block >= SEND_SILENCE_SECONDS):
                    if text:
                        self.on_text(text, True)
                    message = []
                    self.new_message()
                if loud >= START_BLOCKS:
                    piece, preroll, silent = preroll, [], 0
                    self.state = "hearing"
                continue
            piece.append(data)
            silent = 0 if speech else silent + 1
            if (silent * block < END_SILENCE_SECONDS
                    and len(piece) * block < MAX_PIECE_SECONDS):
                continue
            spoken = (len(piece) - silent) * block
            audio, piece, loud = np.concatenate(piece), [], 0
            if spoken < MIN_SPEECH_SECONDS:
                continue
            message += [audio, gap]
            waited = silent
            self.pieces += 1
            sample = np.concatenate(quiet) if quiet else np.zeros(0)
            self.jobs.put((self.message_id, self.pieces,
                           np.concatenate(message), sample))
