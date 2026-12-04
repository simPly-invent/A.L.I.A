"""Listen to the microphone and transcribe what is said, for /talk.

The audio is cut at each silence, and at each one the whole message said
so far is transcribed again locally by Whisper (faster-whisper): alone, a
short word like "point" is misheard ("Au revoir", "Pour"), at the end of
its sentence it is not. The TUI shows the text, and the message is sent
when the speaker stays silent for SEND_SILENCE_SECONDS, or only
QUICK_SEND_SILENCE_SECONDS when the text heard ends a sentence: a spoken
"point" cannot be the signal, Whisper hears it as punctuation or as
another word. Then clear() starts the next message. On Apple Silicon,
Whisper runs on the GPU (mlx-whisper), several times faster than on the
CPU; FRIDAY_STT=faster keeps faster-whisper. While friday thinks or
speaks, the microphone is "guarding": only a voice clearly louder than
usual, held for BARGE_SECONDS, that Whisper hears as words friday is not
saying herself (her echo), cuts her off (on_barge); what follows is the
next message. FRIDAY_BARGE=off mutes the microphone instead, so that
friday is never cut off. In push-to-talk (`ptt`, /ptt or FRIDAY_PTT=on),
only what is said while `held` counts, and the message is sent when it
is let go, not after a silence. Each piece is cleaned of the background noise
(fan, keyboard, room) before Whisper hears it, keeping the voice.
"""
from __future__ import annotations

import importlib.util
import os
import queue
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from typing import Any

import numpy as np

# Whisper model: change it, then run `make voice`.
STT_MODEL = "small"
STT_ENV = "FRIDAY_STT"
MLX_REPO = f"mlx-community/whisper-{STT_MODEL}-mlx"
LANGUAGE = "fr"
# Vocabulary hint for Whisper.
PROMPT = ("Conversation avec Friday, assistante de programmation : Python, "
          "liste, tuple, dictionnaire, classe, fonction, variable, fichier, "
          "Docker, commit, push, API, terminal.")
# Microphone: FRIDAY_MIC names one (part of its name), otherwise the Mac's
# own, so that Bluetooth earphones stay in their music profile: open, the
# AirPods' microphone switches them to their call profile (24 kHz instead
# of 48), and friday's voice hisses and crackles in them.
# FRIDAY_HEADSET_MIC=on takes the AirPods' first anyway. Else the system's
# default. A microphone still
# silent MIC_READY_SECONDS after opening (a headset switching profile, or
# not worn) is replaced; one sending nothing for MIC_LOST_SECONDS was
# disconnected, and the choice is made again.
MIC_ENV = "FRIDAY_MIC"
HEADSET_MIC_ENV = "FRIDAY_HEADSET_MIC"
HEADSET_MIC = re.compile(r"airpods", re.IGNORECASE)
BUILT_IN_MIC = re.compile(r"macbook|imac|built-in|intégré|internal",
                          re.IGNORECASE)
MIC_READY_SECONDS = 4.0
MIC_LOST_SECONDS = 1.5
SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.03
# Speech: louder than MIN_LEVEL and NOISE_RATIO times the noise floor.
# The Mac's microphone hears a quiet room around 0.002 and a voice
# spoken normally from the desk around 0.005 to 0.02: at 0.01, one had to
# raise one's voice.
MIN_LEVEL = 0.004
NOISE_RATIO = 3.0
# Before Whisper, the message is brought up to SPEECH_RMS, at most
# MAX_GAIN times louder: a voice heard from afar is transcribed as well
# as a near one.
SPEECH_RMS = 0.08
MAX_GAIN = 10.0
START_BLOCKS = 3  # ~0.1 s
PREROLL_SECONDS = 0.3
END_SILENCE_SECONDS = 0.4
MIN_SPEECH_SECONDS = 0.2
MAX_PIECE_SECONDS = 20
# Silence between two pieces of a message.
GAP_SECONDS = 0.3
# Silence that ends and sends the message; shorter after a finished
# sentence ("?", "!", ".") that does not end on a word announcing more
# ("et", "parce que", "euh").
SEND_SILENCE_SECONDS = 1.0
QUICK_SEND_SILENCE_SECONDS = 0.6
SENTENCE_DONE = re.compile(r"[.?!…]\s*$")
TRAILING_OFF = re.compile(
    r"(?:\.\.\.|…|\b(?:et|ou|mais|donc|alors|puis|parce que|car|que|qui"
    r"|de|du|des|le|la|les|un|une|avec|pour|sur|dans|euh+|heu+|hm+|genre"
    r"|enfin|bref|and|or|but|so|the|a|to))\W*$", re.IGNORECASE)
BEAM_SIZE = 1
# Whisper hallucinations on silence, dropped.
MAX_NO_SPEECH = 0.6
MIN_LOGPROB = -1.0
HALLUCINATIONS = re.compile(
    r"sous-titr|amara\.org|merci d'avoir regard|abonnez-vous|"
    r"merci de votre attention|^\W*(merci|bye)\W*$", re.IGNORECASE)
# Noise reduction strength, and length of the noise sample.
DENOISE = 0.9
NOISE_SECONDS = 1.0
# A message that is only a hesitation ("Hmm.", "Euh...") is not sent.
FILLER = re.compile(r"\W*(?:h?m+|euh+|heu+|ah+|oh+|hein|bah|ben|bon)\W*",
                    re.IGNORECASE)
# Her name, as Whisper may write it.
NAME = r"(?:friday|fra[iïy]+d[aeéè]+[iy]?|fraideille)"
# A message that is only a farewell ("Au revoir Friday") ends /talk.
FAREWELL = re.compile(
    r"\W*(?:(?:bon|bien|alors)\W+)?(?:au revoir|bonne nuit|bye|salut|à plus"
    r"|fin de l'écoute|arr[êe]te (?:l'écoute|d'écouter)|stop)"
    rf"(?:\W+{NAME})?(?:\W+merci(?:\W+{NAME})?)?\W*", re.IGNORECASE)
# A message that only asks friday to be quiet, said over her: she stops,
# and no turn starts.
HUSH = re.compile(
    r"\W*(?:(?:non|ok|bon|oh|eh)\W+)?(?:stop|attends?|attendez|chut"
    r"|tais[- ]toi|silence|pause|arr[êe]te(?:[- ]toi)?|c'est bon"
    r"|ça suffit|ça va|ok|okay|d'accord|merci)"
    rf"(?:\W+{NAME})?(?:\W+(?:stop|merci|chut))?\W*", re.IGNORECASE)
# Cutting friday off (barge-in). Her voice reaches the microphone through
# the Mac's speakers: guarding, speech must be BARGE_LEVEL times louder
# than MIN_LEVEL, and last BARGE_SECONDS before Whisper hears it, again
# every BARGE_RECHECK_SECONDS of speech; heard words found for
# ECHO_SHARE of them in what friday says are her echo.
BARGE_ENV = "FRIDAY_BARGE"
BARGE_LEVEL = 2.5
BARGE_SECONDS = 0.5
BARGE_RECHECK_SECONDS = 1.0
ECHO_SHARE = 0.6
ECHO_MIN_LETTERS = 3
# ECHO_RUN words in a row, in the order friday said them, are her voice
# heard through the speakers: taken out of what the user says over her.
ECHO_RUN = 3
# Push-to-talk by default for /talk.
PTT_ENV = "FRIDAY_PTT"
# A trailing "point" or "point final" also sends the message.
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


def microphones(skip: set[str]) -> list[tuple[int, str]]:
    """The input devices to try, best first: the one FRIDAY_MIC names,
    the AirPods with FRIDAY_HEADSET_MIC=on, the Mac's own, the system's
    default. The device list is read again, so that a device connected
    or gone since is seen, unless the voice plays. The caller holds
    speech.portaudio_lock."""
    import sounddevice

    from .speech import refresh_devices
    with silent_stderr():
        refresh_devices()
    inputs = [(index, device["name"])
              for index, device in enumerate(sounddevice.query_devices())
              if device["max_input_channels"] > 0
              and device["name"] not in skip]
    wanted = os.environ.get(MIC_ENV, "").lower()
    default = sounddevice.query_devices(kind="input")["name"]
    headset = os.environ.get(HEADSET_MIC_ENV, "").strip().lower() in (
        "on", "1", "true", "yes", "oui")
    return sorted(inputs, key=lambda item: (
        not (wanted and wanted in item[1].lower()),
        not (headset and HEADSET_MIC.search(item[1])),
        not BUILT_IN_MIC.search(item[1]),
        item[1] != default))


@cache
def use_mlx() -> bool:
    """Whether the listening runs on mlx-whisper (Apple Silicon)."""
    wanted = os.environ.get(STT_ENV, "")
    if wanted:
        return wanted == "mlx"
    return importlib.util.find_spec("mlx_whisper") is not None


@cache
def whisper_model() -> Any:
    """Loaded once and warmed up, a few seconds (downloaded the first
    time)."""
    from faster_whisper import WhisperModel

    from .speech import safe_progress_bars
    safe_progress_bars()
    model = WhisperModel(STT_MODEL, device="cpu", compute_type="int8")
    import noisereduce  # noqa: F401
    list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                          language=LANGUAGE, beam_size=BEAM_SIZE)[0])
    return model


# Whisper runs on this one thread only: MLX keeps its Metal state per
# thread, and the model used from several (warm-up, transcription,
# barge-in check), even one at a time, corrupts memory and crashes the
# process (EXC_BREAKPOINT in libmlx). One worker also serializes the
# barge-in check and the message's transcription, which may ask at once.
_whisper = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")


def warm_listening() -> None:
    """The model that transcribes the microphone, loaded and warmed up
    (downloaded the first time)."""
    _whisper.submit(warm_listening_now).result()


@cache
def warm_listening_now() -> None:
    if not use_mlx():
        whisper_model()
        return
    from .speech import safe_progress_bars
    safe_progress_bars()
    import mlx_whisper
    import noisereduce  # noqa: F401
    mlx_whisper.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                           path_or_hf_repo=MLX_REPO, language=LANGUAGE,
                           temperature=0.0)


def download_model() -> None:
    """`make voice`: the transcription models (the faster-whisper one
    also checks what XTTS said)."""
    whisper_model()
    warm_listening()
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


def louder(audio: Any) -> Any:
    """`audio` brought up to SPEECH_RMS (its loud part, not the pauses),
    at most MAX_GAIN times, never clipped."""
    if not len(audio):
        return audio
    loud = np.abs(audio)
    loud = audio[loud > np.percentile(loud, 50)]
    rms = float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 0.0
    peak = float(np.abs(audio).max())
    if rms <= 0 or peak <= 0:
        return audio
    gain = min(MAX_GAIN, SPEECH_RMS / rms, 0.99 / peak)
    if gain <= 1:
        return audio
    return (audio * gain).astype(np.float32)


def barge_enabled() -> bool:
    """Whether friday can be cut off by speaking over her (BARGE_ENV)."""
    return os.environ.get(BARGE_ENV, "on").strip().lower() not in (
        "off", "0", "false", "no", "non")


def ptt_default() -> bool:
    """Whether /talk starts in push-to-talk (PTT_ENV)."""
    return os.environ.get(PTT_ENV, "").strip().lower() in (
        "on", "1", "true", "yes", "oui")


def echo_words(text: str) -> list[str]:
    """The words of `text` that tell an echo, lowercase and unaccented."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return [word for word in re.findall(r"\w+", plain)
            if len(word) >= ECHO_MIN_LETTERS]


def plain_word(word: str) -> str:
    """`word` lowercase and unaccented."""
    plain = unicodedata.normalize("NFKD", word.lower())
    return "".join(char for char in plain if not unicodedata.combining(char))


def strip_echo(heard: str, said: str) -> str:
    """`heard` without friday's own voice: every run of ECHO_RUN words or
    more found, in the same order, in what she said (`said`)."""
    tokens = list(re.finditer(r"\w+", heard))
    words = [plain_word(token.group()) for token in tokens]
    spoken = [plain_word(word) for word in re.findall(r"\w+", said)]
    if len(words) < ECHO_RUN or len(spoken) < ECHO_RUN:
        return heard
    runs = {tuple(spoken[i:i + ECHO_RUN])
            for i in range(len(spoken) - ECHO_RUN + 1)}
    echoed = [False] * len(words)
    for i in range(len(words) - ECHO_RUN + 1):
        if tuple(words[i:i + ECHO_RUN]) in runs:
            echoed[i:i + ECHO_RUN] = [True] * ECHO_RUN
    if not any(echoed):
        return heard
    kept, start = [], 0
    for token, echo in zip(tokens, echoed):
        if echo:
            kept.append(heard[start:token.start()])
            start = token.end()
    kept.append(heard[start:])
    text = re.sub(r"\s+", " ", "".join(kept))
    text = re.sub(r"\s+([,.;:!?…])", r"\1", text)
    return re.sub(r"^[\s,.;:!?…-]+", "", text).strip()


def echoes(heard: str, said: str) -> bool:
    """Whether `heard` is friday's own voice saying `said`."""
    words = echo_words(heard)
    if not words:
        return False
    known = set(echo_words(said))
    return sum(word in known for word in words) >= ECHO_SHARE * len(words)


def transcribe(audio: Any) -> str:
    return _whisper.submit(transcribe_now, audio).result()


def transcribe_now(audio: Any) -> str:
    if use_mlx():
        import mlx_whisper
        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=MLX_REPO, language=LANGUAGE,
            temperature=0.0, initial_prompt=PROMPT,
            condition_on_previous_text=False)
        found = [(segment["text"], segment["no_speech_prob"],
                  segment["avg_logprob"]) for segment in result["segments"]]
    else:
        segments, _ = whisper_model().transcribe(
            audio, language=LANGUAGE, beam_size=BEAM_SIZE,
            initial_prompt=PROMPT, condition_on_previous_text=False,
            vad_filter=False)
        found = [(segment.text, segment.no_speech_prob, segment.avg_logprob)
                 for segment in segments]
    kept = [text.strip() for text, no_speech, logprob in found
            if no_speech < MAX_NO_SPEECH and logprob > MIN_LOGPROB
            and not HALLUCINATIONS.search(text)]
    return " ".join(text for text in kept if text)


def send_silence(text: str) -> float:
    """The silence after which `text` is sent: shorter when it ends a
    sentence."""
    if SENTENCE_DONE.search(text) and not TRAILING_OFF.search(text):
        return QUICK_SEND_SILENCE_SECONDS
    return SEND_SILENCE_SECONDS


class Listener:
    """Microphone to text. One thread cuts the audio into pieces of
    speech, never waiting; another transcribes the message they make, its
    latest version only. `on_text` gets that text after each piece, and
    whether the message is finished: silent for send_silence() and
    transcribed up to its last piece. `state` is "loading", "listening",
    "hearing", "transcribing", "paused" or "error" (then `error` says
    why), `level` the loudness.

    `guarding` is set while friday thinks or speaks: speech then only
    counts once it cuts her off, on_barge getting what Whisper heard
    (`barged` until guarding ends); `echo_text` gives what she says, to
    tell her own voice from the user's.

    With `ptt` (push-to-talk), speech only starts a piece while `held`;
    letting go ends the piece being said, and the message is finished
    once transcribed, whatever the silence."""

    def __init__(self, on_text: Callable[[str, bool], None],
                 on_barge: Callable[[str], None] | None = None,
                 echo_text: Callable[[], str] | None = None) -> None:
        self.on_text = on_text
        self.on_barge = on_barge
        self.echo_text = echo_text
        self.guarding = False
        self.barged = False
        # The message began over friday: her voice is taken out of it.
        self.over_echo = False
        self.paused = False
        self.ptt = False
        self.held = False
        self.state = "loading"
        self.level = 0.0
        self.error = ""
        self.stopping = threading.Event()
        self.clearing = threading.Event()
        self.blocks: queue.Queue[Any] = queue.Queue()
        self.jobs: queue.Queue[tuple[int, int, Any, Any]] = queue.Queue()
        self.lock = threading.Lock()
        # Current message: id, pieces, last transcription (pieces, text).
        self.mic = ""
        self.silent_mics: set[str] = set()  # they sent only silence
        self.message_id = 0
        self.pieces = 0
        self.heard: tuple[int, str] = (0, "")
        # When the message sent last stopped being said (time.monotonic()).
        self.ended_at = 0.0

    def clear(self) -> None:
        """Forget the message heard so far: it was sent."""
        self.clearing.set()

    def start(self) -> None:
        threading.Thread(target=self.run, daemon=True).start()

    def stop(self) -> None:
        self.stopping.set()

    def run(self) -> None:
        try:
            warm_listening()
            threading.Thread(target=self.transcribing, daemon=True).start()
            while not self.stopping.is_set():
                if self.paused:  # the microphone stays closed
                    self.state, self.level = "paused", 0.0
                    self.stopping.wait(0.05)
                    continue
                stream = self.open()
                try:
                    self.listen()
                finally:
                    from .speech import portaudio_lock
                    with portaudio_lock, silent_stderr():
                        stream.close()
                    while not self.blocks.empty():
                        self.blocks.get_nowait()
        except Exception as error:  # noqa: BLE001
            self.error = f"{type(error).__name__}: {error}"
            self.state = "error"

    def open(self) -> Any:
        """Open the best microphone that opens at all."""
        import sounddevice

        from .speech import portaudio_lock
        with portaudio_lock:
            for device, name in microphones(self.silent_mics):
                try:
                    with silent_stderr():
                        stream = sounddevice.InputStream(
                            device=device, samplerate=SAMPLE_RATE,
                            channels=1, dtype="float32",
                            blocksize=int(SAMPLE_RATE * BLOCK_SECONDS),
                            callback=self.record)
                        stream.start()
                except Exception:  # noqa: BLE001, S112
                    continue
                self.mic, self.state = name, "opening"
                return stream
        raise RuntimeError("aucun micro disponible")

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
            text = transcribe(louder(denoised(audio, noise)))
            if self.over_echo and self.echo_text is not None:
                text = strip_echo(text, self.echo_text())
            with self.lock:
                if message_id != self.message_id:
                    continue
                self.heard = (pieces, text)
            if text and not self.paused:
                self.on_text(text, False)

    def barge(self, piece: list[Any], quiet: list[Any]) -> bool:
        """Whether `piece`, said while guarding, cuts friday off: words,
        not a hesitation nor her echo. Then on_barge gets them."""
        if self.on_barge is None:
            return False
        sample = np.concatenate(quiet) if quiet else np.zeros(0)
        text = transcribe(louder(denoised(np.concatenate(piece), sample)))
        said = self.echo_text() if self.echo_text is not None else ""
        if said:
            text = strip_echo(text, said)
        if not text or FILLER.fullmatch(text):
            return False
        if said and echoes(text, said):
            return False
        self.barged = self.over_echo = True
        self.on_barge(text)
        return True

    def new_message(self) -> None:
        with self.lock:
            self.message_id += 1
            self.pieces = 0
            self.heard = (0, "")
            self.over_echo = False

    def listen(self) -> None:
        """Cut the audio into pieces of speech; hand the message they make
        to transcribing() after each one; send it once finished. Returns
        when paused, for the microphone to be closed, or when it is silent
        or gone, for another one to be opened."""
        block = BLOCK_SECONDS
        noise = MIN_LEVEL / NOISE_RATIO
        gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
        preroll: list[Any] = []
        quiet: list[Any] = []  # recent silence: the noise sample
        piece: list[Any] = []
        message: list[Any] = []  # the pieces of the message being said
        loud = silent = 0
        waited = 0               # silent blocks since the last piece
        opened = heard = time.monotonic()
        guarded = False          # guarding at the previous block
        check_at = BARGE_SECONDS  # speech heard when Whisper checks
        while not self.stopping.is_set():
            try:
                data = self.blocks.get(timeout=0.2)
                heard = time.monotonic()
            except queue.Empty:
                data = None
            if self.clearing.is_set():
                self.clearing.clear()
                message = []
                self.new_message()
            if self.paused:
                if self.pieces:
                    self.new_message()
                self.state, self.level = "paused", 0.0
                return
            if not self.guarding:
                self.barged = False
            guard = self.guarding and not self.barged
            if guard and not guarded:
                # Friday speaks: the message being said, if any, is over.
                message, piece, loud = [], [], 0
                self.new_message()
            guarded = guard
            if time.monotonic() - heard > MIC_LOST_SECONDS:
                return
            if data is None:
                continue
            if self.state == "opening":
                if not np.any(data):
                    if time.monotonic() - opened > MIC_READY_SECONDS:
                        self.silent_mics.add(self.mic)
                        return
                    continue
                self.state = "listening"
            level = float(np.sqrt(np.mean(data ** 2)))
            self.level = level
            threshold = max(MIN_LEVEL * (BARGE_LEVEL if guard else 1.0),
                            noise * NOISE_RATIO)
            speech = level > threshold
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
                done = (not self.held if self.ptt
                        else waited * block >= send_silence(text))
                if self.pieces and not behind and done:
                    if text:
                        self.ended_at = time.monotonic() - waited * block
                        self.on_text(text, True)
                    message = []
                    self.new_message()
                if loud >= START_BLOCKS and (self.held or not self.ptt):
                    piece, preroll, silent = preroll, [], 0
                    check_at = BARGE_SECONDS
                    self.state = "hearing"
                continue
            piece.append(data)
            silent = 0 if speech else silent + 1
            if guard and (len(piece) - silent) * block >= check_at:
                check_at += BARGE_RECHECK_SECONDS
                guard = not self.barge(piece, quiet)
                guarded = guard
            let_go = self.ptt and not self.held
            if (silent * block < END_SILENCE_SECONDS and not let_go
                    and len(piece) * block < MAX_PIECE_SECONDS):
                continue
            if guard:  # not the user, or not over friday: dropped
                piece, loud = [], 0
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
