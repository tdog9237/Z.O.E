import asyncio
import os
import sys
import io
import re
import time
import wave
import threading
import numpy as np
import scipy.signal
import soundfile as sf
import torch
try:
    import torchaudio
except ImportError:
    torchaudio = None  # optional: only used as a monkey-patch target below
from pathlib import Path
from typing import Optional

# Monkey-patch torchaudio.load with soundfile on Windows
def _soundfile_load(filepath, **kwargs):
    data, sr = sf.read(filepath)
    tensor = torch.from_numpy(data).float()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.transpose(0, 1)
    return tensor, sr

if torchaudio is not None:
    torchaudio.load = _soundfile_load

# Global TTS configuration
_kokoro_pipeline = None
_f5_tts_model = None
# F5 inference is not re-entrant: concurrent calls corrupt the diffusion sampler and
# fight for VRAM, so all clone synthesis is serialized through this lock.
_f5_lock = threading.Lock()
_default_voice = "en-US-AvaNeural"  # Default warm conversational Maple-style voice (switchable live via UI dropdown!)
_maple_turn_idx = 0

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_BRAIN_DIR = os.path.join(_BASE_DIR, "brain_engine")
if os.path.isdir(_BRAIN_DIR) and _BRAIN_DIR not in sys.path:
    sys.path.insert(0, _BRAIN_DIR)
from v27_fractal_tokenizer import fix_contractions
MARGOT_REF_AUDIO = os.path.join(_BASE_DIR, "assets", "voices", "margot_robbie_ref.wav")
MARGOT_REF_TEXT = "I had a nice cup of tea and I went for a swim."
F5TTS_CKPT = os.path.join(_BASE_DIR, "assets", "voices", "model_1250000.safetensors")
F5TTS_VOCAB = os.path.join(_BASE_DIR, "assets", "voices", "vocab.txt")

def get_f5tts_model():
    """Initializes and returns the singleton GPU F5-TTS zero-shot voice cloning model."""
    global _f5_tts_model
    if _f5_tts_model is None:
        try:
            from f5_tts.api import F5TTS
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Zoe Neural TTS] Initializing Margot Robbie F5-TTS on {device}...")
            t0 = time.time()
            _f5_tts_model = F5TTS(
                model="F5TTS_v1_Base",
                ckpt_file=F5TTS_CKPT,
                vocab_file=F5TTS_VOCAB,
                device=device
            )
            print(f"[Zoe Neural TTS] F5-TTS Margot Robbie clone ready in {time.time()-t0:.2f}s on {device}!")
        except Exception as e:
            print(f"[Zoe Neural TTS] Notice initializing F5-TTS: {e}")
            _f5_tts_model = None
    return _f5_tts_model

def synthesize_edge_tts_pcm(clean: str, voice: str = "en-US-AvaNeural") -> Optional[bytes]:
    """Synthesizes studio-grade neural speech via Edge TTS decoded into 24kHz 16-bit PCM."""
    try:
        import edge_tts
        import av
        import concurrent.futures

        async def _gen():
            if voice in ("en-US-AvaNeural", "en-US-EmmaNeural", "en-US-AvaMultilingualNeural", "en-US-EmmaMultilingualNeural"):
                c = edge_tts.Communicate(clean, voice, rate="+3%", pitch="+1Hz")
            else:
                c = edge_tts.Communicate(clean, voice)
            data = b""
            async for chunk in c.stream():
                if chunk["type"] == "audio":
                    data += chunk["data"]
            return data

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                mp3_bytes = ex.submit(asyncio.run, _gen()).result()
        else:
            mp3_bytes = asyncio.run(_gen())

        if not mp3_bytes:
            return None

        container = av.open(io.BytesIO(mp3_bytes))
        resampler = av.AudioResampler(format='s16', layout='mono', rate=24000)
        pcm_chunks = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                pcm_chunks.append(rf.to_ndarray().tobytes())
        pcm_bytes = b''.join(pcm_chunks)
        tail_silence = b'\x00' * 33600  # 0.70s silence to flush AVTR-1 405ms future lookahead
        return pcm_bytes + tail_silence
    except Exception as e:
        print(f"[Zoe Edge-TTS] Notice: {e}")
        return None

def _clean_text(text: str) -> str:
    if not text:
        return ""

    # 1. Strip ALL code (closed fences, unclosed/truncated fences, and raw code lines)
    #    Zoe must NEVER read source code, syntax, or variable names out loud.
    has_code = (
        "```" in text
        or bool(re.search(r'(?m)^\s*(?:import\s+\w+|from\s+\w+\s+import\s+|def\s+\w+\s*\(|class\s+\w+[:\(]|pygame\.|if\s+__name__\s*==)', text))
    )
    # Strip closed ```...``` blocks first, then any unclosed ```... to end-of-string
    text = re.sub(r'```[\s\S]*?```', ' ', text)
    text = re.sub(r'```[\s\S]*$', ' ', text)

    # Strip any stray unfenced code lines or Python comment lines so code is never spoken
    cleaned_lines = []
    code_line_re = re.compile(
        r'^\s*(?:'
        r'import\s+[\w.,\s]+|'
        r'from\s+[\w.]+\s+import\s+.*|'
        r'def\s+\w+\s*\(.*\)\s*:|'
        r'class\s+\w+(?:\(.*\))?\s*:|'
        r'(?:while|for|if|elif|else|try|except|finally|with)\b.*:\s*$|'
        r'return\b.*|'
        r'(?:pygame|sys|os|np|torch|plt|cv2)\.\w+.*|'
        r'[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*\s*[+\-*/]?=\s*[\[\(\{\d"\']?.*|'
        r'#.*'
        r')$'
    )
    for line in text.splitlines():
        if code_line_re.match(line):
            has_code = True
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    # Strip inline code expressions containing punctuation/calls (e.g. `clock.tick(60)`), keep plain words
    text = re.sub(r'`([^`]*[()\[\]{}=._/\\+\-*<>][^`]*)`', ' ', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # 2. Strip think blocks, citations, URLs, emoji, LaTeX commands, and markdown emphasis/bullets
    text = re.sub(r'<think>[\s\S]*?(?:</think>|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    # Expand Latin abbreviations so TTS speaks smoothly without choppy pauses on periods
    text = re.sub(r'\bi\.e\.\s*,?', 'that is, ', text, flags=re.IGNORECASE)
    text = re.sub(r'\be\.g\.\s*,?', 'for example, ', text, flags=re.IGNORECASE)
    # Strip multi-term display math blocks ($$...$$ and \[...\]) so TTS speaks plain English prose cleanly
    text = re.sub(r'\$\$[\s\S]*?\$\$', ' ', text)
    text = re.sub(r'\\\[[\s\S]*?\\\]', ' ', text)
    # Convert common LaTeX math symbols into natural spoken English
    latex_spoken = [
        (r'\\iff\b', ' if and only if '),
        (r'\\implies\b|\\Rightarrow\b', ' implies '),
        (r'\\to\b|\\rightarrow\b', ' to '),
        (r'\\subseteq\b|\\subset\b', ' is a subset of '),
        (r'\\in\b', ' in '),
        (r'\\notin\b', ' not in '),
        (r'\\ni\b', ' contains '),
        (r'\\times\b', ' times '),
        (r'\\land\b', ' and '),
        (r'\\lor\b', ' or '),
        (r'\\neg\b', ' not '),
        (r'\\neq\b', ' is not equal to '),
        (r'\\leq\b|\\le\b', ' is at most '),
        (r'\\geq\b|\\ge\b', ' is at least '),
        (r'\\approx\b', ' approximately '),
        (r'\\dots\b|\\ldots\b|\\cdots\b', ' and so on '),
        (r'\\(?:alpha|beta|gamma|delta|epsilon|theta|lambda|mu|pi|sigma|tau|phi|omega)\b', lambda m: ' ' + m.group(0)[1:] + ' '),
    ]
    for pat, repl in latex_spoken:
        text = re.sub(pat, repl, text)
    text = text.replace('$$', ' ').replace('$', ' ')
    text = re.sub(r'\\[a-zA-Z]+', ' ', text)
    text = re.sub(r'[{}]', '', text)
    text = re.sub(r'_(\w+)', r' \1', text)
    text = re.sub(r'[\U00010000-\U0010ffff\u2600-\u27ff\ufe0f#]', '', text)
    # Unwrap bold (**text**) and italic (__text__) so asterisks are never stripped along with the words inside them!
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'__([^_]+)__', r'\1', text)
    text = re.sub(r'(?:^|\s)[-*•]+\s+', ' ', text)

    # 3. Convert laughter stage directions to natural vocal laugh words for Edge-TTS
    text = re.sub(r'\*(?:laughs?|giggles?|chuckles?|snickers?)\*\s*(?=(?:haha|hehe|ah\s*haha))', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\*(?:laughs?|chuckles?)\*', 'Haha, ', text, flags=re.IGNORECASE)
    text = re.sub(r'\*(?:giggles?|snickers?)\*', 'Hehe, ', text, flags=re.IGNORECASE)
    text = re.sub(r'\*[a-zA-Z\s]{2,28}\*', '', text)
    text = text.replace('*', '')
    text = re.sub(r'\(laughs?\)|\(giggles?\)|\(chuckles?\)', 'Haha, ', text, flags=re.IGNORECASE)

    # 4. Clean leading or duplicate punctuation left behind & soften em-dash pauses for warm speech cadence
    text = re.sub(r'\s*[—–]\s*', ', ', text)
    text = re.sub(r'^[,\.!\?;:\-\s]+', '', text)
    text = re.sub(r'\s+([,;:\-\.\?!])', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = fix_contractions(text)
    if has_code:
        # Remove awkward markdown meta-phrases if present
        text = re.sub(r"[^.!?]*\bmarkdown code blocks?\b[^.!?]*[.!?]?\s*", "", text, flags=re.IGNORECASE).strip()
        if not text:
            text = "I've put that code together and double-checked it for you! Just click the Copy button in the top right of the code box to try it out."
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    text = re.sub(r'\.{2,}', '.', text)
    if text and text[-1] not in ".!?":
        text += "."
    return text

def get_kokoro_pipeline():
    """Initializes and returns the singleton GPU Kokoro TTS pipeline (kept resident in VRAM)."""
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        try:
            from kokoro import KPipeline
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Zoe Neural TTS] Initializing Kokoro-82M on {device}...")
            _kokoro_pipeline = KPipeline(lang_code="a", device=device)
            list(_kokoro_pipeline("Ready.", voice="af_heart"))
            print(f"[Zoe Neural TTS] Kokoro Neural Voice Ready on {device} (Fallback Voice: af_heart)!")
        except Exception as e:
            print(f"[Zoe Neural TTS] Notice initializing Kokoro: {e}")
            _kokoro_pipeline = None
    return _kokoro_pipeline

def synthesize_local_pcm(text: str, voice: str = "en-US-AriaNeural") -> Optional[bytes]:
    """
    Synthesizes studio-grade, lip-sync-locked neural speech (24kHz Mono 16-bit PCM).
    Primary: Edge-TTS (`en-US-AriaNeural` for Maria avatar — 0% GPU contention so AVTR-1 never drifts out of sync!).
    Fallback: Local GPU Kokoro-82M (`af_heart`), then Windows SAPI.
    Optional: set ZOE_USE_MARGOT=1 only if explicitly requesting F5-TTS voice cloning.
    """
    clean = _clean_text(text)
    if not clean:
        return None

    use_f5 = os.environ.get("ZOE_USE_MARGOT", "0") == "1"
    kokoro_voices = {"af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "bf_emma", "bf_isabella"}
    kokoro_to_edge = {
        "bf_emma": "en-GB-SoniaNeural",
        "bf_isabella": "en-GB-LibbyNeural",
        "af_heart": "en-US-AvaNeural",
        "af_bella": "en-US-AriaNeural",
        "af_nicole": "en-US-JennyNeural",
        "af_sarah": "en-US-AvaNeural",
        "af_sky": "en-US-MichelleNeural",
    }

    # 1. Primary: Edge-TTS Neural Voice (0% GPU contention with AVTR-1).
    #    If user chose a Kokoro voice ID (e.g. bf_emma) in an environment without Kokoro installed,
    #    seamlessly map it to the matching Edge-TTS neural voice instead of going silent!
    use_kokoro_direct = (not use_f5) and (voice in kokoro_voices) and (get_kokoro_pipeline() is not None)
    if not use_f5 and not use_kokoro_direct:
        if voice in kokoro_voices:
            edge_voice = kokoro_to_edge.get(voice, "en-US-AvaNeural")
        else:
            edge_voice = voice if ("Neural" in str(voice)) else "en-US-AvaNeural"
        t0 = time.time()
        pcm = synthesize_edge_tts_pcm(clean, voice=edge_voice)
        if not pcm:
            time.sleep(0.5)
            pcm = synthesize_edge_tts_pcm(clean, voice=edge_voice)
        if pcm:
            dur = len(pcm) / 48000.0
            print(f"[Zoe Edge-TTS] Synthesized 24kHz '{edge_voice}' ({dur:.2f}s) in {(time.time()-t0)*1000:.0f}ms (0% GPU load -> locked lip-sync)!", flush=True)
            return pcm

    # 2. Secondary / Offline Fallback: Ultra-Fast Local GPU Kokoro-82M
    if not use_f5:
        pipeline = get_kokoro_pipeline()
        if pipeline is not None:
            try:
                t0 = time.time()
                chosen_voice = voice if voice in kokoro_voices else os.environ.get("ZOE_KOKORO_VOICE", "af_heart")
                generator = pipeline(clean, voice=chosen_voice, speed=1.0)
                all_chunks = []
                for gs, ps, audio in generator:
                    if hasattr(audio, "cpu"):
                        audio = audio.detach().cpu().numpy()
                    all_chunks.append(np.asarray(audio, dtype=np.float32))

                if all_chunks:
                    full_audio = np.concatenate(all_chunks)
                    max_val = float(np.max(np.abs(full_audio)))
                    if max_val > 0.01:
                        full_audio = (full_audio / max_val) * 0.88
                    fade_len = min(int(0.010 * 24000), len(full_audio) // 4)
                    if fade_len > 0:
                        full_audio[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                        full_audio[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    pcm16 = (np.clip(full_audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    tail_silence = b'\x00' * 33600
                    total_payload = pcm16 + tail_silence
                    dur = len(total_payload) / 48000.0
                    print(f"[Zoe Kokoro TTS] Synthesized 24kHz '{chosen_voice}' ({dur:.2f}s) in {(time.time()-t0)*1000:.1f}ms on GPU!", flush=True)
                    return total_payload
            except Exception as e:
                print(f"[Zoe Kokoro TTS] GPU Synthesis notice: {e}", flush=True)

    # 3. Optional Cloned Voice (only when ZOE_USE_MARGOT=1 is explicitly set)
    clone_voices = {"margot_robbie", "margot", "zoe_cloned", "default",
                    "margot_robbie_f5", "margot_f5", "zoe_cloned_f5"}
    if use_f5 and voice in clone_voices:
        f5 = get_f5tts_model()
        if f5 is not None and os.path.exists(MARGOT_REF_AUDIO):
            try:
                t0 = time.time()
                gen_input = clean if clean.endswith((".", "!", "?")) else (clean + ".")
                gen_input = gen_input + " ."
                with _f5_lock:
                    wav, sr, _ = f5.infer(
                        ref_file=MARGOT_REF_AUDIO,
                        ref_text=MARGOT_REF_TEXT,
                        gen_text=gen_input,
                        nfe_step=16,
                        speed=0.92
                    )
                if wav is not None and len(wav) > 0:
                    if wav.ndim > 1:
                        wav = wav.squeeze()
                    max_val = float(np.max(np.abs(wav)))
                    if max_val > 0.01:
                        wav = (wav / max_val) * 0.75
                    fade_in_len = min(int(0.015 * 24000), len(wav) // 4)
                    fade_out_len = min(int(0.020 * 24000), len(wav) // 4)
                    if fade_in_len > 0:
                        wav[:fade_in_len] *= np.linspace(0.0, 1.0, fade_in_len)
                    if fade_out_len > 0:
                        wav[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len)
                    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                    tail_silence = b'\x00' * 33600
                    total_payload = pcm16 + tail_silence
                    dur = len(total_payload) / 48000.0
                    print(f"[Zoe Margot F5-TTS] Cloned 24kHz audio ({dur:.2f}s) in {(time.time()-t0)*1000:.1f}ms on local RTX GPU!", flush=True)
                    return total_payload
            except Exception as e:
                print(f"[Zoe Margot F5-TTS] Generation notice: {e}", flush=True)

    # 3. Fallback to in-memory SAPI if Kokoro fails
    try:
        import win32com.client
        stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
        fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 39  # SAFT24kHz16BitMono
        stream.Format = fmt
        v = win32com.client.Dispatch("SAPI.SpVoice")
        v.AudioOutputStream = stream
        v.Speak(clean)
        pcm_bytes = bytes(stream.GetData())
        if pcm_bytes:
            return pcm_bytes + (b'\x00' * 9600)
    except Exception as e:
        print(f"[Zoe TTS] SAPI fallback notice: {e}")

    return None

def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Wraps raw 16-bit linear mono PCM bytes into standard in-memory WAV format (0ms overhead)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()

def play_to_host_system_audio(pcm_bytes: bytes, sample_rate: int = 24000):
    """
    Plays synthesized audio directly to the Windows default playback device via WASAPI.
    Enables remote capture by RustDesk, OBS, Discord, and local speakers without requiring an active browser tab.
    """
    if os.environ.get("ZOE_PLAY_SYSTEM_AUDIO", "0") != "1":
        return

    try:
        import winsound
        import threading
        wav_data = pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
        def _play():
            try:
                winsound.PlaySound(wav_data, winsound.SND_MEMORY)
            except Exception as ex:
                print(f"[Zoe System Audio] Playback notice: {ex}")
        threading.Thread(target=_play, daemon=True, name="ZoeHostAudioPlayback").start()
    except Exception as e:
        print(f"[Zoe System Audio] Direct output notice: {e}")

def _apply_maple_backchannel(speech_text: str, user_prompt: str = "") -> str:
    """Adds warm, natural conversational backchannels ('Hmm, yeah...', 'Mm-hmm, yeah...') like ChatGPT Maple."""
    global _maple_turn_idx
    if os.environ.get("ZOE_MAPLE_BACKCHANNELS", "1") != "1":
        return speech_text
    if not speech_text:
        return speech_text
    words = speech_text.split()
    if len(words) <= 4:
        return speech_text
    low = speech_text.lstrip().lower()
    openers = (
        "hmm", "mm-hmm", "mmm", "oh", "ooh", "ah", "aha", "yeah", "yep",
        "right", "well", "sure", "of course", "hey", "hi", "haha", "hehe",
        "done", "sorry", "good",
    )
    if any(low.startswith(op) for op in openers):
        return speech_text

    _maple_turn_idx += 1
    if _maple_turn_idx % 4 == 0:
        return speech_text

    up = (user_prompt or "").strip().lower()
    is_question = "?" in up or up.startswith((
        "what", "why", "how", "who", "where", "when", "tell", "explain",
        "show", "describe", "can you", "could you",
    ))
    if is_question:
        cues = (
            "Hmm, yeah, ", "Mmm, let's see, ", "Ooh, good question. ",
            "Ah, right, ", "Hmm, so, ", "Yeah, so, ",
        )
    else:
        cues = (
            "Mm-hmm, yeah, ", "Oh, yeah! ", "Hmm, totally, ",
            "Ah, yeah, ", "Right, yeah, ",
        )
    cue = cues[(_maple_turn_idx - 1) % len(cues)]
    body = speech_text.lstrip()
    if cue.endswith(", ") and body and body[0].isupper() and not body.startswith(("I ", "I'", "I’")):
        first_tok = body.split()[0].rstrip(".,!?;:")
        if not first_tok.isupper():
            body = body[0].lower() + body[1:]
    return cue + body


def _prepare_speech_with_laughter(text: str, voice: str = "en-US-AvaNeural", user_prompt: str = "") -> Optional[bytes]:
    """Detects humor/laughter via LaughterEngine, synthesizes speech, and places authentic 24kHz laughter PCM naturally."""
    laugh_pcm = None
    speech_text = text
    laugh_at_end = False

    # Only enable laughter if explicitly requested by environment or natural human laugh samples exist
    if os.environ.get("ZOE_ENABLE_LAUGHTER", "0") == "1":
        try:
            from laughter_engine import get_laughter_engine
            le = get_laughter_engine()
            res = le.process_and_detect_laughter(text, user_prompt=user_prompt)
            if res.should_laugh and res.laughter_pcm:
                laugh_pcm = res.laughter_pcm
                speech_text = res.cleaned_speech_text
                stripped_orig = text.strip().lower()
                if stripped_orig.endswith(("haha!", "haha.", "haha", "*laughs*", "*giggles*", "*chuckles*")) and not stripped_orig.startswith(("*laughs*", "*giggles*", "*chuckles*", "haha", "hehe")):
                    laugh_at_end = True
                position_label = "after punchline" if laugh_at_end else "before speech"
                print(f"[Zoe Laughter] Injecting authentic '{res.intensity}' laugh ({len(laugh_pcm)/48000:.2f}s) {position_label}.", flush=True)
        except Exception as e:
            print(f"[Zoe Laughter] Notice: {e}", flush=True)

    clean = _clean_text(speech_text)
    if clean and not laugh_pcm:
        clean = _apply_maple_backchannel(clean, user_prompt=user_prompt)
    speech_pcm = synthesize_local_pcm(clean, voice=voice) if clean else b""

    if laugh_pcm and speech_pcm:
        pause_pcm = b'\x00' * 5760  # 120ms natural breath pause (5760 bytes at 24kHz int16)
        if laugh_at_end:
            # Strip trailing silence from speech_pcm so the laugh follows the punchline naturally, then add full tail silence
            trimmed_speech = speech_pcm[:-28800] if len(speech_pcm) > 33600 else speech_pcm
            return trimmed_speech + pause_pcm + laugh_pcm + (b'\x00' * 33600)
        else:
            return laugh_pcm + pause_pcm + speech_pcm
    elif laugh_pcm:
        return laugh_pcm + (b'\x00' * 33600)
    return speech_pcm if speech_pcm else None


def synthesize_in_memory_wav(text: str, voice: str = "en-US-AriaNeural", user_prompt: str = "") -> bytes:
    """Returns valid in-memory WAV audio (24kHz Mono 16-bit) in Zoe's authentic voice (including laughter)."""
    speech_pcm = _prepare_speech_with_laughter(text, voice=voice, user_prompt=user_prompt)
    if not speech_pcm:
        return b""

    return pcm_to_wav(speech_pcm, 24000)

def _avtr_pcm_hosts() -> list[str]:
    """Candidate hosts for the AVTR-1 PCM socket.

    The brain runs in Docker (zoe-brain-core) while the streamer runs in
    avtr1-full; inside the brain container 127.0.0.1 is the brain itself, so
    the docker service name must be tried too. ``AVTR1_PCM_HOST`` overrides.
    """
    hosts: list[str] = []
    override = os.environ.get("AVTR1_PCM_HOST", "").strip()
    if override:
        hosts.append(override)
    hosts.extend(["127.0.0.1", "localhost", "avtr1-full"])
    return hosts


def send_webrtc_control_sync(command_bytes: bytes) -> bool:
    """Sends an instant control packet (e.g. b'__INTERRUPT__' or b'__SET_VIDEO_DELAY__:N') to AVTR-1 on TCP 7861."""
    import socket
    for host in _avtr_pcm_hosts():
        try:
            with socket.create_connection((host, 7861), timeout=0.35) as sock:
                sock.sendall(command_bytes)
            return True
        except Exception:
            pass
    return False


def interrupt_webrtc_speech() -> bool:
    """Immediately flushes AVTR-1 SpeechScheduler and WebRTC audio/video queues so Zoe stops talking mid-syllable."""
    ok = send_webrtc_control_sync(b"__INTERRUPT__")
    if ok:
        print("[WEBRTC] ⚡ Sent instant __INTERRUPT__ flush to AVTR-1 engine.", flush=True)
    return ok


def set_webrtc_video_delay(frames: int) -> bool:
    """Updates AVTR-1 WebRTC video delay buffer frames live (1 frame = 40ms at 25fps)."""
    frames = max(0, min(30, int(frames)))
    return send_webrtc_control_sync(f"__SET_VIDEO_DELAY__:{frames}".encode("utf-8"))


async def stream_to_webrtc(text: str, voice: str = "en-US-AriaNeural", user_prompt: str = "", cancel_check=None) -> float:
    """
    Synthesizes neural speech (and authentic laughter) on GPU and delivers to AVTR-1 Viseme Socket on Port 7861.
    Returns exact audio duration in seconds so the server can track speaking state accurately.
    """
    speech_pcm = _prepare_speech_with_laughter(text, voice=voice, user_prompt=user_prompt)
    if not speech_pcm:
        return 0.0
    if callable(cancel_check) and cancel_check():
        print("[WEBRTC] Cancelled in-flight TTS before delivery (user interrupted).", flush=True)
        return 0.0

    audio_duration = len(speech_pcm) / 48000.0

    # Force host audio playback only if explicitly requested via environment variable
    if os.environ.get("ZOE_PLAY_SYSTEM_AUDIO", "0") == "1" or os.environ.get("ZOE_FORCE_HOST_AUDIO", "0") == "1":
        play_to_host_system_audio(speech_pcm, 24000)

    # Connect directly to AVTR-1 Viseme Socket on Port 7861 for 3D avatar articulation
    writer = None
    connected = False
    for host in _avtr_pcm_hosts():
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, 7861),
                timeout=0.5
            )
            connected = True
            break
        except Exception:
            pass

    if not connected or writer is None:
        return audio_duration

    try:
        total_bytes = len(speech_pcm)
        writer.write(speech_pcm)
        await writer.drain()
        writer.close()
        await writer.wait_closed()
        print(f"[WEBRTC] Streamed {total_bytes} bytes ({audio_duration:.2f}s speech) to AVTR-1 engine.", flush=True)
    except Exception as e:
        print(f"[WEBRTC] Socket delivery notice: {e}", flush=True)
    return audio_duration

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python stream_to_webrtc.py <text> [voice]")
        sys.exit(1)
    text_arg = sys.argv[1]
    voice_arg = sys.argv[2] if len(sys.argv) > 2 else "margot_robbie"
    asyncio.run(stream_to_webrtc(text_arg, voice_arg))
