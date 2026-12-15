"""
Z.O.E Laughter Engine & Humor Controller
=========================================
Detects humor, user jokes, and self-amusement from text,
and supplies synchronized 24 kHz 16-bit PCM laughter audio to the AVTR-1 neural avatar.
"""

import os
import re
import io
import wave
import random
from typing import Optional, Tuple
from dataclasses import dataclass
import numpy as np

# Audio standard for AVTR-1: 24,000 Hz, 16-bit Linear PCM, Mono
SAMPLE_RATE = 24000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LAUGHTER_ASSETS_DIR = os.path.join(BASE_DIR, "assets", "laughter")
os.makedirs(LAUGHTER_ASSETS_DIR, exist_ok=True)


@dataclass
class LaughterResult:
    should_laugh: bool
    intensity: str          # 'chuckle', 'giggle', 'hearty'
    cleaned_speech_text: str
    vocal_laugh_prefix: str = ""
    laughter_pcm: Optional[bytes] = None


class LaughterEngine:
    """Manages humor detection and laughter audio delivery for Z.O.E & AVTR-1."""

    def __init__(self, assets_dir: str = LAUGHTER_ASSETS_DIR):
        self.assets_dir = assets_dir
        self._cached_audio: dict[str, list[bytes]] = {
            "chuckle": [],
            "giggle": [],
            "hearty": []
        }
        self.reload_assets()

    def reload_assets(self):
        """Scans assets/laughter for .wav files matching chuckle*, giggle*, laugh*, hearty*."""
        for category in ["chuckle", "giggle", "hearty"]:
            self._cached_audio[category] = []

        if not os.path.exists(self.assets_dir):
            return

        for fname in os.listdir(self.assets_dir):
            if not fname.lower().endswith(".wav"):
                continue

            fpath = os.path.join(self.assets_dir, fname)
            category = "chuckle"
            fl = fname.lower()
            if "giggle" in fl or "snicker" in fl:
                category = "giggle"
            elif "hearty" in fl or "laugh" in fl or "haha" in fl:
                category = "hearty"

            pcm = self._load_and_resample_wav(fpath)
            if pcm:
                self._cached_audio[category].append(pcm)

        total_loaded = sum(len(v) for v in self._cached_audio.values())
        print(f"[Zoe Laughter Engine] Loaded {total_loaded} custom laughter sample(s) from {self.assets_dir}")

    def _load_and_resample_wav(self, file_path: str) -> Optional[bytes]:
        """Loads a WAV file and converts it into 24 kHz 16-bit mono PCM."""
        try:
            with wave.open(file_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)

            # Convert to numpy array
            if sampwidth == 2:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 4:
                samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                return None

            # Handle multi-channel -> mono
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)

            # Resample to 24000 Hz if needed
            if rate != SAMPLE_RATE:
                from scipy import signal
                num_target_samples = int(round(len(samples) * float(SAMPLE_RATE) / float(rate)))
                samples = signal.resample(samples, num_target_samples)

            # Normalize peak to 0.85
            max_val = np.max(np.abs(samples)) if len(samples) > 0 else 0
            if max_val > 0.01:
                samples = (samples / max_val) * 0.85

            pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            return pcm16
        except Exception as e:
            print(f"[Zoe Laughter Engine] Notice loading {file_path}: {e}")
            return None

    def _generate_procedural_laugh(self, intensity: str) -> bytes:
        """
        Generates realistic, harmonic laughter acoustic bursts at 24 kHz.
        Used as immediate built-in fallback when custom WAV clips are not present.
        The rhythmic acoustic formants drive AVTR-1's mouth and jaw into natural open laughing shapes!
        """
        durations = {"chuckle": 0.8, "giggle": 1.2, "hearty": 1.8}
        duration = durations.get(intensity, 1.0)
        num_samples = int(SAMPLE_RATE * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)

        # Laugh burst rhythm (4 to 6 Hz chuckling pulses)
        burst_rate = 5.2 if intensity == "giggle" else (4.6 if intensity == "chuckle" else 4.0)
        envelope = np.maximum(0.0, np.sin(2 * np.pi * burst_rate * t)) ** 2.5

        # Decay envelope across the laugh duration
        fade = np.exp(-1.8 * t / duration)
        overall_env = envelope * fade

        # Pitch contour: base pitch + pitch bounce per burst
        base_f0 = 260.0 if intensity == "giggle" else 210.0  # Natural female pitch for Zoe
        pitch = base_f0 + 40.0 * np.sin(2 * np.pi * burst_rate * t) + 15.0 * np.sin(2 * np.pi * (burst_rate * 2) * t)

        # Modulated glottal excitation with formant synthesis (open mouth "ha-ha" / "he-he")
        phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
        glottal = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)

        # Add light turbulent aspiration noise (natural laughing breath)
        noise = np.random.normal(0, 0.08, num_samples)
        audio = (glottal * 0.75 + noise * 0.25) * overall_env

        # Normalization
        max_val = np.max(np.abs(audio)) if len(audio) > 0 else 0
        if max_val > 0.01:
            audio = (audio / max_val) * 0.75

        # Tail silence for smooth transition to speech
        tail = np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32)
        total = np.concatenate([audio, tail])

        return (np.clip(total, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

    def get_laughter_pcm(self, intensity: str = "chuckle") -> bytes:
        """Returns 24 kHz 16-bit mono PCM laughter audio."""
        candidates = self._cached_audio.get(intensity, [])
        if candidates:
            return random.choice(candidates)

        # Check other categories if requested is empty
        for cat in ["chuckle", "giggle", "hearty"]:
            if self._cached_audio.get(cat):
                return random.choice(self._cached_audio[cat])

        # Return procedural acoustic laugh if no files present
        return self._generate_procedural_laugh(intensity)

    def process_and_detect_laughter(self, text: str, user_prompt: str = "") -> LaughterResult:
        """
        Analyzes the generated response and user prompt to detect humor and laughter markers.
        Returns cleaned text (free of asterisks/tags) and the laughter PCM payload.
        """
        text_lower = text.lower()
        prompt_lower = user_prompt.lower() if user_prompt else ""

        should_laugh = False
        intensity = "chuckle"

        # 1. Explicit Marker Detection (from LLM / Transformer)
        laugh_markers = [
            r'\[\[LAUGH\]\]',
            r'\*laughs?\*',
            r'\[laughs?\]',
            r'\(laughs?\)',
            r'\*giggles?\*',
            r'\[giggles?\]',
            r'\*chuckles?\*',
            r'\[chuckles?\]',
            r'\*snickers?\*',
            r'\[snickers?\]',
            r'\*smiles?\*',
            r'\[smiles?\]'
        ]

        cleaned_text = text
        for pat in laugh_markers:
            if re.search(pat, cleaned_text, flags=re.IGNORECASE):
                should_laugh = True
                cleaned_text = re.sub(pat, '', cleaned_text, flags=re.IGNORECASE)

        # 1b. Bare emotion interjection detection (e.g. 'giggles,', 'giggle:', 'laughs!', 'giggles I told...')
        bare_emotion_match = re.search(r'^\s*(?:giggles?|laughs?|chuckles?|snickers?|smiles?|grins?)[,;:\.\s!]+', cleaned_text, flags=re.IGNORECASE)
        if bare_emotion_match:
            should_laugh = True
            cleaned_text = re.sub(r'^\s*(?:giggles?|laughs?|chuckles?|snickers?|smiles?|grins?)[,;:\.\s!]*', '', cleaned_text, flags=re.IGNORECASE)

        # Determine intensity from markers
        if any(w in text_lower for w in ["hearty", "bursts out", "cracks up", "hilarious", "rofl", "wonkey", "outstanding in his field"]):
            intensity = "hearty"
        elif any(w in text_lower for w in ["giggle", "snicker", "teasing", "mischievous", "knock knock", "wonky"]):
            intensity = "giggle"

        # 2. Onomatopoeic text laughter detection ("haha", "hehe", "lol", "lmao", "rofl")
        if re.search(r'\b(ha\s*){2,}\b|\b(he\s*){2,}\b|\b(lol|lmao|rofl)\b', text_lower):
            should_laugh = True
            if "giggle" not in intensity and "hearty" not in intensity:
                intensity = "chuckle"

        # 3. User Joke / Laughter Prompt Detection
        user_joke_triggers = [
            "joke", "make me laugh", "can you laugh", "laugh for me", "do a laugh",
            "hear you laugh", "let me hear you laugh", "give me a laugh", "laugh!",
            "say something funny", "something funny", "funny story", "cheer me up",
            "knock knock", "why did the", "what do you call", "pun intended",
            "heard this one", "giggle", "chuckle", "haha", "hehe", "lol", "lmao"
        ]
        if any(trig in prompt_lower for trig in user_joke_triggers) or prompt_lower.strip() in {"laugh", "giggle", "chuckle"}:
            should_laugh = True
            if any(w in prompt_lower for w in ["knock knock", "giggle"]):
                intensity = "giggle"
            elif any(w in prompt_lower for w in ["hearty", "big laugh", "hard", "hilarious", "donkey", "wonkey", "bear", "chicken"]):
                intensity = "hearty"
            else:
                intensity = "chuckle"

        # 4. Self-Amusement / Banter / Joke Delivery Detection in Zoe's Response
        if any(phrase in text_lower for phrase in [
            "i've got one for you", "here's a joke", "here is a joke", "here's a funny",
            "walked into a", "why did the", "what do you call a", "knock, knock",
            "no, i am definitely not drunk", "glitch in the neural rendering",
            "that was a good one", "you're funny", "i find that amusing",
            "cracks me up", "fair point", "you got me there", "is it a wonkey", "a wonkey"
        ]):
            should_laugh = True
            if intensity not in ("giggle", "hearty"):
                intensity = "chuckle"

        # 5. Strict speech scrub: NEVER let Kokoro say "HAHA", "LOL", "HEHE", "GIGGLES", "LAUGHS", "CHUCKLES"
        # The authentic human laughter audio sample plays through WebRTC / TTS instead!
        cleaned_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned_text)
        cleaned_text = re.sub(r'\*[a-zA-Z\s]{2,28}\*', '', cleaned_text)
        cleaned_text = cleaned_text.replace('*', '')
        cleaned_text = re.sub(r'\[.*?\]', '', cleaned_text)
        cleaned_text = re.sub(r'\(laughs?\)|\(giggles?\)|\(chuckles?\)', '', cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r'^\s*(?:giggles?|laughs?|chuckles?|snickers?|smiles?|grins?|sighs?)[,;:\.\s!]*', '', cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r'\b(a*ha\s*){2,}\b|\b(he\s*){2,}\b', '', cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r'\b(a*haha+|hehe+|tee-?hee|lol|lmao|rofl)\b', '', cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r'\s*\b(?:giggles?|laughs?|chuckles?|snickers?)\b\s*', ' ', cleaned_text, flags=re.IGNORECASE)
        cleaned_text = re.sub(r'^[,\.!\?;:\-\s]+', '', cleaned_text)
        cleaned_text = re.sub(r'\s+([,;:\-\.\?!])', r'\1', cleaned_text)
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        if cleaned_text and cleaned_text[0].islower():
            cleaned_text = cleaned_text[0].upper() + cleaned_text[1:]

        vocal_prefix = ""
        pcm_data = None
        if should_laugh:
            # Natural adult female laugh vocalizations in Zoe's voice
            vocal_options = {
                "chuckle": ["Ah-ha-ha... ", "Mmh-ha-ha... ", "Heh-heh... "],
                "giggle": ["Hehe... ", "Heh-heh-heh... "],
                "hearty": ["Ha-ha-ha! ", "Oh haha, ha-ha! ", "Ah-ha-ha-ha! "]
            }
            vocal_prefix = random.choice(vocal_options.get(intensity, ["Ah-ha-ha... "]))
            pcm_data = self.get_laughter_pcm(intensity)

        return LaughterResult(
            should_laugh=should_laugh,
            intensity=intensity,
            cleaned_speech_text=cleaned_text,
            vocal_laugh_prefix=vocal_prefix,
            laughter_pcm=pcm_data
        )


# Singleton instance
_laughter_engine: Optional[LaughterEngine] = None

def get_laughter_engine() -> LaughterEngine:
    global _laughter_engine
    if _laughter_engine is None:
        _laughter_engine = LaughterEngine()
    return _laughter_engine
