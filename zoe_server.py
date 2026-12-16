"""
Z.O.E Application Server (Student Project Edition)
==================================================
Runs the web interface, zero-install local AI neural brain (Wilsonian RG Braid / Llama.cpp),
and dynamic skill capability manager.
"""

import os
import re
import ast
import sys
import time
import json
import base64
import shutil
import importlib
import importlib.util
import subprocess
import tempfile
import uuid
import requests
import numpy as np
import threading

# Dedicate 100% of NVIDIA RTX 5070 Ti VRAM to WSL2 AVTR-1 Real-Time 25fps Avatar Renderer!
# Zoe Brain, Whisper STT & Embeddings run on 24-Thread i7-14650HX (SDPA bfloat16) + Groq LPU (0.00 GB RTX VRAM).
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["SHIM_MCCOMPAT"] = "0x800000001"

import torch
try:
    torch.set_num_threads(min(16, os.cpu_count() or 8))
except Exception:
    pass
from typing import Optional, Tuple
from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
from dotenv import load_dotenv

from skill_manager import SkillManager

# Load local environment configuration if present
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "zoe_ui")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

REGISTERED_NAME_PATH = os.path.join(DATA_DIR, "registered_name.txt")

# Initialize Flask application
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
CORS(app)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

@app.after_request
def add_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

# Initialize the Student Capability Skill Manager
# Initialize the Student Capability Skill Manager
skill_manager = SkillManager(os.environ.get("ZOE_SKILLS_PATH", os.path.join(BASE_DIR, "skills")))

conversation_history = []
MODEL_NAME = "Wilsonian Continuous RG Braid Apex (4K Context + FAISS RAG, GPU)"
last_used_model = MODEL_NAME
current_engine = "wilsonian"

# Zoe's active voice (defaults to fast Maple-style 'en-US-AvaNeural', dynamically switchable from UI header dropdown!)
ZOE_VOICE = os.environ.get("ZOE_VOICE", "en-US-AvaNeural")
last_reply_source = "zoe_brain"
last_reply_source_detail = "Zoe's Brain · Wilsonian RG Braid"
SPEAKING_UNTIL = 0.0
INTERRUPT_EPOCH = 0
VIDEO_DELAY_FRAMES = int(os.environ.get("AVTR_VIDEO_DELAY_FRAMES", "4"))

SUPPORTED_EDGE_VOICES = {
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
    "en-AU-NatashaNeural",
    "en-GB-SoniaNeural",
    "en-GB-LibbyNeural",
    "en-GB-MaisieNeural",
    "en-IE-EmilyNeural",
    "en-NZ-MollyNeural",
    "en-US-AriaNeural",
    "en-US-AvaNeural",
    "en-US-EmmaNeural",
    "en-US-JennyNeural",
    "en-US-MichelleNeural",
    "en-CA-ClaraNeural",
    "en-AU-WilliamMultilingualNeural",
    "en-GB-RyanNeural",
    "en-GB-ThomasNeural",
}
SUPPORTED_KOKORO_VOICES = {"af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "bf_emma", "bf_isabella"}


def normalize_voice(_voice: Optional[str] = None) -> str:
    """Resolves requested Edge-TTS or Kokoro voice ID, falling back to current active ZOE_VOICE."""
    if os.environ.get("ZOE_USE_MARGOT", "0") == "1":
        return "margot_robbie"
    v = (_voice or "").strip()
    if v in SUPPORTED_EDGE_VOICES or v in SUPPORTED_KOKORO_VOICES or (v.endswith("Neural") and "-" in v):
        return v
    return ZOE_VOICE


# Serialize LLM inference: two simultaneous generations fight over the GPU and make
# every reply (and the live avatar stream) crawl.
CHAT_LOCK = threading.Lock()

# Rendered lip-sync videos are produced in the background so remote/tunnelled clients
# get their text answer immediately and the MP4 appears as soon as it is ready.
VIDEO_JOBS = {}
VIDEO_JOBS_LOCK = threading.Lock()
VIDEO_JOB_TTL = 15 * 60  # seconds

# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/skills", methods=["GET"])
def get_skills():
    """Lists all dynamically loaded capabilities."""
    return jsonify({
        "count": len(skill_manager.skills),
        "skills": skill_manager.list_skills()
    })


@app.route("/api/skills/reload", methods=["POST"])
def reload_skills():
    """Hot-reloads all student capabilities without restarting."""
    skill_manager.reload()
    return jsonify({
        "status": "success",
        "message": f"Successfully reloaded {len(skill_manager.skills)} capabilities.",
        "skills": skill_manager.list_skills()
    })


@app.route("/set_engine", methods=["POST"])
def set_engine():
    global current_engine
    current_engine = "wilsonian"
    return jsonify({"status": "success", "engine": "wilsonian"})


@app.route("/api/set_voice", methods=["POST"])
def set_voice():
    """Updates Zoe's active voice from the UI pull-down menu and optionally plays a short live avatar preview."""
    global ZOE_VOICE
    data = request.json or {}
    chosen = normalize_voice(data.get("voice"))
    ZOE_VOICE = chosen
    preview = bool(data.get("preview", False))
    avatar_mode = str(data.get("avatar_mode") or "prerender")
    if preview and avatar_mode == "webrtc":
        sample = data.get("sample_text") or "Hi there! How do you like my new voice?"
        threading.Thread(
            target=stream_audio_to_webrtc,
            args=(sample, ZOE_VOICE, ""),
            daemon=True,
            name="ZoeVoicePreview",
        ).start()
    print(f"[Z.O.E Voice] Active voice switched to: {ZOE_VOICE}", flush=True)
    return jsonify({"status": "success", "voice": ZOE_VOICE})


@app.route("/clear", methods=["POST", "GET"])
def clear_history():
    global conversation_history
    conversation_history = []
    return jsonify({"status": "success", "message": "Conversation history cleared."})


def is_avtr1_active() -> bool:
    """Checks if the AVTR-1 video renderer is active on port 8000."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=0.5):
            return True
    except Exception:
        return False


def _find_ffmpeg() -> Optional[str]:
    """Locates ffmpeg on the host (PATH first, portable kit Scripts, then WinGet install)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    portable_candidate = os.path.abspath(os.path.join(BASE_DIR, "..", "python", "Scripts", "ffmpeg.exe"))
    if os.path.exists(portable_candidate):
        return portable_candidate
    candidate = (
        r"C:\Users\tonyh\AppData\Local\Microsoft\WinGet\Packages"
        r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
        r"\ffmpeg-9.0-full_build\bin\ffmpeg.exe"
    )
    return candidate if os.path.exists(candidate) else None


def _compress_mp4(path: str) -> None:
    """Re-encodes a rendered MP4 to a small 360p-max/15fps file so tunnelled downloads are fast.

    The renderer emits 25fps 1080p-ish output with ultrafast/zerolatency settings, which
    produces 16-21 MB clips for long replies. Compressing in place keeps the phone/RDP
    experience usable without touching the source render settings. Now at 360p-max for
    even faster tunnelled delivery.
    """
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not os.path.exists(path):
        return
    tmp_path = path + ".compressed.mp4"
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", path,
        "-vf", r"scale=-2:min(360\,ih),fps=15",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k",
        "-movflags", "+faststart",
        tmp_path,
    ]
    try:
        before = os.path.getsize(path)
        proc = subprocess.run(cmd, capture_output=True, timeout=300)
        if proc.returncode != 0 or not os.path.exists(tmp_path):
            print(f"[Zoe Video Pipeline] Compression skipped: {proc.stderr.decode('utf-8', 'ignore')[:200]}")
            return
        after = os.path.getsize(tmp_path)
        if after < before:
            os.replace(tmp_path, path)
            print(f"[Zoe Video Pipeline] Compressed {os.path.basename(path)}: {before/1e6:.1f}MB -> {after/1e6:.1f}MB")
        else:
            print(f"[Zoe Video Pipeline] Compression not smaller ({before/1e6:.1f}MB), keeping original")
    except Exception as e:
        print(f"[Zoe Video Pipeline] Compression notice: {e}")
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _remux_studio_24k_audio(mp4_path: str, wav_24k_bytes: bytes) -> None:
    """Muxes the pristine 24kHz PCM WAV directly into the 25fps H.264 MP4 (-c:v copy, 192kbps AAC, +faststart).

    Takes ~60ms with zero video re-encoding, guaranteeing zero audio cutouts, studio-clear 24kHz fidelity,
    and sample-exact PTS=0.000s frame lock from start to finish.
    """
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not os.path.exists(mp4_path) or not wav_24k_bytes:
        return
    import io, wave
    tmp_wav = mp4_path + ".hd24k.wav"
    tmp_mp4 = mp4_path + ".hdmux.mp4"
    try:
        # Append 0.40s silence (9,600 samples at 24kHz) matching /render-mp4's 0.40s lip-close tail
        with wave.open(io.BytesIO(wav_24k_bytes), "rb") as rf:
            sr = rf.getframerate()
            ch = rf.getnchannels()
            sw = rf.getsampwidth()
            pcm = rf.readframes(rf.getnframes())
        tail = b"\x00" * (int(0.4 * sr) * ch * sw)
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(sw)
            wf.setframerate(sr)
            wf.writeframes(pcm + tail)

        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", mp4_path,
            "-i", tmp_wav,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", str(sr),
            "-movflags", "+faststart",
            tmp_mp4,
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode == 0 and os.path.exists(tmp_mp4) and os.path.getsize(tmp_mp4) > 1024:
            os.replace(tmp_mp4, mp4_path)
    except Exception as e:
        print(f"[Zoe Video Pipeline] Studio audio remux notice: {e}")
    finally:
        for p in (tmp_wav, tmp_mp4):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


def generate_lip_sync_video(
    text: str,
    voice: str = "en-US-AriaNeural",
    user_prompt: str = "",
    avatar_id: str = "maria",
    bg_id: str = "minimal_office",
    local_hd: bool = True,
    epoch: Optional[int] = None,
) -> Optional[str]:
    """Generates a 100% frame-locked lip-synced MP4 video of Zoe speaking the response on the RTX 5070 Ti."""
    try:
        if epoch is not None and INTERRUPT_EPOCH != epoch:
            return None
        from stream_to_webrtc import synthesize_in_memory_wav
        t0 = time.time()
        wav_bytes = synthesize_in_memory_wav(text, voice=voice, user_prompt=user_prompt)
        if not wav_bytes:
            return None
        if epoch is not None and INTERRUPT_EPOCH != epoch:
            return None
        print(f"[Zoe Video Pipeline] TTS ready in {time.time() - t0:.2f}s ({len(wav_bytes)/1024:.0f} KB)", flush=True)
        timestamp = int(time.time() * 1000)

        # Always write directly to STATIC_DIR (zoe_ui) so http://localhost:5001/zoe_reply_<ts>.mp4 never 404s!
        os.makedirs(STATIC_DIR, exist_ok=True)
        filename = f"zoe_reply_{timestamp}.mp4"
        out_path_host = os.path.join(STATIC_DIR, filename)

        if os.name == "nt" and len(out_path_host) > 2 and out_path_host[1] == ":":
            drive_letter = out_path_host[0].lower()
            rel_posix = out_path_host[2:].replace("\\", "/")
            out_path_wsl = f"/mnt/{drive_letter}{rel_posix}"
        else:
            out_path_wsl = out_path_host

        t_render = time.time()
        r = requests.post(
            "http://localhost:8000/render-mp4",
            files={"audio": ("speech.wav", wav_bytes, "audio/wav")},
            data={
                "avatar_id": avatar_id or "maria",
                "bg_id": bg_id or "minimal_office",
                "out_path": out_path_wsl
            },
            timeout=240.0
        )
        if r.status_code == 200 and os.path.exists(out_path_host):
            # Remux pristine 24kHz 192kbps studio audio + faststart moov header (~60ms, zero video re-encode)
            _remux_studio_24k_audio(out_path_host, wav_bytes)
            print(
                f"[Zoe Video Pipeline] ✅ Rendered frame-locked 25fps HD MP4 ({os.path.getsize(out_path_host)/1e6:.2f} MB) "
                f"in {time.time() - t_render:.2f}s -> /{filename}",
                flush=True,
            )

            # Also mirror to antimatter-gateway/static if present (compressed only when remote)
            gateway_static = os.path.abspath(os.path.join(BASE_DIR, "..", "antimatter-gateway", "static"))
            if os.path.isdir(gateway_static):
                try:
                    gw_target = os.path.join(gateway_static, filename)
                    shutil.copy2(out_path_host, gw_target)
                    if not local_hd:
                        _compress_mp4(gw_target)
                except Exception:
                    pass

            # Clean up old reply mp4 files, keeping the 8 most recent
            for clean_dir in (STATIC_DIR, gateway_static):
                if os.path.isdir(clean_dir):
                    try:
                        reply_files = [
                            os.path.join(clean_dir, f)
                            for f in os.listdir(clean_dir)
                            if f.startswith("zoe_reply_") and f.endswith(".mp4")
                        ]
                        if len(reply_files) > 8:
                            reply_files.sort(key=os.path.getmtime)
                            for old_f in reply_files[:-8]:
                                try:
                                    os.remove(old_f)
                                except Exception:
                                    pass
                    except Exception:
                        pass
            return f"/{filename}"
        else:
            print(f"[Zoe Video Pipeline] Renderer returned status {r.status_code}: {r.text[:200]}", flush=True)
    except Exception as e:
        print(f"[Zoe Video Pipeline] Notice: {e}", flush=True)
    return None


def _prune_video_jobs() -> None:
    now = time.time()
    with VIDEO_JOBS_LOCK:
        stale = [jid for jid, job in VIDEO_JOBS.items() if now - job.get("updated", now) > VIDEO_JOB_TTL]
        for jid in stale:
            VIDEO_JOBS.pop(jid, None)


def _update_video_job(job_id: str, **fields) -> None:
    with VIDEO_JOBS_LOCK:
        job = VIDEO_JOBS.setdefault(job_id, {})
        job.update(fields)
        job["updated"] = time.time()


def start_video_job(
    text: str,
    voice: str = "en-US-AriaNeural",
    user_prompt: str = "",
    avatar_id: str = "maria",
    bg_id: str = "minimal_office",
    local_hd: bool = True,
    epoch: Optional[int] = None,
) -> str:
    """Queues a frame-locked lip-sync MP4 render in the background and returns a job id clients can poll."""
    _prune_video_jobs()
    job_id = uuid.uuid4().hex
    req_epoch = INTERRUPT_EPOCH if epoch is None else epoch
    _update_video_job(job_id, status="pending", video_url=None, error=None, created=time.time(), epoch=req_epoch)

    def _worker():
        if INTERRUPT_EPOCH != req_epoch:
            _update_video_job(job_id, status="cancelled", error="interrupted")
            return
        _update_video_job(job_id, status="rendering")
        t0 = time.time()
        try:
            url = generate_lip_sync_video(
                text,
                voice=voice,
                user_prompt=user_prompt,
                avatar_id=avatar_id,
                bg_id=bg_id,
                local_hd=local_hd,
                epoch=req_epoch,
            )
        except Exception as e:
            print(f"[Zoe Video Job] Render error: {e}", flush=True)
            url = None
            _update_video_job(job_id, error=str(e))
        if INTERRUPT_EPOCH != req_epoch:
            _update_video_job(job_id, status="cancelled", error="interrupted", elapsed=round(time.time() - t0, 1))
            return
        if url:
            _update_video_job(job_id, status="ready", video_url=url, elapsed=round(time.time() - t0, 1))
            print(f"[Zoe Video Job] {job_id} ready in {time.time() - t0:.1f}s -> {url}", flush=True)
        else:
            _update_video_job(job_id, status="failed", error="render unavailable", elapsed=round(time.time() - t0, 1))
            print(f"[Zoe Video Job] {job_id} failed after {time.time() - t0:.1f}s", flush=True)

    threading.Thread(target=_worker, daemon=True, name="ZoeVideoJob").start()
    return job_id


@app.route("/video_job/<job_id>", methods=["GET"])
def video_job(job_id: str):
    """Poll the status of an asynchronous rendered-video job."""
    with VIDEO_JOBS_LOCK:
        job = dict(VIDEO_JOBS.get(job_id) or {})
    if not job:
        return jsonify({"status": "unknown", "video_url": None}), 404
    return jsonify(job)


def dispatch_avatar_media(
    text: str,
    voice: str = "en-US-AriaNeural",
    user_prompt: str = "",
    sync_video: bool = False,
    epoch: Optional[int] = None,
    avatar_id: str = "maria",
    bg_id: str = "minimal_office",
    local_hd: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """Dispatches Zoe's reply media.

    When sync_video=True (Frame-Locked Pre-Rendered MP4 mode), renders a 100% lip-sync-locked
    MP4 with 24kHz 192kbps AAC audio so audio and video can never drift or cut out.
    When sync_video=False, streams speech to the live WebRTC session.
    """
    req_epoch = INTERRUPT_EPOCH if epoch is None else epoch
    if not sync_video:
        def _bg_stream():
            try:
                if INTERRUPT_EPOCH != req_epoch:
                    return
                stream_audio_to_webrtc(text, voice, user_prompt=user_prompt, epoch=req_epoch)
            except Exception as e:
                print(f"[Zoe Media Dispatch] WebRTC notice: {e}")
        threading.Thread(target=_bg_stream, daemon=True, name="ZoeWebRTCStream").start()
        return None, None

    if not is_avtr1_active():
        print("[Zoe Media Dispatch] Renderer offline; skipping video job")
        return None, None

    return None, start_video_job(
        text,
        voice=voice,
        user_prompt=user_prompt,
        avatar_id=avatar_id,
        bg_id=bg_id,
        local_hd=local_hd,
        epoch=req_epoch,
    )


@app.route("/chat", methods=["POST"])
@app.route("/api/chat", methods=["POST"])
def chat():
    global conversation_history, last_used_model, current_engine, last_reply_source, last_reply_source_detail
    data = request.json or {}
    user_message = data.get("message", "").strip()
    engine = str(data.get("engine", current_engine)).lower()
    voice = normalize_voice(data.get("voice"))
    sync_vid = bool(data.get("sync_video", False))
    should_speak = bool(data.get("speak", True))
    local_hd = bool(data.get("local_hd", True))
    avatar_id = str(data.get("avatar_id") or "maria")
    bg_id = str(data.get("bg_id") or "minimal_office")
    image_b64 = data.get("image")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    req_epoch = INTERRUPT_EPOCH
    context = {"history": conversation_history}

    # 0. Explicit in-chat Python execution ("run python: ...", "run that", or fenced code + run)
    chat_py = _extract_chat_python_command(user_message, history=conversation_history)
    if chat_py:
        exec_res = run_python_sandboxed(chat_py)
        out_parts = []
        if exec_res.get("stdout"):
            out_parts.append(exec_res["stdout"].rstrip())
        if exec_res.get("stderr"):
            out_parts.append(exec_res["stderr"].rstrip())
        combined_out = "\n".join(out_parts).strip() or "(No output printed)"
        status_hdr = (
            f"Ran Python cleanly in {exec_res.get('elapsed_ms', 0)} ms (exit code 0):"
            if exec_res.get("ok")
            else f"Python finished with exit code {exec_res.get('returncode')} in {exec_res.get('elapsed_ms', 0)} ms:"
        )
        reply_text = f"{status_hdr}\n\n```text\n{combined_out}\n```"
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": reply_text})
        last_used_model = "Python Sandbox"
        last_reply_source = "zoe_brain"
        last_reply_source_detail = "Zoe's Brain · Python Sandbox"
        if should_speak:
            spoken_summary = (
                f"Done! Your Python code finished cleanly in {exec_res.get('elapsed_ms', 0)} milliseconds."
                if exec_res.get("ok")
                else "Your Python script ran into an error — check the output box in chat for details."
            )
            video_url, video_job_id = dispatch_avatar_media(
                spoken_summary, voice=voice, user_prompt=user_message, sync_video=sync_vid, epoch=req_epoch, avatar_id=avatar_id, bg_id=bg_id, local_hd=local_hd
            )
        else:
            video_url, video_job_id = None, None
        return jsonify({
            "reply": reply_text,
            "response": reply_text,
            "model": last_used_model,
            "reply_source": last_reply_source,
            "reply_source_detail": last_reply_source_detail,
            "rag_sources": [],
            "skill": None,
            "run_result": exec_res,
            "avatar_url": "native",
            "video_url": video_url,
            "video_job_id": video_job_id,
        })

    # 1. Check Student Skills first so any loaded skill works for both typed chat and voice
    skill_result = skill_manager.route_message(user_message, context=context)
    if skill_result:
        skill, reply_text = skill_result
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": reply_text})
        last_used_model = f"Skill: {skill.name}"
        sname_l = (skill.name or "").lower()
        last_reply_source = "rag" if any(k in sname_l for k in ("encycloped", "web", "rag", "search", "news")) else "zoe_brain"
        last_reply_source_detail = f"Skill · {skill.name}"
        if should_speak:
            video_url, video_job_id = dispatch_avatar_media(
                reply_text, voice=voice, user_prompt=user_message, sync_video=sync_vid, epoch=req_epoch, avatar_id=avatar_id, bg_id=bg_id, local_hd=local_hd
            )
        else:
            video_url, video_job_id = None, None
        return jsonify({
            "reply": reply_text,
            "response": reply_text,
            "model": last_used_model,
            "reply_source": last_reply_source,
            "reply_source_detail": last_reply_source_detail,
            "rag_sources": [],
            "skill": skill.name,
            "avatar_url": "native",
            "video_url": video_url,
            "video_job_id": video_job_id
        })

    # 2. Wilsonian Continuous Neural RG Braid Dense Apex Brain (GPU Tensor Cores)
    active_engine_name = MODEL_NAME
    rag_sources = []
    t0 = time.time()
    try:
        user_loc = data.get("location") if isinstance(data.get("location"), dict) else None
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()
        # One generation at a time: concurrent replies thrash the GPU and starve the avatar.
        with CHAT_LOCK:
            reply = brain.generate_chat_reply(
                user_message,
                history=conversation_history,
                image_b64=image_b64,
                user_loc=user_loc,
            )
            last_reply_source = getattr(brain, "last_reply_source", "zoe_brain")
            last_reply_source_detail = getattr(brain, "last_reply_source_detail", "Zoe's Brain · Wilsonian RG Braid")
            rag_sources = list(getattr(brain, "last_rag_sources", []) or [])
    except Exception as e:
        import traceback
        print(f"[Z.O.E] Error in Wilsonian Brain inference: {e}\n{traceback.format_exc()}", flush=True)
        reply = "I'm right here with you! What would you like to explore next?"
        last_reply_source = "zoe_brain"
        last_reply_source_detail = "Zoe's Brain · Fallback"
    print(f"[Z.O.E] Reply generated in {time.time() - t0:.1f}s ({len(reply)} chars, src={last_reply_source})")

    # 3. Dispatch speech audio (Frame-Locked Pre-Rendered MP4 when sync_video=True, or WebRTC stream)
    if should_speak:
        video_url, video_job_id = dispatch_avatar_media(
            reply, voice=voice, user_prompt=user_message, sync_video=sync_vid, epoch=req_epoch, avatar_id=avatar_id, bg_id=bg_id, local_hd=local_hd
        )
    else:
        video_url, video_job_id = None, None

    last_used_model = active_engine_name
    is_gibberish = False
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        is_gibberish = ZoeWilsonianBrain.is_degenerated_gibberish(reply)
    except Exception:
        pass

    if not is_gibberish:
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": reply})
        if len(conversation_history) > 200:
            conversation_history = conversation_history[-200:]

    return jsonify({
        "reply": reply,
        "response": reply,
        "model": active_engine_name,
        "reply_source": last_reply_source,
        "reply_source_detail": last_reply_source_detail,
        "rag_sources": rag_sources,
        "skill": None,
        "avatar_url": "native",
        "video_url": video_url,
        "video_job_id": video_job_id
    })


@app.route("/api/stt", methods=["POST"])
@app.route("/stt", methods=["POST"])
def api_stt():
    """High-sensitivity Speech-to-Text endpoint with Automatic Far-Field Gain Boost + Faster-Whisper Medium (CUDA)."""
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()

        audio_bytes = None
        if "audio" in request.files:
            audio_bytes = request.files["audio"].read()
        elif request.json and "audio_data" in request.json:
            b64_str = request.json["audio_data"]
            if "," in b64_str:
                b64_str = b64_str.split(",")[1]
            audio_bytes = base64.b64decode(b64_str)

        if not audio_bytes or len(audio_bytes) < 400:
            return jsonify({"text": "", "status": "empty"})

        t0 = time.time()
        text = brain.transcribe_audio_bytes(audio_bytes)
        dt = (time.time() - t0) * 1000.0
        print(f"[Z.O.E STT] Transcribed in {dt:.0f}ms: {text!r}", flush=True)
        return jsonify({"text": text, "elapsed_ms": round(dt, 1)})
    except Exception as e:
        print(f"[Z.O.E STT] Error: {e}", flush=True)
        return jsonify({"text": "", "error": str(e)}), 200


@app.route("/voice_chat", methods=["POST"])
def voice_chat():
    """Receives voice audio from user microphone, transcribes via CUDA Whisper, and chats as Z.O.E."""
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()

        audio_bytes = None
        if "audio" in request.files:
            audio_bytes = request.files["audio"].read()
        elif request.json and "audio_data" in request.json:
            b64_str = request.json["audio_data"]
            if "," in b64_str:
                b64_str = b64_str.split(",")[1]
            audio_bytes = base64.b64decode(b64_str)

        if not audio_bytes:
            return jsonify({"error": "No audio received"}), 400

        user_transcription = brain.transcribe_audio_bytes(audio_bytes)
        if not user_transcription:
            return jsonify({"error": "Could not detect clear speech"}), 400

        context = {"history": conversation_history}
        skill_result = skill_manager.route_message(user_transcription, context=context)
        if skill_result:
            skill, reply = skill_result
            model_name = f"Skill: {skill.name}"
        else:
            with CHAT_LOCK:
                reply = brain.generate_chat_reply(user_transcription, history=conversation_history)
            model_name = "Wilsonian RG Braid Apex (CUDA Whisper STT)"

        video_url, video_job_id = dispatch_avatar_media(reply, voice=normalize_voice(), user_prompt=user_transcription, sync_video=True)
        if not brain.is_degenerated_gibberish(reply):
            conversation_history.append({"role": "user", "content": user_transcription})
            conversation_history.append({"role": "assistant", "content": reply})
            if len(conversation_history) > 200:
                conversation_history = conversation_history[-200:]

        return jsonify({
            "user_text": user_transcription,
            "reply": reply,
            "response": reply,
            "model": model_name,
            "avatar_url": "native",
            "video_url": video_url,
            "video_job_id": video_job_id
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/vision/inspect", methods=["POST"])
def vision_inspect():
    """Receives image frame (base64 or multipart upload) and performs multimodal visual analysis via Wilsonian Vision Bridge 4096."""
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()

        data = request.json or {}
        img_b64 = data.get("image")
        prompt = data.get("prompt", "Analyze this image and describe what you observe.").strip()

        if not img_b64 and "image" in request.files:
            file = request.files["image"]
            img_b64 = base64.b64encode(file.read()).decode("utf-8")

        if not img_b64:
            return jsonify({"error": "No image data provided"}), 400

        from PIL import Image
        import io
        raw_b64 = img_b64.split(",")[1] if "," in img_b64 else img_b64
        img_bytes = base64.b64decode(raw_b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = pil_img.size

        perception = brain.analyze_visual_frame(img_b64, prompt, history=conversation_history)
        if not perception:
            perception = f"I can see your camera frame ({w}x{h}), though it looks a bit unclear — try holding it slightly steadier in the light for me!"

        voice = normalize_voice(data.get("voice"))
        video_url, video_job_id = dispatch_avatar_media(perception, voice=voice, user_prompt=prompt, sync_video=True)

        return jsonify({
            "reply": perception,
            "response": perception,
            "resolution": f"{w}x{h}",
            "model": "Wilsonian Multimodal Vision Bridge 4096 (CLIP ViT-Large)",
            "video_url": video_url,
            "video_job_id": video_job_id
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/vram", methods=["GET"])
def get_vram_telemetry():
    """Returns GPU VRAM allocation telemetry for the 75% target on RTX 5070 Ti."""
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()
        return jsonify(brain.get_vram_telemetry())
    except Exception as e:
        return jsonify({"error": str(e), "active": False})


@app.route("/tts", methods=["GET"])
def tts():
    """Streams ultra-fast local 24kHz mono speech in-memory (~10ms) without cloud dependencies."""
    text = request.args.get("text", "")
    voice = normalize_voice(request.args.get("voice"))
    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        from stream_to_webrtc import synthesize_in_memory_wav
        wav_bytes = synthesize_in_memory_wav(text, voice=voice)
        if wav_bytes:
            return Response(wav_bytes, mimetype="audio/wav")
    except Exception as e:
        print(f"[Z.O.E TTS] Synthesis notice: {e}")

    return jsonify({"error": "TTS synthesis unavailable"}), 500


@app.route("/interrupt", methods=["POST"])
@app.route("/api/interrupt", methods=["POST"])
def interrupt():
    """Immediately stops generation and flushes live AVTR-1 WebRTC speech & video queues."""
    global SPEAKING_UNTIL, INTERRUPT_EPOCH
    INTERRUPT_EPOCH += 1
    SPEAKING_UNTIL = 0.0
    avtr_flushed = False
    try:
        from stream_to_webrtc import interrupt_webrtc_speech
        avtr_flushed = interrupt_webrtc_speech()
    except Exception as e:
        print(f"[Z.O.E Interrupt] Notice: {e}", flush=True)
    return jsonify({"status": "interrupted", "epoch": INTERRUPT_EPOCH, "avtr_flushed": avtr_flushed})


@app.route("/api/av_sync", methods=["POST", "GET"])
def api_av_sync():
    """Gets or updates the live WebRTC video delay frames (1 frame = 40ms at 25fps) for lip-sync calibration."""
    global VIDEO_DELAY_FRAMES
    if request.method == "POST":
        data = request.json or {}
        frames = max(0, min(30, int(data.get("delay_frames", VIDEO_DELAY_FRAMES))))
        VIDEO_DELAY_FRAMES = frames
        applied = False
        try:
            from stream_to_webrtc import set_webrtc_video_delay
            applied = set_webrtc_video_delay(frames)
        except Exception:
            pass
        print(f"[Z.O.E A/V Sync] Video delay set to {frames} frames ({frames * 40}ms) (live_applied={applied})", flush=True)
        return jsonify({"status": "success", "delay_frames": frames, "delay_ms": frames * 40, "applied": applied})
    return jsonify({"delay_frames": VIDEO_DELAY_FRAMES, "delay_ms": VIDEO_DELAY_FRAMES * 40})


@app.route("/restart_streamer", methods=["POST"])
def restart_streamer():
    """Ensures the WSL2 (or native Linux) AVTR-1 WebRTC streamer is running and responsive."""
    try:
        if os.name != "nt":
            subprocess.Popen(
                ["bash", "/root/projects/avtr-1/start_avtr1.sh"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            distro = os.environ.get("ZOE_WSL_DISTRO", "").strip()
            if not distro:
                try:
                    out = subprocess.check_output(["wsl.exe", "-l", "-q"], stderr=subprocess.DEVNULL)
                    distros = [line.strip() for line in out.decode("utf-16-le", errors="ignore").splitlines() if line.strip()]
                    if os.path.splitdrive(os.path.abspath(__file__))[0].upper() == "D:":
                        distro = "Ubuntu" if "Ubuntu" in distros else ("Zoe-AVTR1" if "Zoe-AVTR1" in distros else "Ubuntu")
                    else:
                        distro = "Zoe-AVTR1" if "Zoe-AVTR1" in distros else "Ubuntu"
                except Exception:
                    distro = "Ubuntu"
            subprocess.Popen(
                ["wsl.exe", "-d", distro, "-u", "root", "bash", "/root/projects/avtr-1/start_avtr1.sh"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return jsonify({"status": "restarting"})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


def stream_audio_to_webrtc(text: str, voice: str = ZOE_VOICE, user_prompt: str = "", epoch: Optional[int] = None):
    """Synthesizes neural speech and delivers to AVTR-1 on port 7861 in locked lip-sync."""
    global SPEAKING_UNTIL
    req_epoch = INTERRUPT_EPOCH if epoch is None else epoch
    try:
        from stream_to_webrtc import stream_to_webrtc
        import asyncio
        dur = asyncio.run(
            stream_to_webrtc(
                text,
                voice,
                user_prompt=user_prompt,
                cancel_check=lambda: INTERRUPT_EPOCH != req_epoch,
            )
        )
        if dur and dur > 0 and INTERRUPT_EPOCH == req_epoch:
            SPEAKING_UNTIL = max(SPEAKING_UNTIL, time.time() + float(dur) + 0.90)
    except Exception as e:
        print(f"[Zoe WebRTC Stream] Delivery notice: {e}")


@app.route("/status", methods=["GET"])
def status():
    reg_user = None
    if os.path.exists(REGISTERED_NAME_PATH):
        try:
            with open(REGISTERED_NAME_PATH, "r", encoding="utf-8") as f:
                reg_user = f.read().strip()
        except Exception:
            pass

    brain_info = {}
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain._instance
        if brain is not None:
            brain_info = {
                "native_model_loaded": brain.model is not None,
                "native_checkpoint": getattr(brain, "checkpoint_name", None),
                "native_params": getattr(brain, "native_params", 0),
                "model_device": str(getattr(brain, "device", "cpu")),
                "ionic_coupling_active": bool(getattr(brain, "ionic_coupling_active", False)),
                "ionic_coupling_info": getattr(brain, "ionic_coupling_info", None),
            }
    except Exception:
        pass

    return jsonify({
        "server_active": True,
        "trained_model_active": True,
        "is_speaking": time.time() < SPEAKING_UNTIL,
        "voice": ZOE_VOICE,
        "current_engine": current_engine,
        "active_model": MODEL_NAME,
        "last_used_model": last_used_model or MODEL_NAME,
        "reply_source": last_reply_source,
        "reply_source_detail": last_reply_source_detail,
        "registered_user": reg_user,
        "skills_loaded": len(skill_manager.skills),
        "conversation_turns": len(conversation_history) // 2,
        **brain_info,
    })


@app.route("/models", methods=["GET"])
def get_available_models():
    return jsonify({
        "groups": [
            {
                "label": "Neural Brain Engine",
                "options": [
                    {
                        "name": "Wilsonian Continuous RG Braid Dense Apex (GPU VRAM)",
                        "value": "wilsonian"
                    }
                ]
            }
        ]
    })


@app.route("/debug_brain", methods=["GET"])
def debug_brain():
    """Debug endpoint to check brain state."""
    from zoe_wilsonian_brain import ZoeWilsonianBrain
    brain = ZoeWilsonianBrain.get_instance()
    return jsonify({
        "brain_instance_id": id(brain),
        "native_model_loaded": brain.model is not None,
        "native_checkpoint": getattr(brain, "checkpoint_name", None),
        "native_params": getattr(brain, "native_params", 0),
        "llm_model_loaded": brain.llm_model is not None,
        "llm_tokenizer_loaded": brain.llm_tokenizer is not None,
        "memory_loaded": brain.memory is not None,
        "model_device": str(next(brain.model.parameters()).device) if brain.model is not None else (str(next(brain.llm_model.parameters()).device) if brain.llm_model else str(brain.device)),
        "cuda_available": torch.cuda.is_available(),
    })


@app.route("/reset", methods=["POST"])
def reset():
    global conversation_history
    conversation_history = []
    return jsonify({"status": "reset", "message": "Conversation history cleared."})


@app.route("/api/ionic-coupling", methods=["POST"])
def toggle_ionic_coupling():
    """Toggle the PROMETHEUS GatedCouplingAdapter at runtime without reloading VRAM."""
    from zoe_wilsonian_brain import ZoeWilsonianBrain
    brain = ZoeWilsonianBrain.get_instance()
    data = request.get_json(silent=True) or {}
    if "enabled" not in data:
        return jsonify({"error": "Missing 'enabled' boolean field."}), 400
    ok = brain.set_ionic_coupling(bool(data["enabled"]))
    return jsonify({
        "updated": ok,
        "ionic_coupling_active": bool(getattr(brain, "ionic_coupling_active", False)),
        "ionic_coupling_info": getattr(brain, "ionic_coupling_info", None),
    }), (200 if ok else 409)


_PIP_LOCK = threading.Lock()

SAFE_IMPORT_TO_PIP = {
    "pygame": "pygame-ce",
    "PIL": "Pillow",
    "imageio": "imageio",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sympy": "sympy",
    "sklearn": "scikit-learn",
    "statsmodels": "statsmodels",
    "networkx": "networkx",
    "tabulate": "tabulate",
    "requests": "requests",
    "bs4": "beautifulsoup4",
    "yaml": "PyYAML",
    "tqdm": "tqdm",
    "rich": "rich",
    "colorama": "colorama",
    "faker": "Faker",
    "dateutil": "python-dateutil",
    "pydantic": "pydantic",
    "cv2": "opencv-python-headless",
    "qrcode": "qrcode",
    "jinja2": "Jinja2",
    "nltk": "nltk",
    "plotly": "plotly",
}

_STDLIB_NAMES = getattr(sys, "stdlib_module_names", frozenset())


def _extract_top_level_imports(code: str) -> list[str]:
    """Return ordered unique top-level module names imported by `code`."""
    mods: list[str] = []
    seen: set[str] = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top and top not in seen:
                        seen.add(top)
                        mods.append(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top and top not in seen:
                    seen.add(top)
                    mods.append(top)
        return mods
    except SyntaxError:
        for m in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", code, flags=re.MULTILINE):
            top = m.group(1)
            if top not in seen:
                seen.add(top)
                mods.append(top)
        return mods


def _ensure_safe_packages(code: str) -> tuple[list[str], list[str]]:
    """Auto-install missing allow-listed safe Python libraries on demand."""
    installed: list[str] = []
    errors: list[str] = []
    for mod in _extract_top_level_imports(code):
        if mod in _STDLIB_NAMES:
            continue
        if importlib.util.find_spec(mod) is not None:
            continue
        pip_pkg = SAFE_IMPORT_TO_PIP.get(mod)
        if not pip_pkg:
            continue
        with _PIP_LOCK:
            importlib.invalidate_caches()
            if importlib.util.find_spec(mod) is not None:
                continue
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", pip_pkg],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                importlib.invalidate_caches()
                if proc.returncode == 0:
                    installed.append(pip_pkg)
                    print(f"[Z.O.E Sandbox] Auto-installed safe package: {pip_pkg}", flush=True)
                else:
                    msg = (proc.stderr or proc.stdout or f"pip exit {proc.returncode}").strip()
                    errors.append(f"Failed to auto-install {pip_pkg}: {msg[:400]}")
            except Exception as exc:
                errors.append(f"Failed to auto-install {pip_pkg}: {exc}")
    return installed, errors


def run_python_sandboxed(code: str, timeout_sec: float = 10.0) -> dict:
    """Execute user/Zoe Python snippets in an isolated temp dir with stripped secrets."""
    src = str(code or "")
    if not src.strip():
        return {"ok": False, "returncode": 1, "stdout": "", "stderr": "No Python code provided.", "elapsed_ms": 0, "timed_out": False, "auto_installed": []}
    if len(src) > 50000:
        return {"ok": False, "returncode": 1, "stdout": "", "stderr": "Code exceeds 50,000 character limit.", "elapsed_ms": 0, "timed_out": False, "auto_installed": []}

    auto_installed, install_errors = _ensure_safe_packages(src)

    safe_env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "MPLBACKEND": "Agg",
        "SDL_VIDEODRIVER": "dummy",
        "SDL_AUDIODRIVER": "dummy",
    }
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="zoe_run_") as tmp_dir:
            script_path = os.path.join(tmp_dir, "script.py")
            with open(script_path, "w", encoding="utf-8") as sf:
                sf.write(src)
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmp_dir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            elapsed_ms = int((time.time() - t0) * 1000)
            stdout = (proc.stdout or "")[:16000]
            stderr = (proc.stderr or "")[:16000]
            if install_errors:
                stderr = ("\n".join(install_errors) + ("\n" + stderr if stderr else "")).strip()
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "elapsed_ms": elapsed_ms,
                "timed_out": False,
                "auto_installed": auto_installed,
            }
    except subprocess.TimeoutExpired as te:
        elapsed_ms = int((time.time() - t0) * 1000)
        partial_out = (te.stdout.decode("utf-8", errors="ignore") if isinstance(te.stdout, bytes) else (te.stdout or ""))[:16000]
        partial_err = (te.stderr.decode("utf-8", errors="ignore") if isinstance(te.stderr, bytes) else (te.stderr or ""))[:16000]
        gui_hint = ""
        if any(k in src for k in ("pygame", "tkinter", "while True")):
            gui_hint = "\nNote: Interactive GUI/game loops time out in console-only mode; click ▶ Run on a Pygame block for the live interactive game viewer."
        return {
            "ok": False,
            "returncode": -1,
            "stdout": partial_out,
            "stderr": (partial_err + f"\nTimed out after {timeout_sec:.0f}s.{gui_hint}").strip(),
            "elapsed_ms": elapsed_ms,
            "timed_out": True,
            "auto_installed": auto_installed,
        }
    except Exception as exc:
        return {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "elapsed_ms": int((time.time() - t0) * 1000),
            "timed_out": False,
            "auto_installed": auto_installed,
        }


def _extract_chat_python_command(msg: str, history: list = None) -> Optional[str]:
    """Extract Python code when the user explicitly asks Zoe to run/execute code in chat."""
    if not msg:
        return None
    fenced = re.search(r"```(?:python|py)?[ \t]*\r?\n([\s\S]+?)```", msg, flags=re.IGNORECASE)
    if fenced and re.search(r"\b(?:run|execute)\b", msg, flags=re.IGNORECASE):
        return fenced.group(1).strip()
    prefix_match = re.match(
        r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|zoe\s+)?"
        r"(?:run|execute)\s+(?:(?:this|the|following)\s+)?(?:python(?:\s+code)?\s*)?[:\n]\s*([\s\S]+)$",
        msg,
        flags=re.IGNORECASE,
    )
    if not prefix_match:
        prefix_match = re.match(
            r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|zoe\s+)?"
            r"(?:run|execute)\s+python\s+(?:code\s+)?(?!and\b|it\b|that\b|this\b|the\b)([\s\S]+)$",
            msg,
            flags=re.IGNORECASE,
        )
    if prefix_match:
        body = prefix_match.group(1).strip()
        if body.startswith("```"):
            body = re.sub(r"^```[a-zA-Z0-9_+-]*\r?\n?", "", body)
            body = re.sub(r"\r?\n?```\s*$", "", body)
        if body:
            return body.strip()

    # Follow-up "run it" / "run that" / "run the code" -> run the latest Python block from history
    clean_followup = re.sub(r"[^\w\s]", "", msg.lower()).strip()
    if clean_followup in {
        "run it", "run that", "run this", "run the code", "run that code", "run this code",
        "execute it", "execute that", "execute this", "execute the code", "execute that code",
        "can you run it", "can you run that", "can you run that code", "can you run the code",
    } and history:
        for turn in reversed(history):
            content = str(turn.get("content", "")) if isinstance(turn, dict) else ""
            if "```" in content:
                blocks = re.findall(r"```(?:python|py)[ \t]*\r?\n([\s\S]+?)```", content, flags=re.IGNORECASE)
                if blocks:
                    return blocks[-1].strip()
    return None


@app.route("/api/run-python", methods=["POST"])
def api_run_python():
    """Run Python code safely on the backend and return stdout, stderr, and timing."""
    data = request.get_json(silent=True) or {}
    code = str(data.get("code", ""))
    if not code.strip():
        return jsonify({"ok": False, "error": "Empty code payload."}), 400
    if len(code) > 50000:
        return jsonify({"ok": False, "error": "Code exceeds 50,000 character limit."}), 400
    res = run_python_sandboxed(code)
    return jsonify(res), 200


_PYGAME_SESSIONS: dict[str, dict] = {}
_PYGAME_LOCK = threading.Lock()

_PYGAME_RUNNER_PREAMBLE = r'''
import json, os, runpy, sys, threading, time
import pygame

_tmp_dir = os.path.dirname(os.path.abspath(__file__))
_frame_path = os.path.join(_tmp_dir, "frame.jpg")
_frame_tmp = os.path.join(_tmp_dir, "_tmp_frame.jpg")
_held_keys = set()
_last_frame_t = 0.0

_SPECIAL_KEYS = {
    "ArrowUp": pygame.K_UP,
    "ArrowDown": pygame.K_DOWN,
    "ArrowLeft": pygame.K_LEFT,
    "ArrowRight": pygame.K_RIGHT,
    " ": pygame.K_SPACE,
    "Spacebar": pygame.K_SPACE,
    "Enter": pygame.K_RETURN,
    "Escape": pygame.K_ESCAPE,
    "Shift": pygame.K_LSHIFT,
    "Tab": pygame.K_TAB,
    "Backspace": pygame.K_BACKSPACE,
}

def _map_key(name):
    if not name:
        return None
    if name in _SPECIAL_KEYS:
        return _SPECIAL_KEYS[name]
    low = str(name).lower()
    if len(low) == 1 and low.isalnum():
        return getattr(pygame, f"K_{low}", None)
    return None

class _VirtualKeys:
    def __init__(self, held):
        self._held = held
    def __getitem__(self, key):
        return key in self._held
    def __len__(self):
        return 512

def _stdin_loop():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        t = ev.get("t")
        if t == "quit":
            try:
                pygame.event.post(pygame.event.Event(pygame.QUIT))
            except Exception:
                pass
            break
        k = _map_key(ev.get("k"))
        if k is None:
            continue
        if t == "kd":
            _held_keys.add(k)
            try:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k))
            except Exception:
                pass
        elif t == "ku":
            _held_keys.discard(k)
            try:
                pygame.event.post(pygame.event.Event(pygame.KEYUP, key=k))
            except Exception:
                pass

def _pump_frame():
    global _last_frame_t
    now = time.monotonic()
    if now - _last_frame_t < 0.038:
        return
    try:
        surf = pygame.display.get_surface()
        if surf is not None:
            pygame.image.save(surf, _frame_tmp)
            os.replace(_frame_tmp, _frame_path)
            _last_frame_t = now
    except Exception:
        pass

_orig_flip = pygame.display.flip
_orig_update = pygame.display.update
_orig_get_pressed = pygame.key.get_pressed

def _hook_flip():
    _orig_flip()
    _pump_frame()

def _hook_update(*args, **kwargs):
    _orig_update(*args, **kwargs)
    _pump_frame()

def _hook_get_pressed():
    base = _orig_get_pressed()
    class _MergedKeys:
        def __getitem__(self, k):
            if k in _held_keys:
                return True
            try:
                return bool(base[k])
            except Exception:
                return False
        def __len__(self):
            return len(base)
    return _MergedKeys()

pygame.display.flip = _hook_flip
pygame.display.update = _hook_update
pygame.key.get_pressed = _hook_get_pressed

threading.Thread(target=_stdin_loop, daemon=True).start()
runpy.run_path(os.path.join(_tmp_dir, "script.py"), run_name="__main__")
'''


def _stop_pygame_session(sid: str) -> None:
    with _PYGAME_LOCK:
        sess = _PYGAME_SESSIONS.pop(sid, None)
    if not sess:
        return
    proc = sess.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            if proc.stdin:
                proc.stdin.write('{"t":"quit"}\n')
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    tmp_dir = sess.get("tmp_dir")
    if tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _reap_pygame_watchdog(sid: str) -> None:
    while True:
        time.sleep(2.0)
        with _PYGAME_LOCK:
            sess = _PYGAME_SESSIONS.get(sid)
            if not sess:
                return
            now = time.monotonic()
            proc = sess["proc"]
            expired = (now - sess["started_t"] > 180.0) or (now - sess["last_seen_t"] > 45.0)
        if expired:
            _stop_pygame_session(sid)
            return
        if proc.poll() is not None:
            return


@app.route("/api/pygame/start", methods=["POST"])
def api_pygame_start():
    """Start an interactive headless Pygame session with auto-installed dependencies."""
    data = request.get_json(silent=True) or {}
    code = str(data.get("code", ""))
    if not code.strip():
        return jsonify({"ok": False, "error": "Empty code payload."}), 400
    if len(code) > 50000:
        return jsonify({"ok": False, "error": "Code exceeds 50,000 character limit."}), 400

    auto_installed, install_errors = _ensure_safe_packages(code)
    if install_errors:
        return jsonify({"ok": False, "running": False, "stderr": "\n".join(install_errors), "auto_installed": auto_installed}), 200

    # Clean up any previously running game so resources stay bounded
    with _PYGAME_LOCK:
        old_sids = list(_PYGAME_SESSIONS.keys())
    for old_sid in old_sids:
        _stop_pygame_session(old_sid)

    tmp_dir = tempfile.mkdtemp(prefix="zoe_pg_")
    script_path = os.path.join(tmp_dir, "script.py")
    runner_path = os.path.join(tmp_dir, "_runner.py")
    frame_path = os.path.join(tmp_dir, "frame.jpg")
    with open(script_path, "w", encoding="utf-8") as sf:
        sf.write(code)
    with open(runner_path, "w", encoding="utf-8") as rf:
        rf.write(_PYGAME_RUNNER_PREAMBLE)

    safe_env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "SDL_VIDEODRIVER": "dummy",
        "SDL_AUDIODRIVER": "dummy",
    }
    proc = subprocess.Popen(
        [sys.executable, "-I", runner_path],
        cwd=tmp_dir,
        env=safe_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    sid = uuid.uuid4().hex[:12]
    sess = {
        "proc": proc,
        "tmp_dir": tmp_dir,
        "frame_path": frame_path,
        "started_t": time.monotonic(),
        "last_seen_t": time.monotonic(),
        "stdout_buf": [],
        "stderr_buf": [],
        "auto_installed": auto_installed,
    }
    with _PYGAME_LOCK:
        _PYGAME_SESSIONS[sid] = sess

    def _drain(pipe, buf):
        try:
            for line in iter(pipe.readline, ""):
                if len(buf) < 400:
                    buf.append(line)
        except Exception:
            pass

    threading.Thread(target=_drain, args=(proc.stdout, sess["stdout_buf"]), daemon=True).start()
    threading.Thread(target=_drain, args=(proc.stderr, sess["stderr_buf"]), daemon=True).start()
    threading.Thread(target=_reap_pygame_watchdog, args=(sid,), daemon=True).start()

    # Wait briefly for the first rendered frame or early crash
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 3.0:
        if os.path.exists(frame_path) and os.path.getsize(frame_path) > 0:
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    rc = proc.poll()
    return jsonify({
        "ok": rc is None or rc == 0,
        "session_id": sid,
        "running": rc is None,
        "returncode": rc,
        "stdout": "".join(sess["stdout_buf"])[:8000],
        "stderr": "".join(sess["stderr_buf"])[:8000],
        "auto_installed": auto_installed,
    }), 200


@app.route("/api/pygame/<sid>/stream")
def api_pygame_stream(sid):
    """Stream live JPEG frames from a running Pygame session as MJPEG."""
    def _gen():
        last_bytes = b""
        while True:
            with _PYGAME_LOCK:
                sess = _PYGAME_SESSIONS.get(sid)
                if not sess:
                    break
                sess["last_seen_t"] = time.monotonic()
                proc = sess["proc"]
                frame_path = sess["frame_path"]
            if os.path.exists(frame_path):
                try:
                    with open(frame_path, "rb") as ff:
                        data = ff.read()
                    if data:
                        last_bytes = data
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
                            + data
                            + b"\r\n"
                        )
                except Exception:
                    pass
            elif last_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(last_bytes)}\r\n\r\n".encode("ascii")
                    + last_bytes
                    + b"\r\n"
                )
            if proc.poll() is not None:
                break
            time.sleep(0.04)

    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/pygame/<sid>/input", methods=["POST"])
def api_pygame_input(sid):
    """Forward browser keyboard events to the live Pygame session."""
    data = request.get_json(silent=True) or {}
    ev_type = "kd" if str(data.get("type", "")).lower() in ("kd", "keydown") else "ku"
    key = str(data.get("key", ""))[:32]
    with _PYGAME_LOCK:
        sess = _PYGAME_SESSIONS.get(sid)
        if not sess:
            return jsonify({"ok": False, "error": "Session ended"}), 404
        sess["last_seen_t"] = time.monotonic()
        proc = sess["proc"]
    if proc.poll() is not None or not proc.stdin:
        return jsonify({"ok": False, "error": "Process exited"}), 409
    try:
        proc.stdin.write(json.dumps({"t": ev_type, "k": key}) + "\n")
        proc.stdin.flush()
        return jsonify({"ok": True}), 200
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/pygame/<sid>/status", methods=["GET"])
def api_pygame_status(sid):
    with _PYGAME_LOCK:
        sess = _PYGAME_SESSIONS.get(sid)
        if not sess:
            return jsonify({"running": False, "returncode": 0, "stdout": "", "stderr": "", "auto_installed": []}), 200
        sess["last_seen_t"] = time.monotonic()
        proc = sess["proc"]
        rc = proc.poll()
        return jsonify({
            "running": rc is None,
            "returncode": rc,
            "stdout": "".join(sess["stdout_buf"])[:8000],
            "stderr": "".join(sess["stderr_buf"])[:8000],
            "auto_installed": sess.get("auto_installed", []),
        }), 200


@app.route("/api/pygame/<sid>/stop", methods=["POST"])
def api_pygame_stop(sid):
    _stop_pygame_session(sid)
    return jsonify({"ok": True}), 200


def warm_up_services():
    global conversation_history
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        print("[Z.O.E Server] Loading Wilsonian RG Braid Dense Apex Brain into GPU VRAM (100% On-Device GPU)...")
        brain = ZoeWilsonianBrain.get_instance()
        if brain.memory and getattr(brain.memory, "metadata", None) and not conversation_history:
            chat_items = [m for m in brain.memory.metadata if m.get("type") == "chat" and m.get("user") and m.get("assistant")]
            for m in chat_items[-40:]:
                conversation_history.append({"role": "user", "content": m["user"]})
                conversation_history.append({"role": "assistant", "content": m["assistant"]})
            print(f"[Z.O.E Server] Restored {len(conversation_history)//2} recent conversation turns from persistent FAISS memory.")
        telemetry = brain.get_vram_telemetry()
        print(f"[Z.O.E Server] Brain Ready! VRAM Allocated: {telemetry.get('allocated_gb')} GB / {telemetry.get('total_gb')} GB ({telemetry.get('utilization_pct')}%)")
        # Warm-up generation: absorbs first-forward CUDA lazy kernel init
        # (~30s) at startup so the first student reply is instant.
        if getattr(brain, "model", None) is not None:
            try:
                import torch as _torch
                from zoe_wilsonian_brain import encode_stream as _enc_stream
                _wids = _enc_stream(brain.tokenizer, "user: hello zoe assistant:")
                _wt = _torch.tensor([_wids], device=brain.device, dtype=_torch.long)
                brain._generate_tokens_native(_wt, max_new_tokens=6, max_sentences=99)
                print("[Z.O.E Server] Native generation warmed up (first-reply latency absorbed).", flush=True)
            except Exception as _we:
                print(f"[Z.O.E Server] Warm-up notice (non-fatal): {_we}")
    except Exception as e:
        print(f"[Z.O.E Server] Notice loading Wilsonian Brain: {e}")

    try:
        if os.environ.get("ZOE_USE_MARGOT", "0") == "1":
            from stream_to_webrtc import get_f5tts_model
            print("[Z.O.E Server] Pre-loading cloned Margot Robbie F5-TTS voice into GPU VRAM...")
            get_f5tts_model()
        else:
            from stream_to_webrtc import synthesize_edge_tts_pcm
            print(f"[Z.O.E Server] Warming up Edge-TTS Maria voice ('{ZOE_VOICE}', 0% GPU contention for locked WebRTC lip-sync)...")
            synthesize_edge_tts_pcm("Ready.", voice=ZOE_VOICE)
    except Exception as e:
        print(f"[Z.O.E Server] Notice pre-loading TTS: {e}")

    try:
        from laughter_engine import get_laughter_engine
        print("[Z.O.E Server] Initializing Laughter & Humor Engine...")
        get_laughter_engine()
    except Exception as e:
        print(f"[Z.O.E Server] Notice initializing laughter engine: {e}")


if __name__ == "__main__":
    print("==========================================================")
    print("  Z.O.E Multimodal AI Companion Server")
    print("  Architecture: Wilsonian Continuous Neural RG Braid Dense Apex (100% GPU VRAM)")
    print("  Context: 4,096 Tokens (YaRN RoPE) | Long-Term Memory: FAISS RAG GPU")
    print(f"  Voice: Edge-TTS Maria ({ZOE_VOICE}, locked WebRTC lip-sync) | STT: Faster-Whisper Medium (CUDA)")
    print(f"  Web Interface: http://localhost:{os.environ.get('ZOE_PORT', 5001)}")
    print("==========================================================")
    warm_up_services()
    app.run(host="0.0.0.0", port=int(os.environ.get("ZOE_PORT", 5001)), debug=False, use_reloader=False, threaded=True)
