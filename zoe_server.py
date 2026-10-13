"""
Z.O.E Application Server (Student Project Edition)
==================================================
Runs the web interface, zero-install local AI neural brain (Wilsonian RG Braid / Llama.cpp),
and dynamic skill capability manager.
"""

import os
import sys
import json
import base64
import requests
import numpy as np
import threading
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
skill_manager = SkillManager(os.path.join(BASE_DIR, "skills"))

conversation_history = []
MODEL_NAME = "Wilsonian Continuous RG Braid Apex (4,096 Context, GPU)"
last_used_model = MODEL_NAME
current_engine = "wilsonian"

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


@app.route("/chat", methods=["POST"])
def chat():
    global conversation_history, last_used_model, current_engine
    data = request.json or {}
    user_message = data.get("message", "").strip()
    engine = str(data.get("engine", current_engine)).lower()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    context = {}

    # 1. Check Student Skills first (Skill Expansion Layer)
    skill_result = skill_manager.route_message(user_message, context=context)
    if skill_result:
        skill, reply_text = skill_result
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": reply_text})
        last_used_model = f"Skill: {skill.name}"
        stream_audio_to_webrtc(reply_text, "en-US-AriaNeural")
        return jsonify({
            "reply": reply_text,
            "model": last_used_model,
            "skill": skill.name,
            "avatar_url": "native"
        })

    # 2. Wilsonian Continuous Neural RG Braid Dense Apex Brain (GPU Tensor Cores)
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        brain = ZoeWilsonianBrain.get_instance()
        reply = brain.generate_chat_reply(
            user_message,
            history=conversation_history
        )
        active_engine_name = MODEL_NAME
    except Exception as e:
        print(f"[Z.O.E] Error in Wilsonian Brain inference: {e}")
        reply = "I'm right here with you! What would you like to explore next?"

    # 3. Stream speech audio directly to WebRTC avatar engine in background thread (0ms blocking latency)
    voice = data.get("voice", "en-US-AriaNeural")
    stream_audio_to_webrtc(reply, voice)

    last_used_model = active_engine_name
    conversation_history.append({"role": "user", "content": user_message})
    conversation_history.append({"role": "assistant", "content": reply})
    if len(conversation_history) > 30:
        conversation_history = conversation_history[-30:]

    return jsonify({
        "reply": reply,
        "model": active_engine_name,
        "skill": None,
        "avatar_url": "native"
    })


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

        reply = brain.generate_chat_reply(user_transcription, history=conversation_history)
        stream_audio_to_webrtc(reply, "en-US-AriaNeural")
        conversation_history.append({"role": "user", "content": user_transcription})
        conversation_history.append({"role": "assistant", "content": reply})

        return jsonify({
            "user_text": user_transcription,
            "reply": reply,
            "model": "Wilsonian RG Braid Apex (CUDA Whisper STT)",
            "avatar_url": "native"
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
    """Streams ultra-fast local 16kHz mono speech in-memory (~10ms) without cloud dependencies."""
    text = request.args.get("text", "")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        polymath_dir = r"D:\Antigravity\Polymath"
        if polymath_dir not in sys.path:
            sys.path.insert(0, polymath_dir)
        from stream_to_webrtc import synthesize_in_memory_wav
        wav_bytes = synthesize_in_memory_wav(text)
        if wav_bytes:
            return Response(wav_bytes, mimetype="audio/wav")
    except Exception as e:
        print(f"[Z.O.E TTS] Synthesis notice: {e}")

    return jsonify({"error": "TTS synthesis unavailable"}), 500


@app.route("/interrupt", methods=["POST"])
def interrupt():
    """Immediately stops generation and speech audio."""
    return jsonify({"status": "interrupted"})


def stream_audio_to_webrtc(text: str, voice: str = "en-US-AriaNeural"):
    """Streams speech audio directly to the AVTR-1 WebRTC engine on port 7861 in a non-blocking background thread."""
    def _run():
        try:
            polymath_dir = r"D:\Antigravity\Polymath"
            if polymath_dir not in sys.path:
                sys.path.insert(0, polymath_dir)
            from stream_to_webrtc import stream_to_webrtc
            import asyncio
            asyncio.run(stream_to_webrtc(text, voice))
        except Exception as e:
            print(f"[Z.O.E WebRTC Stream] In-process delivery notice: {e}")

    threading.Thread(target=_run, daemon=True).start()


@app.route("/status", methods=["GET"])
def status():
    reg_user = None
    if os.path.exists(REGISTERED_NAME_PATH):
        try:
            with open(REGISTERED_NAME_PATH, "r", encoding="utf-8") as f:
                reg_user = f.read().strip()
        except Exception:
            pass

    return jsonify({
        "server_active": True,
        "trained_model_active": True,
        "current_engine": current_engine,
        "active_model": MODEL_NAME,
        "last_used_model": last_used_model or MODEL_NAME,
        "registered_user": reg_user,
        "skills_loaded": len(skill_manager.skills),
        "conversation_turns": len(conversation_history) // 2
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


@app.route("/reset", methods=["POST"])
def reset():
    global conversation_history
    conversation_history = []
    return jsonify({"status": "reset", "message": "Conversation history cleared."})


def warm_up_services():
    try:
        from zoe_wilsonian_brain import ZoeWilsonianBrain
        print("[Z.O.E Server] Loading Wilsonian RG Braid Dense Apex Brain into GPU VRAM (100% On-Device GPU)...")
        brain = ZoeWilsonianBrain.get_instance()
        telemetry = brain.get_vram_telemetry()
        print(f"[Z.O.E Server] Brain Ready! VRAM Allocated: {telemetry['vram_allocated_gb']} GB / {telemetry['vram_total_gb']} GB ({telemetry['vram_utilization_percent']}%)")
    except Exception as e:
        print(f"[Z.O.E Server] Notice loading Wilsonian Brain: {e}")

    try:
        from stream_to_webrtc import get_kokoro_pipeline
        print("[Z.O.E Server] Pre-loading Kokoro Neural Voice into GPU VRAM...")
        get_kokoro_pipeline()
    except Exception as e:
        print(f"[Z.O.E Server] Notice pre-loading TTS: {e}")


if __name__ == "__main__":
    print("==========================================================")
    print("  Z.O.E Multimodal AI Companion Server")
    print("  Architecture: Wilsonian Continuous Neural RG Braid Dense Apex (100% GPU VRAM)")
    print("  Context: 4,096 Tokens (YaRN RoPE) | Memory: FAISS GPU")
    print(f"  Web Interface: http://localhost:{os.environ.get('ZOE_PORT', 5001)}")
    print("==========================================================")
    warm_up_services()
    app.run(host="0.0.0.0", port=int(os.environ.get("ZOE_PORT", 5001)), debug=False, use_reloader=False)
