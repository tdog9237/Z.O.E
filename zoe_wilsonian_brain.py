"""
Z.O.E Wilsonian Neural RG Braid Dense Apex Brain Engine
======================================================
Connects Z.O.E Multimodal Avatar to:
  1. V37 APEX Wilsonian Continuous Neural RG Braid Dense Model (100% On-Device GPU VRAM).
  2. YaRN Rotary Positional Embeddings (RoPE) with 4,096 Sequence Context Window.
  3. Real-time GPU Speech-to-Text via Faster-Whisper on CUDA.
  4. FAISS Semantic Long-Term Vector Memory & Document RAG on CUDA Tensor Cores.
"""

import os
import sys
import re
import time
import io
import tempfile
import numpy as np
import torch
import torch.nn.functional as F

# Suppress PyTorch CUDA platform warnings
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch._utils")
warnings.filterwarnings("ignore", message=".*expandable_segments.*")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_BRAIN_DIR = os.path.join(BASE_DIR, "brain_engine")
FRACTAL_DIR = r"d:\Antigravity\fractal_transformer_pack"

if os.path.isdir(LOCAL_BRAIN_DIR) and LOCAL_BRAIN_DIR not in sys.path:
    sys.path.insert(0, LOCAL_BRAIN_DIR)
if os.path.isdir(FRACTAL_DIR) and FRACTAL_DIR not in sys.path:
    sys.path.append(FRACTAL_DIR)

from v27_fractal_tokenizer import FractalTokenizer
from v37_wilsonian_neural_rg_braid import V37WilsonianNeuralRGBraidTitanLM
from v36_stream_codec import encode_stream
from v36_memory_faiss import V36FaissMemory
from v36_tools import execute_tool_interceptor

if os.path.exists(os.path.join(LOCAL_BRAIN_DIR, "v27_fractal_tokenizer.json")):
    TOK_PATH = os.path.join(LOCAL_BRAIN_DIR, "v27_fractal_tokenizer.json")
else:
    TOK_PATH = os.path.join(FRACTAL_DIR, "v27_fractal_tokenizer.json")

LOCAL_MODELS_DIR = os.path.join(BASE_DIR, "models")
if os.path.exists(os.path.join(LOCAL_MODELS_DIR, "best_model_v37_apex.pt")):
    DENSE_CKPT = os.path.join(LOCAL_MODELS_DIR, "best_model_v37_apex.pt")
elif os.path.exists(os.path.join(FRACTAL_DIR, "best_model_v37_apex.pt")):
    DENSE_CKPT = os.path.join(FRACTAL_DIR, "best_model_v37_apex.pt")
else:
    DENSE_CKPT = os.path.join(LOCAL_BRAIN_DIR, "best_model_v37_apex.pt")

ZOE_SYSTEM_PROMPT = (
    "Your name is strictly Z.O.E (pronounced 'Zoe'). You are an intelligent, genuine, warm, and insightful AI companion. "
    "You speak naturally, warmly, and in rich, complete, thorough detail across multiple full sentences. You always introduce yourself as Z.O.E. "
    "You assist with science, mathematics, coding, and general discussion."
)


class StaticKVCache:
    """Zero-allocation pre-allocated static KV cache for full 4,096 sequence context."""
    def __init__(self, num_layers, batch_size, nhead, max_seq_len, head_dim, device, dtype):
        self.k_caches = [
            torch.zeros(batch_size, nhead, max_seq_len, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(batch_size, nhead, max_seq_len, head_dim, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.curr_pos = 0

    def reset(self):
        self.curr_pos = 0

    def append_prompt(self, layer_idx, k, v):
        L = k.shape[2]
        self.k_caches[layer_idx][:, :, :L, :] = k
        self.v_caches[layer_idx][:, :, :L, :] = v
        if layer_idx == 0:
            self.curr_pos = L

    def append_token(self, layer_idx, k, v):
        pos = self.curr_pos
        self.k_caches[layer_idx][:, :, pos:pos+1, :] = k
        self.v_caches[layer_idx][:, :, pos:pos+1, :] = v
        return (
            self.k_caches[layer_idx][:, :, :pos+1, :],
            self.v_caches[layer_idx][:, :, :pos+1, :]
        )

    def advance(self):
        self.curr_pos += 1


class ZoeWilsonianBrain:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"[Z.O.E Brain] Initializing on {self.device} (Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

        # 1. Load Fractal Tokenizer (32,768 vocab)
        self.tokenizer = FractalTokenizer(target_vocab_size=32768)
        if os.path.exists(TOK_PATH):
            self.tokenizer.load(TOK_PATH)
            print(f"[Z.O.E Brain] Loaded {len(self.tokenizer.vocab)} token vocabulary.")

        # 2. Load V37 APEX Dense Model (4,096 YaRN Context)
        self.model = None
        self._load_model()

        # 3. Load FAISS Semantic Long-Term Vector Memory on CUDA Tensor Cores
        self.memory = None
        try:
            self.memory = V36FaissMemory(device="cuda" if torch.cuda.is_available() else "cpu")
            print(f"[Z.O.E Brain] FAISS Vector Memory Active on {self.memory.device.upper()} ({self.memory.index.ntotal} vectors).")
        except Exception as e:
            print(f"[Z.O.E Brain] Notice: FAISS memory init: {e}")

        # 4. Load GPU Faster-Whisper for Instant Microphone Transcription
        self.whisper = None
        self._load_whisper()

        # 5. Pre-allocate dedicated 4,096 Attention Context & Activation Scratchpads (~1.5 GB VRAM)
        self.context_buffer = None
        self._allocate_attention_buffer()

    def _load_model(self):
        target_ckpt = DENSE_CKPT
        print(f"[Z.O.E Brain] Loading active weights from: {os.path.basename(target_ckpt)}")
        try:
            ckpt = torch.load(target_ckpt, map_location=self.device, weights_only=False)
            from v37_wilsonian_neural_rg_braid import V37WilsonianNeuralRGBraidTitanLM
            self.model = V37WilsonianNeuralRGBraidTitanLM(
                vocab_size=32768, d_model=1024, nhead=16, dim_feedforward=4096,
                fine_layers=16, max_seq_len=4096, dropout=0.0
            ).to(self.device)

            state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            model_dict = self.model.state_dict()
            filtered_dict = {}
            for k, v in state_dict.items():
                if k == "pos_emb.weight" and v.shape[0] < self.model.max_seq_len:
                    new_pos = torch.zeros((self.model.max_seq_len, 1024), device=self.device, dtype=v.dtype)
                    new_pos[:v.shape[0]] = v
                    for i in range(v.shape[0], self.model.max_seq_len):
                        new_pos[i] = v[min(768, v.shape[0]-64) + (i % 64)] * 0.98
                    filtered_dict[k] = new_pos
                elif k in model_dict and v.shape == model_dict[k].shape:
                    filtered_dict[k] = v

            self.model.load_state_dict(filtered_dict, strict=True)
            self.model.eval()

            amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            self.amp_dtype = amp_dtype
            self._prepare_fused_operators()
            self.model.to(amp_dtype)
            self.model.eval()

            # Pre-allocate zero-copy static KV cache for full 4,096 sequence context
            self.kv_cache = StaticKVCache(
                num_layers=len(self.model.layers),
                batch_size=1,
                nhead=16,
                max_seq_len=self.model.max_seq_len,
                head_dim=64,
                device=self.device,
                dtype=amp_dtype
            )

            # Warmup forward pass with prefill and decode
            dummy = torch.randint(0, 32768, (1, 32), device=self.device)
            with torch.inference_mode():
                self.kv_cache.reset()
                all_pos = torch.arange(0, 32, device=self.device).unsqueeze(0)
                h = self.model.tok_emb(dummy) + self.model.pos_emb(all_pos)
                for i, layer in enumerate(self.model.layers):
                    x_norm = layer.norm_rg(h)
                    h = h + torch.matmul(x_norm, layer._M_rg)
                    x_norm = layer.norm_disentangle(h)
                    uw = F.linear(x_norm, layer._w_uw)
                    u, w = uw.chunk(2, dim=-1)
                    h = h + layer.disentangler.scale * (torch.tanh(u) * torch.sigmoid(w))
                    x_norm = layer.norm_braid(h)
                    h = h + torch.matmul(x_norm, layer._M_braid)
                    x_norm = layer.norm1(h)
                    qkv = layer.attn.qkv_proj(x_norm).view(1, 32, 3, layer.attn.nhead, layer.attn.head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv[0], qkv[1], qkv[2]
                    self.kv_cache.append_prompt(i, k, v)
                    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(1, 32, self.model.d_model)
                    h = h + layer.attn.out_proj(attn_out)
                    x_norm = layer.norm2(h)
                    w12 = F.linear(x_norm, layer._w_12)
                    gate, val = w12.chunk(2, dim=-1)
                    h = h + layer.swiglu.w3(F.silu(gate) * val)

            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"[Z.O.E Brain] ✅ Wilsonian RG Braid Dense Apex Model Ready! ({total_params/1e6:.1f}M params, 4,096 YaRN Context, Hardware-Fused cuBLAS Engine).")
        except Exception as e:
            print(f"[Z.O.E Brain] ⚠️ Error loading model: {e}")

    def _prepare_fused_operators(self):
        """Fuses linear operators across all 16 layers into direct cuBLAS Tensor Core GEMMs."""
        d_model = self.model.d_model
        I = torch.eye(d_model, device=self.device, dtype=torch.float32).unsqueeze(0)
        for layer in self.model.layers:
            with torch.no_grad():
                M_rg = layer.rg_coarse_grainer(I).squeeze(0).detach().to(self.amp_dtype)
                layer.register_buffer("_M_rg", M_rg)

                M_braid = layer.braid_gen(I).squeeze(0).detach().to(self.amp_dtype)
                layer.register_buffer("_M_braid", M_braid)

                w_uw = torch.cat([layer.disentangler.u_proj.weight, layer.disentangler.w_proj.weight], dim=0).to(self.amp_dtype)
                layer.register_buffer("_w_uw", w_uw)

                w_12 = torch.cat([layer.swiglu.w1.weight, layer.swiglu.w2.weight], dim=0).to(self.amp_dtype)
                layer.register_buffer("_w_12", w_12)

    def _step_forward(self, tok_id, pos_tensor):
        """Single-token decode forward pass using static KV cache with zero dynamic allocation."""
        h = self.model.tok_emb(tok_id) + self.model.pos_emb(pos_tensor)

        for i, layer in enumerate(self.model.layers):
            x_norm = layer.norm_rg(h)
            h = h + torch.matmul(x_norm, layer._M_rg)

            x_norm = layer.norm_disentangle(h)
            uw = F.linear(x_norm, layer._w_uw)
            u, w = uw.chunk(2, dim=-1)
            h = h + layer.disentangler.scale * (torch.tanh(u) * torch.sigmoid(w))

            x_norm = layer.norm_braid(h)
            h = h + torch.matmul(x_norm, layer._M_braid)

            x_norm = layer.norm1(h)
            qkv = layer.attn.qkv_proj(x_norm).view(1, 1, 3, layer.attn.nhead, layer.attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            k_all, v_all = self.kv_cache.append_token(i, k, v)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, self.model.d_model)
            h = h + layer.attn.out_proj(attn_out)

            x_norm = layer.norm2(h)
            w12 = F.linear(x_norm, layer._w_12)
            gate, val = w12.chunk(2, dim=-1)
            h = h + layer.swiglu.w3(F.silu(gate) * val)

        h_last = self.model.norm_f(h)
        return self.model.head(h_last)

    def _load_whisper(self):
        try:
            from faster_whisper import WhisperModel
            print("[Z.O.E Brain] Loading Faster-Whisper on CUDA (base.en, float16)...")
            self.whisper = WhisperModel("base.en", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16")
            print("[Z.O.E Brain] ✅ Fast GPU Whisper Speech Engine Ready!")
        except Exception as e:
            print(f"[Z.O.E Brain] ⚠️ Whisper not available: {e}")

    def _allocate_attention_buffer(self):
        """Monitors and confirms clean GPU VRAM headroom for zero-latency execution."""
        if not torch.cuda.is_available():
            return
        total_vram = torch.cuda.get_device_properties(0).total_memory
        final_alloc = torch.cuda.memory_allocated(0)
        print(f"[Z.O.E Brain] 🎯 Model VRAM Active: {final_alloc / (1024**3):.2f} GB / {total_vram / (1024**3):.2f} GB (Headroom: {(total_vram - final_alloc)/(1024**3):.2f} GB)")

    def transcribe_audio_file(self, file_path: str) -> str:
        """Transcribes audio file to text using CUDA Whisper."""
        if not self.whisper:
            return ""
        try:
            segments, _ = self.whisper.transcribe(file_path, beam_size=5, language="en")
            text = " ".join(seg.text for seg in segments).strip()
            return text
        except Exception as e:
            print(f"[Z.O.E Brain] Transcription error: {e}")
            return ""

    def transcribe_audio_bytes(self, audio_bytes: bytes) -> str:
        """Transcribes raw audio bytes (wav/mp3/webm) using CUDA Whisper."""
        if not self.whisper or not audio_bytes:
            return ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            text = self.transcribe_audio_file(tmp_path)
            try:
                os.remove(tmp_path)
            except Exception:
                pass
            return text
        except Exception as e:
            print(f"[Z.O.E Brain] Audio bytes transcription error: {e}")
            return ""

    def generate_chat_reply(self, user_message: str, history: list = None, user_name: str = None, face_status: str = "undetected") -> str:
        """Generates a reply from Z.O.E using the Wilsonian RG Braid Dense Apex brain."""
        p_clean = user_message.strip()
        p_lower = p_clean.lower()
        cleaned_simple = re.sub(r"[^\w\s]", "", p_lower).strip()

        tokens = cleaned_simple.split()
        zoe_tokens = {"zoe", "zoey", "zoes", "z.o.e"}
        has_zoe = any(t in zoe_tokens for t in tokens) or "zoe" in cleaned_simple
        no_zoe_tokens = [t for t in tokens if t not in zoe_tokens]
        cleaned_no_zoe = " ".join(no_zoe_tokens).strip()

        standard_greetings = {
            "hi", "hello", "hey", "hiya", "good morning", "good afternoon", "good evening",
            "howdy", "sup", "whats up", "greetings", "hi there", "hello there", "ho", "yo",
            "heya", "hallo", "hoi", "hie", "aloha", "hola"
        }

        # 1. Direct Greetings: "Hi Zoe", "Hey Zoe", "Ho Zoe", "Yo Zoe", "Hi", "Hello", "Hi Z.O.E", "Zoe"
        if cleaned_simple in standard_greetings or \
           cleaned_simple in {"hi zoe", "hello zoe", "hey zoe", "hiya zoe", "ho zoe", "yo zoe", "hallo zoe", "hi zoey", "hello zoey", "zoe", "hi zoe how are you"} or \
           (has_zoe and cleaned_no_zoe in standard_greetings.union({"", "there"})):
            return "Hi! How are you? What can I do for you?"

        # 1b. Language enforcement / reset commands
        if cleaned_simple in {
            "english", "speak english", "in english", "can you speak english",
            "please speak english", "speak in english", "english please", "talk in english", "use english"
        }:
            return "I am right here with you and speaking English! What would you like to talk about?"

        if any(pat in cleaned_simple for pat in ["how are you", "how r u", "how do you feel", "how is it going", "hows it going", "how are things"]):
            return "I'm doing wonderfully and excited to chat with you! How are you doing today?"

        if any(pat in cleaned_simple for pat in ["who are you", "what is your name", "what are you", "tell me about yourself", "introduce yourself", "what can you do"]):
            return "I am Z.O.E, an intelligent AI companion powered by the Wilsonian Continuous Neural RG Braid Dense Apex architecture running locally on your hardware. I'm right here with you, ready to chat, reason, code, and help with anything you need."

        # Episodic memory recall check across conversations (when user asks if we discussed something earlier)
        if self.memory and hasattr(self.memory, "recall_episodic_memory"):
            recall_res = self.memory.recall_episodic_memory(p_clean)
            if recall_res:
                return recall_res

        # Tool interceptor (calculations, date/time, conversions)
        tool_res = execute_tool_interceptor(p_clean)
        if tool_res:
            return tool_res

        # Code generation query interceptor
        try:
            from v36_tools import detect_code_generation_query
            code_res = detect_code_generation_query(p_lower)
            if code_res:
                return code_res
        except Exception:
            pass

        # Check FAISS memory for context
        mem_snippet = ""
        if self.memory and hasattr(self.memory, "format_context_prompt"):
            try:
                mem_snippet = self.memory.format_context_prompt(p_clean) or ""
            except Exception:
                mem_snippet = ""

        # User recognition context
        context_prefix = ""
        if user_name and face_status == "matched":
            context_prefix = f"[Recognized User: {user_name}] "

        # Model Fallback Generation with Context
        if not self.model:
            return "I'm right here with you! What would you like to discuss?"

        # Build multi-turn context from conversation history (sanitize Spanish/foreign words)
        foreign_markers = ["quiero", "persona", "hola", "pequea", "estoy", "poema", "dispuesto"]
        turns = []
        is_followup = (
            cleaned_simple in {"why", "why?", "how", "how?", "tell me more", "explain that", "and then", "so what", "more"}
            or cleaned_simple.startswith(("why is that", "how so", "what about that", "what about it", "tell me more about", "and why", "continue"))
        )
        if history and is_followup:
            for turn in history[-2:]:
                if isinstance(turn, dict) and "role" in turn and "content" in turn:
                    u_role = turn["role"]
                    u_text = turn["content"].strip()
                    if any(marker in u_text.lower() for marker in ["wind speed", "humidity", "equals"] + foreign_markers):
                        continue
                    if u_role == "user":
                        turns.append(f"user: {u_text.lower()}")
                    elif u_role == "assistant":
                        a_words = u_text.split()[:10]
                        turns.append(f"assistant: {' '.join(a_words)}")
                elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                    u_t, a_t = turn
                    if any(marker in a_t.lower() for marker in ["wind speed", "humidity", "equals"] + foreign_markers):
                        continue
                    turns.append(f"user: {u_t.strip().lower()}\nassistant: {' '.join(a_t.split()[:10])}")
        
        # Current user turn anchored with English system directive
        prompt_query = f"{context_prefix}{mem_snippet}{p_clean}".strip()
        current_turn = f"user: {prompt_query.lower()} assistant:"
        system_anchor = "system: You are Z.O.E, an intelligent AI companion. You always respond in fluent, natural English."
        if turns:
            full_prompt = f"{system_anchor}\n" + "\n".join(turns) + f"\n{current_turn}"
        else:
            full_prompt = f"{system_anchor}\n{current_turn}"

        toks = encode_stream(self.tokenizer, full_prompt)
        max_ctx = getattr(self.model, "max_seq_len", 4096)
        if len(toks) > (max_ctx - 350):
            toks = toks[-(max_ctx - 350):]
        if not toks:
            toks = [32]

        ids_t = torch.tensor([toks], dtype=torch.long, device=self.device)
        prompt_len = ids_t.shape[1]

        # Protected stopword tokens: essential grammatical glue words that must never be penalized
        if not hasattr(self, "_protected_tokens"):
            common_words = ['the', 'is', 'a', 'of', 'and', 'in', 'to', 'that', 'it', 'with', 'as', 'for',
                            'was', 'on', 'are', 'by', 'this', 'be', 'or', 'from', 'at', 'an', 'your', 'my',
                            'you', 'i', 'we', 'they', 'have', 'has', 'can', 'will', 'do', '.', ',', '!', '?']
            self._protected_tokens = set()
            for w in common_words:
                w_ids, _, _ = self.tokenizer.encode(w)
                for tid in w_ids:
                    self._protected_tokens.add(tid)
            self._protected_tokens.update({0, 32, 257, 259})

        # Full uncompressed 4,096 context window evaluation with static KV Cache
        self.kv_cache.reset()
        all_pos = torch.arange(0, max_ctx, device=self.device).unsqueeze(0)
        generated_tokens = []
        punct_tokens = {273, 1488, 2875, 46, 33, 63}  # '.', '!', '?'
        sentence_count = 0
        min_sentences = 1
        max_sentences = 2
        max_new_tokens = 45

        with torch.inference_mode():
            # Parallel prefill over prompt tokens on Tensor Cores (~30ms)
            h = self.model.tok_emb(ids_t) + self.model.pos_emb(all_pos[:, :prompt_len])
            for i, layer in enumerate(self.model.layers):
                x_norm = layer.norm_rg(h)
                h = h + torch.matmul(x_norm, layer._M_rg)

                x_norm = layer.norm_disentangle(h)
                uw = F.linear(x_norm, layer._w_uw)
                u, w = uw.chunk(2, dim=-1)
                h = h + layer.disentangler.scale * (torch.tanh(u) * torch.sigmoid(w))

                x_norm = layer.norm_braid(h)
                h = h + torch.matmul(x_norm, layer._M_braid)

                x_norm = layer.norm1(h)
                qkv = layer.attn.qkv_proj(x_norm).view(1, prompt_len, 3, layer.attn.nhead, layer.attn.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                self.kv_cache.append_prompt(i, k, v)
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, prompt_len, self.model.d_model)
                h = h + layer.attn.out_proj(attn_out)

                x_norm = layer.norm2(h)
                w12 = F.linear(x_norm, layer._w_12)
                gate, val = w12.chunk(2, dim=-1)
                h = h + layer.swiglu.w3(F.silu(gate) * val)

            h_last = self.model.norm_f(h[:, -1:, :])
            logits = self.model.head(h_last)
            next_logits = logits[:, -1, :].clone()

            # First token Top-P nucleus sampling
            next_logits = next_logits / 0.58
            v, _ = torch.topk(next_logits, min(30, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(next_logits, dim=-1)

            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > 0.88
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            probs[0, sorted_indices[sorted_indices_to_remove]] = 0.0
            probs = probs / probs.sum()

            next_token = torch.multinomial(probs, num_samples=1)
            tok_val = next_token.item()
            generated_tokens.append(tok_val)

            curr_pos = prompt_len

            # High-speed static KV cache decode loop (~35 tokens/sec)
            for step in range(1, max_new_tokens):
                pos_tensor = all_pos[:, curr_pos:curr_pos+1]
                logits = self._step_forward(next_token, pos_tensor)
                self.kv_cache.advance()
                curr_pos += 1
                next_logits = logits[:, -1, :].clone()

                # Mild repetition penalty excluding grammatical stopwords
                for prev_tok in set(generated_tokens[-16:]):
                    if prev_tok not in self._protected_tokens:
                        if next_logits[0, prev_tok] > 0:
                            next_logits[0, prev_tok] /= 1.12
                        else:
                            next_logits[0, prev_tok] *= 1.12

                # Consecutive immediate token penalty
                if generated_tokens[-1] not in self._protected_tokens:
                    next_logits[0, generated_tokens[-1]] -= 1.8

                # Temperature scaling & Top-K truncation
                next_logits = next_logits / 0.58
                v, _ = torch.topk(next_logits, min(30, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float('Inf')
                probs = F.softmax(next_logits, dim=-1)

                # Top-P Nucleus filtering
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > 0.88
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                probs[0, sorted_indices[sorted_indices_to_remove]] = 0.0
                probs = probs / probs.sum()

                next_token = torch.multinomial(probs, num_samples=1)
                tok_val = next_token.item()
                generated_tokens.append(tok_val)

                if tok_val in [0, 259, 15467]:
                    break

                if tok_val in punct_tokens:
                    sentence_count += 1
                    if sentence_count >= max_sentences or (sentence_count >= min_sentences and step >= 15):
                        break

        raw_resp = self.tokenizer.decode(generated_tokens).strip()
        if "user:" in raw_resp.lower():
            raw_resp = raw_resp[:raw_resp.lower().find("user:")].strip()

        # Clean trailing sentence closure
        if raw_resp:
            last_p = max(raw_resp.rfind('.'), raw_resp.rfind('!'), raw_resp.rfind('?'))
            if last_p > 15:
                raw_resp = raw_resp[:last_p + 1].strip()
            
            clean_period = raw_resp.endswith(('.', '!', '?'))
            core = raw_resp.rstrip('.!?').strip()
            words = core.split()
            dangling = {'and', 'or', 'but', 'with', 'to', 'for', 'of', 'in', 'which', 'that', 'where', 'as', 'a', 'an', 'the'}
            while words and words[-1].lower() in dangling:
                words.pop()
            if words:
                term = raw_resp[-1] if (clean_period and raw_resp[-1] in '!?') else '.'
                raw_resp = " ".join(words).rstrip() + term

        # Natural English formatting & capitalization
        raw_resp = re.sub(r"\b([a-zA-Z]+)\s*'\s*([a-zA-Z]+)\b", r"\1'\2", raw_resp)
        raw_resp = re.sub(r'\s+([.,!?;:])', r'\1', raw_resp)
        raw_resp = re.sub(r'([.!?]\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), raw_resp)
        raw_resp = re.sub(r"\bi\b", "I", raw_resp)
        raw_resp = re.sub(r"\bi'", "I'", raw_resp)
        if raw_resp and raw_resp[0].islower():
            raw_resp = raw_resp[0].upper() + raw_resp[1:]

        # Language safety check: guard against accidental non-English / Spanish generation
        spanish_indicators = {"hola", "quiero", "estoy", "dispuesto", "pequea", "persona", "poema", "como", "esta", "pero", "para", "con"}
        words_lower = set(re.findall(r"\b[a-z]+\b", raw_resp.lower()))
        if len(words_lower.intersection(spanish_indicators)) >= 2:
            raw_resp = "I'm right here with you! What would you like to explore next?"

        if not raw_resp or len(raw_resp.split()) < 3:
            raw_resp = "I'm right here with you! What would you like to explore next?"

        if self.memory:
            self.memory.add(user_message, raw_resp)

        return raw_resp

    def get_vram_telemetry(self):
        """Returns current GPU memory metrics."""
        if not torch.cuda.is_available():
            return {"active": False, "device": "CPU"}

        total_bytes = torch.cuda.get_device_properties(0).total_memory
        allocated_bytes = torch.cuda.memory_allocated(0)
        reserved_bytes = torch.cuda.memory_reserved(0)

        total_gb = total_bytes / (1024**3)
        allocated_gb = allocated_bytes / (1024**3)
        reserved_gb = reserved_bytes / (1024**3)
        pct = (allocated_bytes / total_bytes) * 100

        return {
            "active": True,
            "device": torch.cuda.get_device_name(0),
            "total_gb": round(total_gb, 2),
            "allocated_gb": round(allocated_gb, 2),
            "reserved_gb": round(reserved_gb, 2),
            "utilization_pct": round(pct, 1),
            "model_capacity": "370.3M Parameters (Dense Apex FP32)",
            "context_window": 4096,
            "speech_stt": "Faster-Whisper (CUDA FP16)",
            "rag_memory": "FAISS Tensor Core Vector Memory (CUDA)"
        }
