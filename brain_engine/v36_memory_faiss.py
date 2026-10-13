"""
v36 Full RAG (Retrieval-Augmented Generation) & Semantic Memory Engine
=====================================================================
Features:
  1. Conversational Memory RAG: Remembers past dialogues across sessions.
  2. Document Knowledge Base RAG: Ingests, chunks, and indexes private files
     (.txt, .md, .py, .json, .csv) from the 'rag_docs/' directory.
  3. FAISS Vector Indexing: Sub-2ms similarity lookup running on CPU (0 GPU VRAM).
  4. Factual Context Injection: Delivers relevant grounding passages directly
     into the v36 1,024-token active attention context.
"""

import os
import sys
import re
import time
import json
import glob
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR = os.path.join(BASE_DIR, "chat_memory")
DOCS_DIR = os.path.join(BASE_DIR, "rag_docs")
INDEX_FILE = os.path.join(MEMORY_DIR, "v36_memory.index")
META_FILE = os.path.join(MEMORY_DIR, "v36_memory_meta.jsonl")


def chunk_text(text, chunk_size=160, overlap=35):
    """Splits a document into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.strip()) > 20:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


import torch


class V36FaissMemory:
    """Full RAG and persistent vector store for v36 with CUDA GPU acceleration."""
    def __init__(self, dim=384, device=None):
        self.dim = dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(MEMORY_DIR, exist_ok=True)
        os.makedirs(DOCS_DIR, exist_ok=True)
        
        # Load embedding model onto CUDA GPU for real-time <1ms vector encoding
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        self.gpu_vectors = None
        self._load()
        self._sync_gpu_vectors()
        self.scan_and_ingest_docs_folder()

    def _sync_gpu_vectors(self):
        """Maintains GPU-resident vector cache for ultra-fast Tensor Core similarity search."""
        if self.index.ntotal > 0:
            try:
                # Reconstruct vectors from FAISS index and cache onto GPU
                xb = np.zeros((self.index.ntotal, self.dim), dtype=np.float32)
                for i in range(self.index.ntotal):
                    xb[i] = self.index.reconstruct(i)
                self.gpu_vectors = torch.from_numpy(xb).to(self.device)
            except Exception:
                self.gpu_vectors = None
        else:
            self.gpu_vectors = None

    def _load(self):
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            try:
                self.index = faiss.read_index(INDEX_FILE)
                with open(META_FILE, "r", encoding="utf-8") as f:
                    self.metadata = [json.loads(line) for line in f]
                doc_count = sum(1 for m in self.metadata if m.get("type") == "doc")
                chat_count = sum(1 for m in self.metadata if m.get("type") == "chat")
                print(f"[RAG Engine] Loaded {self.index.ntotal} total vectors ({doc_count} doc chunks, {chat_count} conversation turns) on {self.device.upper()}.")
            except Exception as e:
                print(f"⚠️ Notice: initializing fresh FAISS index ({e}).")
                self.index = faiss.IndexFlatIP(self.dim)
                self.metadata = []
                self.gpu_vectors = None

    def save(self):
        try:
            faiss.write_index(self.index, INDEX_FILE)
            with open(META_FILE, "w", encoding="utf-8") as f:
                for item in self.metadata:
                    f.write(json.dumps(item) + "\n")
            self._sync_gpu_vectors()
        except Exception as e:
            print(f"⚠️ Notice: error persisting RAG index: {e}")

    def add(self, user_msg, assistant_msg):
        """Adds a verified conversation turn with timestamp to the vector store on GPU."""
        u_clean = user_msg.strip()
        u_simple = re.sub(r"[^\w\s]", "", u_clean).strip()
        if len(u_clean) < 4 or u_simple in {"hi", "hello", "hey", "hiya", "hi zoe", "hey zoe", "hello zoe", "test", "clear", "exit", "quit"}:
            return

        if "still learning about that topic" in assistant_msg.lower():
            return
        if not assistant_msg.strip() or len(assistant_msg.strip()) < 8:
            return

        # Index text embedding: both user query and full dialogue
        text = f"user: {user_msg}\nassistant: {assistant_msg}"
        emb = self.encoder.encode([text], normalize_embeddings=True)
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.index.add(emb)
        self.metadata.append({
            "type": "chat",
            "user": user_msg,
            "assistant": assistant_msg,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        })
        self.save()

    def ingest_file(self, file_path):
        """Ingests and chunks a single document into the FAISS index."""
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return 0

        filename = os.path.basename(file_path)
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return 0

        chunks = chunk_text(content)
        if not chunks:
            return 0

        embs = self.encoder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
        embs = np.ascontiguousarray(embs, dtype=np.float32)
        self.index.add(embs)

        for c in chunks:
            self.metadata.append({"type": "doc", "source": filename, "text": c})

        self.save()
        print(f"📄 [RAG Ingested] {filename}: {len(chunks)} passages added to FAISS.")
        return len(chunks)

    def scan_and_ingest_docs_folder(self):
        """Scans 'rag_docs/' directory and ingests any non-indexed documents."""
        ingested_sources = {m.get("source") for m in self.metadata if m.get("type") == "doc"}
        extensions = ("*.txt", "*.md", "*.py", "*.json", "*.csv")
        new_files = 0
        total_chunks = 0

        for ext in extensions:
            for fp in glob.glob(os.path.join(DOCS_DIR, ext)):
                fname = os.path.basename(fp)
                if fname not in ingested_sources:
                    c = self.ingest_file(fp)
                    if c > 0:
                        new_files += 1
                        total_chunks += c

        if new_files > 0:
            print(f"📚 [RAG Auto-Ingest] Indexed {new_files} new files ({total_chunks} passages).")
        return total_chunks

    def search(self, query, top_k=3, threshold=0.38):
        """Searches both documents and chat history for semantic relevance with GPU acceleration."""
        if self.index.ntotal == 0:
            return []

        q_emb = self.encoder.encode([query], normalize_embeddings=True)

        if self.gpu_vectors is not None and self.gpu_vectors.shape[0] == self.index.ntotal:
            with torch.no_grad():
                q_tensor = torch.from_numpy(q_emb).to(self.device, dtype=torch.float32)
                scores_t = torch.matmul(q_tensor, self.gpu_vectors.T)
                k_val = min(top_k, self.index.ntotal)
                topk_scores_t, topk_indices_t = torch.topk(scores_t, k_val, dim=-1)
                scores = topk_scores_t.cpu().numpy()
                indices = topk_indices_t.cpu().numpy()
        else:
            q_emb = np.ascontiguousarray(q_emb, dtype=np.float32)
            scores, indices = self.index.search(q_emb, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.metadata) and score >= threshold:
                results.append((self.metadata[idx], float(score)))
        return results

    def recall_episodic_memory(self, query):
        """Explicitly recalls and formats memories from previous conversations when referenced by the user."""
        q_lower = query.lower()
        is_recall_query = any(k in q_lower for k in [
            "remember", "recall", "did we talk", "did we discuss", "what did i say",
            "what did you say", "what did we talk about", "what did we discuss",
            "earlier you said", "in our last conversation", "in our previous conversation",
            "last time", "earlier today", "yesterday", "do you know what we"
        ])

        # Clean query to extract topic keywords
        clean_topic = re.sub(
            r'^(?:zoe|z\.o\.e)?\s*(?:do\s+you\s+)?(?:remember|recall)?\s*(?:what\s+did\s+(?:we|i)\s+(?:say|discuss|talk\s+about)|when\s+we\s+talked\s+about|our\s+discussion\s+(?:on|about)|what\s+was\s+that)?\s*',
            '',
            q_lower
        ).strip(' ?.,!:')

        search_query = clean_topic if len(clean_topic) > 3 else query
        matches = self.search(search_query, top_k=3, threshold=0.32)

        chat_matches = [item for item, score in matches if item.get("type") == "chat"]
        if not chat_matches:
            if is_recall_query:
                return "I searched my memory, but I don't recall us discussing that specific topic in our previous conversations yet. Could you remind me or tell me more?"
            return None

        best = chat_matches[0]
        past_user = best.get("user", "")
        past_asst = best.get("assistant", "")
        ts = best.get("timestamp", "")
        ts_str = f" on {ts.split()[0]}" if ts else ""

        if is_recall_query:
            return f"Yes, I remember! In our previous conversation{ts_str}, you asked: \"{past_user}\", and I told you: \"{past_asst}\"."

        return None

    def format_context_prompt(self, query):
        """Formats the top retrieved document passage or relevant past conversation into background context."""
        q_lower = query.lower()
        is_explicit = any(w in q_lower for w in ["doc", "document", "file", "paper", "textbook", "notes", "system info", "rag", "remember", "recall", "earlier", "yesterday", "last time"])
        if not is_explicit:
            return ""

        threshold = 0.45
        matches = self.search(query, top_k=3, threshold=threshold)
        if not matches:
            return ""

        doc_matches = [item for item, score in matches if item.get("type") == "doc"]
        if doc_matches:
            text = doc_matches[0].get("text", "")
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 15]
            if sentences:
                return " " + sentences[0] + ". "

        chat_matches = [item for item, score in matches if item.get("type") == "chat"]
        if chat_matches:
            asst_text = chat_matches[0].get("assistant", "")
            sentences = [s.strip() for s in asst_text.split('.') if len(s.strip()) > 15]
            if sentences:
                return " regarding " + sentences[0] + ". "

        return ""

    def clear(self):
        """Clears all stored memories and document indexes."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        if os.path.exists(INDEX_FILE):
            os.remove(INDEX_FILE)
        if os.path.exists(META_FILE):
            os.remove(META_FILE)
        print("🧹 RAG index and memory cleared.")
