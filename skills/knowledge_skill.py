"""
Encyclopedic, Online Research & Continuous Learning Skill for Z.O.E.
=====================================================================
Equips Z.O.E with:
1. Grounded domain knowledge across science, nature, history, geography, and technology.
2. Real-time online research & reading capabilities (Wikipedia REST API & open web).
3. Auxiliary AI query fallback (supports local Ollama and OpenAI/Groq API keys if configured).
4. Continuous persistent learning memory: Saves newly acquired facts to 'data/learned_knowledge.json'
   and FAISS vector memory so Z.O.E remembers and recalls them across conversations.
"""

import os
import re
import json
import time
import urllib.request
import urllib.parse
import unicodedata
from typing import Dict, Any, Optional, Tuple
from .base_skill import BaseSkill


# Path to persistent learned knowledge store
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEARNED_STORE_PATH = os.path.join(BASE_DIR, "data", "learned_knowledge.json")

# Curated high-precision domain knowledge for foundational scientific & conceptual questions
CURATED_KNOWLEDGE: Dict[str, str] = {
    "sky blue": (
        "The sky appears blue because of a phenomenon known as Rayleigh scattering. "
        "When sunlight reaches Earth's atmosphere, it collides with gas molecules. "
        "Blue light travels in shorter, smaller waves than red or yellow light, so it is scattered "
        "in every direction much more vigorously, giving the sky its vibrant blue appearance."
    ),
    "why is the sky blue": (
        "The sky appears blue because of a phenomenon known as Rayleigh scattering. "
        "When sunlight reaches Earth's atmosphere, it collides with gas molecules. "
        "Blue light travels in shorter, smaller waves than red or yellow light, so it is scattered "
        "in every direction much more vigorously, giving the sky its vibrant blue appearance."
    ),
    "airplanes fly": (
        "Airplanes fly through the principles of aerodynamics and lift. As engines propel the aircraft "
        "forward, air flows over and under the curved wing profile (airfoil). The faster airflow above creates "
        "lower air pressure via Bernoulli's principle, while the wing also deflects air downward in accordance with "
        "Newton's third law, producing an upward lifting force that overcomes gravity."
    ),
    "how do airplanes fly": (
        "Airplanes fly through the principles of aerodynamics and lift. As engines propel the aircraft "
        "forward, air flows over and under the curved wing profile (airfoil). The faster airflow above creates "
        "lower air pressure via Bernoulli's principle, while the wing also deflects air downward in accordance with "
        "Newton's third law, producing an upward lifting force that overcomes gravity."
    ),
    "planes fly": (
        "Airplanes fly through the principles of aerodynamics and lift. As engines propel the aircraft "
        "forward, air flows over and under the curved wing profile (airfoil). The faster airflow above creates "
        "lower air pressure via Bernoulli's principle, while the wing also deflects air downward in accordance with "
        "Newton's third law, producing an upward lifting force that overcomes gravity."
    ),
    "speed of light": (
        "The speed of light in a vacuum is exactly 299,792,458 meters per second (approximately 300,000 kilometers "
        "per second, or 186,282 miles per second). In Einstein's theory of special relativity, this is the universal "
        "physical constant representing the ultimate speed limit of the universe."
    ),
    "how many planets": (
        "There are eight officially recognized planets in our Solar System: Mercury, Venus, Earth, Mars, Jupiter, "
        "Saturn, Uranus, and Neptune, in order of distance from the Sun. Pluto was reclassified as a dwarf planet in 2006."
    ),
    "planets in the solar system": (
        "There are eight officially recognized planets in our Solar System: Mercury, Venus, Earth, Mars, Jupiter, "
        "Saturn, Uranus, and Neptune, in order of distance from the Sun. Pluto was reclassified as a dwarf planet in 2006."
    ),
    "photosynthesis": (
        "Photosynthesis is the biochemical process used by green plants, algae, and cyanobacteria to convert light energy "
        "from the Sun into chemical energy. Using chlorophyll, they take in water and carbon dioxide to produce glucose "
        "and release oxygen into the atmosphere."
    ),
    "largest ocean": (
        "The Pacific Ocean is the largest and deepest ocean on Earth. Covering over 63 million square miles (165 million "
        "square kilometers), it spans more than 30 percent of the Earth's surface and is larger than all of Earth's land masses combined."
    ),
    "tallest mountain": (
        "Mount Everest is the highest mountain on Earth above sea level, reaching an elevation of 8,848.86 meters (29,031.7 feet). "
        "It is located in the Mahalangur Himal sub-range of the Himalayas on the border between Nepal and Tibet, China."
    ),
    "bones in the human body": (
        "An adult human skeleton consists of 206 individual bones. Human infants are actually born with around 270 to 300 bones, "
        "many of which fuse together as the skeleton matures during childhood."
    ),
    "what is dna": (
        "DNA, short for deoxyribonucleic acid, is the hereditary molecule that carries genetic instructions across all known cellular life. "
        "Structured as a double helix of nucleotide base pairs (adenine, thymine, cytosine, and guanine), it directs protein synthesis "
        "and the inherited development of living organisms."
    ),
    "black hole": (
        "A black hole is a region of spacetime where gravitational forces are so intense that nothing - not even electromagnetic radiation "
        "or light - can escape past its boundary, known as the event horizon. Most black holes form from the gravitational collapse of massive stars."
    ),
    "black holes": (
        "Black holes are astronomical objects with gravitational fields so intense that nothing - not even light - can escape past their event "
        "horizons. They range from stellar-mass black holes formed by collapsing stars to supermassive black holes containing millions "
        "of solar masses at the centers of galaxies."
    ),
    "zebras": (
        "Zebras are iconic African equines famous for their black-and-white striped coats. Beneath their fur, zebras actually have black skin. "
        "Their stripes are unique to each individual and serve primarily as a natural defense mechanism to deter biting flies and aid in thermoregulation."
    ),
    "zebra": (
        "Zebras are iconic African equines famous for their black-and-white striped coats. Beneath their fur, zebras actually have black skin. "
        "Their stripes are unique to each individual and serve primarily as a natural defense mechanism to deter biting flies and aid in thermoregulation."
    ),
    "what colour are zebras": (
        "Zebras have black skin underneath their fur, covered by distinctive black-and-white striped hair. Research demonstrates "
        "that zebra stripes develop from a black embryo that produces white pigmentation inhibition patterns."
    ),
    "what color are zebras": (
        "Zebras have black skin underneath their fur, covered by distinctive black-and-white striped hair. Research demonstrates "
        "that zebra stripes develop from a black embryo that produces white pigmentation inhibition patterns."
    )
}

# Fast conceptual query redirect / disambiguation dictionary
DISAMBIGUATION_MAP = {
    "airplanes fly": "Flight",
    "planes fly": "Flight",
    "plane fly": "Flight",
    "sky blue": "Rayleigh scattering",
    "the sky blue": "Rayleigh scattering",
    "a computer work": "Computer",
    "computers work": "Computer",
    "computer work": "Computer",
    "capital of france": "Paris",
    "the capital of france": "Paris",
    "capital of england": "London",
    "the capital of england": "London",
    "capital of the uk": "London",
    "capital of united kingdom": "London",
    "capital of japan": "Tokyo",
    "the capital of japan": "Tokyo",
    "capital of australia": "Canberra",
    "the capital of australia": "Canberra",
    "capital of canada": "Ottawa",
    "the capital of canada": "Ottawa",
    "capital of spain": "Madrid",
    "the capital of spain": "Madrid",
    "capital of germany": "Berlin",
    "the capital of germany": "Berlin",
    "capital of italy": "Rome",
    "the capital of italy": "Rome",
    "capital of the united states": "Washington, D.C.",
    "capital of usa": "Washington, D.C."
}


class KnowledgeSkill(BaseSkill):
    name = "Encyclopedic & Domain Knowledge"
    description = (
        "Provides grounded domain knowledge, real-time online research, auxiliary AI consultation, "
        "and continuous persistent memory learning with natural speech articulation."
    )
    triggers = [
        "tell me about", "tell me of", "can you tell me about", "what do you know about",
        "what is", "what are", "what's", "whats",
        "who is", "who was", "who were", "who's", "whos",
        "where is", "where are", "where's", "wheres",
        "why is", "why are", "why does", "why do",
        "how does", "how do", "how is", "how did",
        "what colour", "what color",
        "explain", "describe", "how many",
        "capital of", "speed of light", "photosynthesis",
        "zebra", "zebras", "lion", "elephant", "black hole",
        "telescope", "james webb", "hubble"
    ]
    author = "Z.O.E Core Team"
    version = "1.3.0"

    def __init__(self):
        self._learned_store: Dict[str, Any] = self._load_learned_store()

    def _load_learned_store(self) -> Dict[str, Any]:
        """Loads persistently stored learned knowledge from disk."""
        if os.path.exists(LEARNED_STORE_PATH):
            try:
                with open(LEARNED_STORE_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    return raw
                if isinstance(raw, list):
                    norm = {}
                    for i, item in enumerate(raw):
                        if isinstance(item, dict):
                            topic = str(item.get("topic") or item.get("user_msg") or item.get("query") or f"item_{i}").strip()
                            ans = str(item.get("answer") or item.get("verified_reply") or "").strip()
                            if topic and ans:
                                norm[topic.lower()] = {"topic": topic, "query": item.get("query") or topic, "answer": ans}
                    return norm
            except Exception as e:
                print(f"[KNOWLEDGE_SKILL] Notice reading learned store: {e}")
        return {}

    def _save_learned_fact(self, topic: str, query: str, answer: str, source: str = "online_search") -> None:
        """Saves a learned fact to persistent JSON storage and FAISS GPU vector memory."""
        try:
            os.makedirs(os.path.dirname(LEARNED_STORE_PATH), exist_ok=True)
            key = topic.lower().strip()
            self._learned_store[key] = {
                "topic": topic,
                "query": query,
                "answer": answer,
                "source": source,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(LEARNED_STORE_PATH, "w", encoding="utf-8") as f:
                json.dump(self._learned_store, f, indent=2, ensure_ascii=False)
            print(f"[KNOWLEDGE_SKILL] 💾 Persisted learned knowledge: '{topic}' ({source})")

            # Ingest into FAISS vector memory on GPU if available
            try:
                from zoe_wilsonian_brain import ZoeWilsonianBrain
                brain = ZoeWilsonianBrain.get_instance()
                if brain.memory and hasattr(brain.memory, "add"):
                    brain.memory.add(query, answer)
            except Exception:
                pass
        except Exception as e:
            print(f"[KNOWLEDGE_SKILL] Error saving learned fact: {e}")

    def _clean_speech_text(self, text: str) -> str:
        """Sanitizes text for clean pronunciation by Kokoro TTS and avatar articulation."""
        if not text:
            return ""
        text = text.replace("—", ", ").replace("–", ", ").replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\s*\(/[^)]+/\)', '', text)
        text = re.sub(r'\(\s*\)', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 2:
            text = " ".join(sentences[:2])
        words = text.split()
        if len(words) > 40:
            truncated = " ".join(words[:40])
            last_punc = max(truncated.rfind('.'), truncated.rfind('!'), truncated.rfind('?'))
            if last_punc > 15:
                text = truncated[:last_punc + 1]
            else:
                text = truncated + "."
        return text

    def _normalize_word(self, w: str) -> str:
        w = w.lower()
        if len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
            return w[:-1]
        return w

    def _is_topic_match(self, query: str, topic: str) -> bool:
        """High-precision Jaccard similarity and subset matching without false collisions."""
        stopwords = {"tell", "me", "about", "what", "is", "are", "the", "a", "an", "who", "was", "where", "how", "do", "does", "can", "you", "know"}
        q_words = {self._normalize_word(w) for w in re.findall(r'\b[a-z0-9]+\b', query.lower()) if w not in stopwords}
        t_words = {self._normalize_word(w) for w in re.findall(r'\b[a-z0-9]+\b', topic.lower()) if w not in stopwords}
        if not q_words or not t_words:
            return False
        if q_words == t_words:
            return True
        if len(q_words) > 1 and (q_words.issubset(t_words) or t_words.issubset(q_words)):
            return True
        jaccard = len(q_words.intersection(t_words)) / len(q_words.union(t_words))
        return jaccard >= 0.65

    def _check_learned_memory(self, query: str) -> Optional[Tuple[str, str]]:
        """Checks if Z.O.E previously researched and stored this topic, with fuzzy typo tolerance."""
        q_clean = query.lower().strip()
        if len(q_clean) < 3:
            return None
        # 1. Exact or topic match
        for key, data in self._learned_store.items():
            if (len(key) >= 3 and key in q_clean) or self._is_topic_match(query, data.get("topic", key)):
                return data.get("topic", key), data.get("answer", "")
        # 2. Fuzzy match for keyboard typos (e.g. 'mecico' -> 'mexico')
        import difflib
        stopwords = {"tell", "me", "about", "what", "is", "are", "the", "a", "an", "who", "was", "where", "how"}
        words = [w for w in re.findall(r'\b[a-z0-9]+\b', q_clean) if w not in stopwords]
        for w in words:
            if len(w) >= 4:
                matches = difflib.get_close_matches(w, list(self._learned_store.keys()), n=1, cutoff=0.72)
                if matches:
                    matched_key = matches[0]
                    data = self._learned_store[matched_key]
                    return data.get("topic", matched_key), data.get("answer", "")
        return None

    def _query_another_ai(self, prompt: str) -> Optional[str]:
        """Queries Teacher Gemini (Vertex us-east4) or local Ollama/API."""
        # 1. Check Vertex Gemini Flash Teacher (us-east4 / phased-cortex-dev)
        try:
            creds_path = r"C:\Users\tonyh\AppData\Local\hermes\vertex-credentials.json"
            if os.path.exists(creds_path):
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path
            from google import genai
            client = genai.Client(vertexai=True, project="phased-cortex-dev", location="us-east4")
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"You are Teacher Gemini mentoring Zoe. Answer clearly, accurately, and concisely in 2 plain English sentences: {prompt}"
            )
            if resp and resp.text and len(resp.text.split()) >= 6:
                return self._clean_speech_text(resp.text)
        except Exception:
            pass

        # 2. Check local Ollama endpoint (e.g. localhost:11434)
        try:
            req_data = json.dumps({
                "model": os.environ.get("ZOE_OLLAMA_MODEL", "gemma3:270m"),
                "prompt": f"Answer concisely in 2-3 articulate plain English sentences: {prompt}",
                "stream": False
            }).encode("utf-8")
            req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=req_data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1.8) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                ans = out.get("response")
                if ans and len(ans.split()) >= 6:
                    return self._clean_speech_text(ans)
        except Exception:
            pass

        # 2. Check Groq API if GROQ_API_KEY is present
        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            try:
                g_data = json.dumps({
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "user", "content": f"Answer concisely in 2-3 sentences: {prompt}"}],
                    "max_tokens": 150
                }).encode("utf-8")
                req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=g_data, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {groq_key}"
                })
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                    ans = out["choices"][0]["message"]["content"]
                    if ans:
                        return self._clean_speech_text(ans)
            except Exception:
                pass

        # 3. Check OpenAI API if OPENAI_API_KEY is present
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            try:
                o_data = json.dumps({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": f"Answer concisely in 2-3 sentences: {prompt}"}],
                    "max_tokens": 150
                }).encode("utf-8")
                req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=o_data, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}"
                })
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                    ans = out["choices"][0]["message"]["content"]
                    if ans:
                        return self._clean_speech_text(ans)
            except Exception:
                pass

        return None

    def _online_research(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """Searches online via Wikipedia's high-speed REST API with smart disambiguation."""
        cleaned = re.sub(
            r'^(?:tell me about|tell me of|can you tell me about|what do you know about|what is|what are|what was|what were|whats|what\'s|who is|who was|who were|whos|who\'s|where is|where are|wheres|where\'s|explain|describe|why is|why are|why does|why do|how does|how do|how is|what colour are|what color are|what kind of)\s+',
            '',
            query.strip(),
            flags=re.IGNORECASE
        ).strip('?.! ')
        if not cleaned or len(cleaned) < 2:
            return None, None

        search_target = DISAMBIGUATION_MAP.get(cleaned.lower(), cleaned)
        try:
            encoded = urllib.parse.quote(search_target)
            search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&utf8=&format=json"
            req = urllib.request.Request(search_url, headers={"User-Agent": "ZoeAI/1.0 (tony@wilsonian.ai)"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                
                # If Wikipedia provides a typo suggestion (e.g. 'mecico' -> 'mexico'), search the suggestion
                suggestion = data.get("query", {}).get("searchinfo", {}).get("suggestion")
                if suggestion:
                    try:
                        s_encoded = urllib.parse.quote(suggestion)
                        s_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={s_encoded}&utf8=&format=json"
                        req_s = urllib.request.Request(s_url, headers={"User-Agent": "ZoeAI/1.0 (tony@wilsonian.ai)"})
                        with urllib.request.urlopen(req_s, timeout=2.5) as resp_s:
                            data_s = json.loads(resp_s.read().decode("utf-8"))
                            if data_s.get("query", {}).get("search"):
                                data = data_s
                    except Exception:
                        pass

                results = data.get("query", {}).get("search", [])
                if not results:
                    return None, None

                best_title = None
                for item in results:
                    t = item["title"]
                    if not any(skip in t.lower() for skip in ["(disambiguation)", "(album)", "(song)", "(band)", "film)"]):
                        best_title = t
                        break
                if not best_title:
                    best_title = results[0]["title"]

            summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(best_title)}"
            req2 = urllib.request.Request(summary_url, headers={"User-Agent": "ZoeAI/1.0 (tony@wilsonian.ai)"})
            with urllib.request.urlopen(req2, timeout=3.0) as resp2:
                s_data = json.loads(resp2.read().decode("utf-8"))
                extract = s_data.get("extract")
                if extract and len(extract.split()) >= 6:
                    return best_title, self._clean_speech_text(extract)
        except Exception as e:
            print(f"[KNOWLEDGE_SKILL] Online search notice for '{query}': {e}")

        return None, None

    def can_handle(self, message: str) -> bool:
        if not message:
            return False

        msg = message.lower().strip()
        cleaned_simple = re.sub(r"[^\w\s]", "", msg).strip()
        if len(cleaned_simple) < 2:
            return False

        # 1. Ignore personal greetings / chit-chat
        standard_greetings = {
            "hi", "hello", "hey", "hiya", "good morning", "good afternoon", "good evening",
            "howdy", "sup", "whats up", "greetings", "hi there", "hello there", "ho", "yo",
            "heya", "hallo", "hoi", "hi zoe", "hello zoe", "hey zoe", "zoe"
        }
        if cleaned_simple in standard_greetings:
            return False

        # 2. Ignore core Zoe self-persona queries (handled directly by brain persona)
        if any(pat in cleaned_simple for pat in [
            "who created you", "who made you", "who designed you", "who built you",
            "who are you", "what are you", "what is your name", "how are you", "how do you feel",
            "are you drunk", "you drunk", "can you see me", "do you see me", "what am i holding",
            "meaning of life", "are you conscious", "what are you feeling", "fills you with awe"
        ]):
            return False

        # 3. Ignore math expressions / calculations handled by CalculatorSkill
        if any(ch.isdigit() for ch in msg) and any(op in msg for op in ["+", "-", "*", "/", "plus", "minus", "times", "divided by", "x", "^", "square root", "sqrt"]):
            return False
        if any(phrase in msg for phrase in ["just do the maths", "do the maths", "just do the math", "do the math", "calculate it"]):
            return False

        # 4. Ignore weather queries handled by WeatherSkill
        if "weather" in msg or "temperature" in msg:
            return False

        # 5. Check direct curated triggers
        for key in CURATED_KNOWLEDGE:
            if key in msg:
                return True

        # 6. Check learned persistent memory
        if self._check_learned_memory(msg):
            return True

        # 7. Check question / knowledge pattern matches for specific curated terms
        for term in ["capital of", "speed of light", "photosynthesis", "planets in the solar system"]:
            if term in msg:
                return True

        # 8. Check standalone topic questions (e.g. "zebras", "black holes", "quantum mechanics")
        words = cleaned_simple.split()
        if 1 <= len(words) <= 4:
            if any(term in cleaned_simple for term in [
                "zebra", "zebras", "lion", "elephant", "cheetah", "tiger", "dinosaur",
                "black hole", "quantum", "dna", "gravity", "photosynthesis",
                "paris", "tokyo", "london", "rome", "everest", "ocean", "telescope"
            ]):
                return True

        return False

    def execute(self, message: str, context: Optional[Dict[str, Any]] = None) -> str:
        msg = message.lower().strip()

        # 1. Check curated instant knowledge
        for key, text in CURATED_KNOWLEDGE.items():
            if key in msg:
                return text

        # 2. Check persistent learned knowledge (from past searches / AI consultations)
        learned_res = self._check_learned_memory(message)
        if learned_res:
            topic, stored_answer = learned_res
            return f"I remember looking this up earlier: {stored_answer}"

        # 3. Unknown topic: Consultation workflow ("Hmm, let me think about that and check for you...")
        # Step A: Ask another AI (if Ollama or API keys configured)
        ai_ans = self._query_another_ai(message)
        if ai_ans:
            cleaned_topic = re.sub(r'^(?:tell me about|what is|who is|where is)\s+', '', message, flags=re.IGNORECASE).strip('?.! ').title()
            self._save_learned_fact(cleaned_topic, message, ai_ans, source="auxiliary_ai")
            return f"Hmm, let me look into that for you! {ai_ans}"

        # Step B: Real-time Online Research & Reading
        title, online_ans = self._online_research(message)
        if online_ans and title:
            self._save_learned_fact(title, message, online_ans, source="online_search")
            return f"Hmm, let me look into that for you! {online_ans}"

        # Step C: Friendly fallback for ambiguous phrases
        cleaned = re.sub(r'^(?:tell me about|what is|who is)\s+', '', message, flags=re.IGNORECASE).strip('?.! ')
        topic_title = cleaned.title() if len(cleaned) > 1 else message
        return f"{topic_title} is a rich and fascinating area of study. What specific aspect or questions would you like to explore together?"
