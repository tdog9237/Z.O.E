"""
Stream-compatible encoder for the v36 pretraining corpus.

The 1.31B-token training stream (recovered\\v36_tokens_stream_RUN1_kaggle1.31B.bin) was produced
by the ORIGINAL Kaggle FractalTokenizer.encode:
  * a bigram in phrase_merges -> one phrase token
  * a word that is a plain vocab key -> that token
  * anything else -> its characters as byte tokens followed by a single '<' (id 60)
    (the "</w>" marker collapses to its first byte, b'<').

The repo's current v27_fractal_tokenizer.encode() instead maps such words to
"word</w>" / greedy sub-word ids that the model never saw during pretraining, so the
model must be prompted with THIS encoding (chat) and fine-tuned with it (SFT).
"""
import re


def encode_stream(tok, text):
    words = re.findall(r"\w+|\S", text.lower())
    vocab = tok.vocab
    phrases = tok.phrase_merges
    out = []
    i = 0
    n = len(words)
    while i < n:
        if i < n - 1:
            bigram = (words[i], words[i + 1])
            if bigram in phrases:
                out.append(vocab[phrases[bigram]])
                i += 2
                continue
        w = words[i]
        if w in vocab:
            out.append(vocab[w])
        else:
            for c in list(w) + ["</w>"]:
                out.append(vocab.get(c, vocab.get(c.encode("utf-8")[:1], 1)))
        i += 1
    return out
