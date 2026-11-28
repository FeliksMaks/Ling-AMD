"""detok.py <model.gguf> <maya-ling stdout file>: the generated ids (its 'ids:' line) as text, with the model's own
vocabulary (GPT-2 byte-level BPE: each token string maps back to bytes). Needs: pip install gguf."""
import sys
from pathlib import Path

import gguf


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    r = gguf.GGUFReader(sys.argv[1])
    f = r.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    s = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
    ids = [int(x) for x in [l for l in s.splitlines() if l.startswith("ids:")][-1][4:].split()]
    bd, out = byte_decoder(), bytearray()
    for i in ids:
        t = vocab[i]
        if t.startswith("<") and t.endswith(">") and len(t) > 2:
            out += t.encode()
            continue
        for ch in t:
            out += bytes([bd[ch]]) if ch in bd else ch.encode()
    sys.stdout.reconfigure(encoding="utf-8")
    print(out.decode("utf-8", "replace"))


if __name__ == "__main__":
    main()
