"""make_ids.py <model.gguf> <llama-tokenize.exe> <out_ids.txt> "message" [--image] [--think]
Renders one user message with Ling's own chat template (read from the GGUF) and turns it into token ids with
llama.cpp's llama-tokenize (the Windows build of maya-ling cannot run a tokenizer itself). --image puts an image
placeholder before the text (run-ling.ps1 -Image fills it); --think turns the model's thinking on.
Needs: pip install gguf jinja2."""
import argparse, subprocess, sys, tempfile
from pathlib import Path

import gguf
import jinja2

ap = argparse.ArgumentParser()
ap.add_argument("gguf"), ap.add_argument("tokenize"), ap.add_argument("out"), ap.add_argument("message")
ap.add_argument("--image", action="store_true"), ap.add_argument("--think", action="store_true")
a = ap.parse_args()
r = gguf.GGUFReader(a.gguf)
f = r.fields["tokenizer.chat_template"]
tmpl = bytes(f.parts[f.data[0]]).decode("utf-8")
content = ([{"type": "image"}] if a.image else []) + [{"type": "text", "text": a.message}]
text = jinja2.Environment().from_string(tmpl).render(messages=[{"role": "user", "content": content}],
                                                     add_generation_prompt=True, enable_thinking=a.think)
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as t:
    t.write(text)
p = subprocess.run([a.tokenize, "-m", a.gguf, "-f", t.name, "--ids", "--log-disable", "--no-bos"],
                   capture_output=True, text=True)
line = [l for l in p.stdout.splitlines() if l.startswith("[")]
if not line:
    sys.exit("llama-tokenize gave no ids:\n" + p.stderr[-800:])
Path(a.out).write_text(line[-1].strip("[] \n").replace(" ", ""), encoding="utf-8")
print(a.out, len(line[-1].split(",")), "tokens")
