"""A user transliteration program for the tests: lexicon lookup, JSON lines in, JSON lines out (see text/translit.py).
Modes (argv[1]) other than "good" are deliberately broken programs."""
import json
import sys
import time

LEXICON = {"weather": "वेदर", "office": "ऑफिस", "meeting": "मीटिंग", "whatsapp": "व्हाट्स ऐप", "ok": "ओके", "thanks": "थैंक्स", "bye": "बाय"}
MODE = sys.argv[1] if len(sys.argv) > 1 else "good"
out = sys.stdout

if MODE == "banner":               # one stray line before the first reply: every reply would be one row late
    out.write(json.dumps({"text": "लोडेड मॉडल तैयार"}, ensure_ascii=False) + "\n")
    out.flush()
if MODE == "deaf":                 # never reads its input and never exits: a large request fills the pipe
    time.sleep(60)
prev = None
for n, line in enumerate(sys.stdin):
    req = json.loads(line)
    words = [LEXICON.get(w.lower(), w) for w in req["text"].split()]
    if MODE == "rewrite":          # a hook that changes the rest of the sentence must be refused
        words = ["कुछ", "और"]
    reply = {"id": req["id"], "text": " ".join(words)}
    if MODE == "noid":
        del reply["id"]
    if MODE == "shift" and prev is not None:      # answers with the previous row's id and text
        reply, prev = prev, reply
    elif MODE == "shift":
        prev = dict(reply)
    if MODE == "silent" and n == 1:
        time.sleep(30)
    if MODE == "latin1":
        out.buffer.write(b'{"id": "x", "text": "caf\xe9"}\n')
        out.flush()
        continue
    out.write(json.dumps(reply, ensure_ascii=False) + "\n")
    if MODE == "double":           # two lines for one request
        out.write(json.dumps(reply, ensure_ascii=False) + "\n")
    out.flush()
