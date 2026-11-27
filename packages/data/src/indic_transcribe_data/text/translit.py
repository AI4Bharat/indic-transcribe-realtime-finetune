"""Opt-in transliteration of Latin words in non-English realtime rows. Nothing is bundled: the user supplies the text.

Two ways, both re-validated by the same normaliser and gates as any other target:

* a manifest column (``columns: {transliterated: <name>}``, default names ``text_native`` / ``text_transliterated``) that
  holds the whole transcript with the Latin words already written in the language's own script;
* ``text.transliteration.command``: the argv of a user program. It is started once per worker and spoken to in JSON
  lines: one request ``{"id", "lang", "text"}`` per line on stdin, one reply ``{"id", "text"}`` per line on stdout, in
  order (flush after every reply). The reply MUST echo the request's ``id``. The program must print nothing else on
  stdout (use stderr for logs), and must exit at end of input: a worker that stops on an error elsewhere may not get
  to kill it, so closing its stdin is the signal. It is restarted per chunk of rows, so the first reply of a chunk
  includes the program's start-up time and counts against ``timeout_sec``.

The pairing of reply and row is never guessed. A reply with a missing or different ``id``, a line that is not JSON, a
reply that does not arrive within ``text.transliteration.timeout_sec``, output that is not UTF-8, a program that exits,
or lines left unread at the end are all a ``TransliterationError``: the stage fails, nothing is packed.

A supplied transliteration is accepted only if it has no Latin letters left, keeps every word of the original that had
no Latin, in order, and adds words only where a Latin word stood (at most ``MAX_WORDS_PER_LATIN_WORD`` each, or one per
letter of an all-capital acronym such as ``IIT``). Otherwise
the row is quarantined (``transliteration_rejected``) with the original text.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import queue
import subprocess
import threading
from pathlib import Path

from .realtime import has_latin

MAX_WORDS_PER_LATIN_WORD = 2   # 'whatsapp' may become two words; more is treated as rewriting
_EOF = object()


class TransliterationError(RuntimeError):
    """The user command could not be started, died, timed out, or broke the line protocol. Always fatal for the stage."""


def command_provenance_digest(argv: list[str]) -> str:
    """PROVENANCE ONLY: sha256 of the argv plus the bytes of every argv entry that is an existing file.

    It is recorded in the attestation and identifies the command as written; it is not a binding of the transliterator's
    behaviour. It does NOT change when a module the program imports, a program found on PATH (``python -m pkg``, a bare
    executable name), or a model or table loaded by a default path or an environment variable changes. The cache key
    and the attestation therefore rely on the user's ``text.transliteration.version`` for that."""
    h = hashlib.sha256(json.dumps(argv).encode())
    for a in argv:
        p = Path(a)
        if p.is_file():
            h.update(b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


class CommandTransliterator:
    def __init__(self, argv: list[str], timeout_sec: float = 60.0):
        self.argv, self.timeout, self.proc, self.lines = list(argv), float(timeout_sec), None, None
        self.sent = self.received = 0

    def _start(self):
        try:
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)   # bytes: decoded here
        except OSError as e:
            raise TransliterationError(f"text.transliteration.command could not be started ({self.argv[0]!r}): {e}") from None
        self.lines = queue.Queue()

        def pump(stream, q):
            for raw in iter(stream.readline, b""):
                q.put(raw)
            q.put(_EOF)
        threading.Thread(target=pump, args=(self.proc.stdout, self.lines), daemon=True).start()
        atexit.register(self.kill)

    def _fail(self, msg: str):
        self.kill()
        raise TransliterationError(f"text.transliteration.command: {msg}. Reply and row are never paired by guesswork: "
                                   "the stage stops. The program must answer every request with exactly one line "
                                   '{"id": <the request id>, "text": ...} and print nothing else on stdout.')

    def __call__(self, item_id: str, lang: str, text: str) -> str:
        if self.proc is None:
            self._start()
        elif not self.lines.empty():   # a line nobody asked for: more lines than requests so far
            self._fail(f"the program wrote more lines than requests ({self.sent} requests so far)")
        self._send((json.dumps({"id": item_id, "lang": lang, "text": text}, ensure_ascii=False) + "\n").encode("utf-8"), item_id)
        self.sent += 1
        try:
            raw = self.lines.get(timeout=self.timeout)
        except queue.Empty:
            self._fail(f"no reply for {item_id} within {self.timeout:g} s (text.transliteration.timeout_sec); "
                       "does the program flush after every reply?")
        if raw is _EOF:
            self._fail(f"the program exited (code {self.proc.poll()}) without replying for {item_id}")
        self.received += 1
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._fail(f"the reply for {item_id} is not UTF-8")
        try:
            doc = json.loads(line)
        except ValueError:
            self._fail(f"reply {self.received} is not a JSON line: {line[:120]!r}")
        if not isinstance(doc, dict) or "id" not in doc:
            self._fail(f"reply {self.received} has no 'id' (expected {item_id!r}): {line[:120]!r}")
        if doc["id"] != item_id:
            self._fail(f"reply {self.received} carries id {doc['id']!r}, expected {item_id!r} (request {self.sent})")
        if not isinstance(doc.get("text"), str):
            self._fail(f"the reply for {item_id} has no string 'text'")
        return doc["text"]

    def _send(self, data: bytes, item_id: str):
        """Write one request; a program that stops reading cannot block the stage longer than the timeout (the write runs
        in a helper thread; on timeout the program is killed, which also ends the blocked write)."""
        err: list = []

        def write():
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as e:
                err.append(e)
        w = threading.Thread(target=write, daemon=True)
        w.start()
        w.join(self.timeout)
        if w.is_alive():
            self._fail(f"could not send the request for {item_id} within {self.timeout:g} s "
                       "(text.transliteration.timeout_sec): the program is not reading its input")
        if err:
            self._fail(f"the program died ({err[0]})")

    def close(self):
        """End the program and insist that it wrote exactly one line per request."""
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        extra = 0
        while True:
            try:
                raw = self.lines.get(timeout=min(self.timeout, 10.0))
            except queue.Empty:
                break
            if raw is _EOF:
                break
            extra += 1 if raw.strip() else 0
        self.kill()
        if extra:
            raise TransliterationError(f"text.transliteration.command wrote {self.received + extra} lines for {self.sent} requests")

    def kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
            self.proc = None


def latin_word_bound(word: str) -> int:
    """Most words a supplied transliteration may write for one Latin word: one per letter for an all-capital token (an
    acronym read letter by letter: IIT becomes three words), ``MAX_WORDS_PER_LATIN_WORD`` otherwise."""
    letters = [c for c in word if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return max(len(letters), MAX_WORDS_PER_LATIN_WORD)
    return MAX_WORDS_PER_LATIN_WORD


def transliteration_problem(original: str, supplied: str) -> str | None:
    """Why a (normalised) supplied transliteration cannot replace the (normalised) original; None = acceptable.

    The words of the original that had no Latin are anchors: they must reappear unchanged and in order. Between two
    anchors the supplied text may hold words only if the original had Latin words there: at least one per Latin word,
    at most ``latin_word_bound`` each (two, or one per letter of an all-capital acronym). Every way of placing the anchors
    is tried (dynamic programming over positions), so a transliteration that happens to end with the next anchor's word is not misread. The
    bound cannot tell a real transliteration from an invented extra word inside it (``hello`` to two words passes).
    """
    if not supplied.strip():
        return "empty"
    if has_latin(supplied):
        return "still contains Latin letters"
    sup = supplied.split()
    segs, lo, hi = [], 0, 0                         # (min words, max words, anchor or None for the end)
    for w in original.split():
        if has_latin(w):
            lo, hi = lo + 1, hi + latin_word_bound(w)
            continue
        segs.append((lo, hi, w))
        lo = hi = 0
    segs.append((lo, hi, None))
    reach = {0}                                     # positions in sup where the next segment may start
    for lo, hi, anchor in segs:                     # every placement is kept (no greedy choice), iteratively
        if anchor is None:
            reach = {p for p in reach if lo <= len(sup) - p <= hi}
        else:
            reach = {p + n + 1 for p in reach for n in range(lo, hi + 1) if p + n < len(sup) and sup[p + n] == anchor}
        if not reach:
            break
    if reach:
        return None
    missing = [w for _, _, w in segs if w is not None and w not in sup]
    if missing:
        return f"changed or dropped a word that had no Latin ({missing[0]!r})"
    return ("words do not line up with the original: a word without Latin moved, words were added where no Latin word "
            "stood, a Latin word was left unwritten, or more words were written for one Latin word than allowed "
            f"({MAX_WORDS_PER_LATIN_WORD}, or one per letter of an all-capital acronym)")
