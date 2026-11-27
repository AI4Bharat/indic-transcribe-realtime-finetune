"""TTS-free synthetic short-form corpus: voiced-looking harmonic bursts + low noise, with real-language sentences.
Only for tests and smoke runs; carries no speech content. Fully deterministic for a given seed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

SENTENCES = {
    "hi": ["आज मौसम बहुत अच्छा है.", "मैं कल बाजार जाऊंगा और फल खरीदूंगा.", "यह किताब मेरे दोस्त ने मुझे दी थी."],
    "bn": ["আমি আজ সকালে বাজারে গিয়েছিলাম.", "আমার বন্ধু কাল আমাদের বাড়িতে আসবে."],
    "ta": ["நான் இன்று காலை சந்தைக்குச் சென்றேன்.", "எங்கள் பள்ளி நாளை திறக்கும்."],
    "mr": ["आज हवामान खूप चांगले आहे.", "मी काल बाजारात गेलो होतो."],
    "te": ["నేను ఈ రోజు ఉదయం బజారుకు వెళ్లాను."],
    "gu": ["આજે હવામાન ખૂબ સારું છે."],
    "ur": ["آج موسم بہت اچھا ہے.", "میں کل بازار جاؤں گا."],
    "en": ["The weather is very nice today.", "I will go to the market tomorrow morning."],
    "kn": ["ನಾನು ಇಂದು ಬೆಳಿಗ್ಗೆ ಮಾರುಕಟ್ಟೆಗೆ ಹೋದೆ."],
    "ml": ["ഞാൻ ഇന്ന് രാവിലെ ചന്തയിൽ പോയി."],
}


def synth_speechlike(duration: float, rng: np.random.Generator, sr: int = 16000, level: float = 0.3) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6.28))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k for k in range(1, 12))
    for fc in (700.0, 1200.0, 2600.0):                       # crude formant emphasis
        sig = sig + 0.4 * np.sin(2 * np.pi * fc * t) * np.sin(phase)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.5 * t + rng.uniform(0, 6.28))
    env = np.clip(env, 0.05, 1.0) ** 1.5
    lead, tail = int(0.25 * sr), int(0.25 * sr)
    gate = np.ones(n)
    gate[:lead] = 0.0
    gate[n - tail:] = 0.0
    x = sig * env * gate
    x = x / (np.abs(x).max() + 1e-9) * level
    x += rng.normal(0, 0.0015, n)
    return x.astype(np.float64)


def write_wav(path: Path, x: np.ndarray, sr: int = 16000, subtype: str = "PCM_16") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype=subtype)


def write_corpus(out: str | Path, n: int = 12, seed: int = 7, model: str = "core", langs=None, backhalf: bool = True) -> dict:
    from indic_transcribe_contracts.tokenizer_lock import find_assets_dir
    out = Path(out)
    rng = np.random.default_rng(seed)
    langs = langs or sorted(SENTENCES)
    rows = []
    for i in range(n):
        lang = langs[i % len(langs)]
        text = SENTENCES[lang][(i // len(langs)) % len(SENTENCES[lang])]
        dur = max(2.5, len(text) / 9.0)
        sr = (16000, 16000, 22050, 8000, 44100)[i % 5]
        x = synth_speechlike(dur, rng, sr=sr)
        fn = f"audio/clip{i:04d}.wav"
        write_wav(out / fn, x, sr)
        rows.append({"id": f"utt{i:04d}", "audio_filepath": fn, "text": text, "lang": lang,
                     "speaker_id": f"spk{i % 4}", "duration": round(len(x) / sr, 3)})
    # a manifest per language: a recipe source covers exactly one language
    by_lang: dict[str, list] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    sources = []
    for lang, rr in sorted(by_lang.items()):
        mp = out / f"manifest_{lang}.jsonl"
        mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rr) + "\n", encoding="utf-8")
        sources.append({"id": f"synth_{lang}", "format": "jsonl", "path": str(mp), "audio_root": str(out), "language": lang,
                        "license_id": "CC0-1.0", "redistribution_allowed": True})
    tok = find_assets_dir(model)
    recipe = default_recipe_doc(name=f"synth-{model}", sources=sources, tokenizer_path=str(tok) if tok else None,
                                model=model, backhalf=backhalf)
    import yaml
    rp = out / "recipe.yaml"
    rp.write_text(yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))
    return {"n": n, "recipe": str(rp), "sources": sources}


def default_recipe_doc(name: str, sources: list, tokenizer_path: str | None, model: str = "core", backhalf: bool = False, **run_over) -> dict:
    text_stage = "RealtimeTextNormalizer" if model == "realtime" else "ScriptAwareNormalizer"
    doc = {
        "schema_version": "itdb.pipeline/v1",
        "run": {"name": name, "seed": 1729, "chunk_size": 4, **run_over},
        "models": {"tokenizer": ({"path": tokenizer_path, "model": model, "require_zero_unk": True} if tokenizer_path
                                  else {"model": model, "require_zero_unk": True})},
        "sources": sources,
        "processors": [
            {"id": "ingest", "_target_": "itdb.processors.Ingest"},
            {"id": "audio_canonicalize", "_target_": "itdb.processors.AudioCanonicalizer"},
            {"id": "text_normalize", "_target_": f"itdb.processors.{text_stage}"},
            {"id": "qa_score", "_target_": "itdb.processors.QualityGate"},
            {"id": "finalize", "_target_": "itdb.processors.Finalize"},
        ],
    }
    if backhalf:   # whole pipeline: dedup, split, mix, pack, read-back, report, attestation
        doc["processors"].append({"id": "backhalf", "_target_": "itdb.processors.BackHalf"})
        # core/flex: decoder max_sequence_length 1024 - 10-token prompt - EOS; realtime: the training dataset drops rows above 1000
        doc["text"] = {"max_tokens": 1000 if model == "realtime" else 1013}
    return doc
