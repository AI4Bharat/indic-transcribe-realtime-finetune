"""Run INSIDE a NeMo environment (``python nemo_check.py <pack_dir> <result.json> [input_cfg.yaml ...]``).

* every packed NeMo-tar family is read with NeMo's own Lhotse tarred reader (``read_cutset_from_config``, the code path
  training uses) and compared with the oracle (examples.jsonl): ids, text, language, duration, sample count, PCM hash;
* every packed SHAR family is read with NeMo's ``lhotse_shar`` reader and compared the same way;
* every cut of both must carry the fields NeMo's Canary prompt formatter reads from ``cut.custom`` (it refuses a cut
  without ``source_lang`` / ``target_lang``), with the values that belong to the row's language and mode;
* every ``input_cfg`` file given is handed to NeMo as ``input_cfg: <path>``, the way a training config does: NeMo loads
  the YAML itself. A file with relative paths is read from its own directory, a file with absolute paths from ``/``.

Stdlib + numpy + NeMo only (no itdb import, so it runs in an unmodified NeMo env)."""
import hashlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

PATH_KEYS = ("manifest_filepath", "tarred_audio_filepaths", "shar_path")
FLAGS = {"native": ("false", "false"), "itn": ("true", "false"), "romanized": ("false", "true")}   # mode -> (itn, romanized)


def main(pack_dir: str, out: str, *input_cfgs: str) -> int:
    from omegaconf import OmegaConf
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config
    import numpy as np
    import soundfile as sf
    import yaml
    pack = Path(pack_dir).resolve()
    out = str(Path(out).resolve())
    cfg_paths = [Path(c).resolve() for c in input_cfgs]
    idx = json.loads((pack / "pack_index.json").read_text(encoding="utf-8"))
    oracle = {}
    for line in (pack / "examples.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        oracle[o["example_id"]] = o
    errors, n_fam = [], 0
    seen = {"nemo_tar": set(), "shar": set()}

    def check_cut(cut, fam_key, fmt):
        custom = cut.custom or {}
        ex = custom.get("id") if fmt == "nemo_tar" else cut.id
        o = oracle.get(ex)
        if o is None:
            errors.append(f"{fam_key}: unexpected example {ex!r}")
            return None
        seen[fmt].add(ex)
        sup = cut.supervisions[0]
        if sup.text != o["text"]:
            errors.append(f"{fmt}:{ex}: text differs")
        if (sup.language or custom.get("lang")) != o["lang"]:
            errors.append(f"{fmt}:{ex}: lang differs")
        itn, rom = FLAGS[o["mode"]]
        want = {"source_lang": o.get("source_lang", o["lang"]), "target_lang": o["lang"], "taskname": "asr", "pnc": "yes",
                "itn": itn, "romanized": rom}
        got = {k: custom.get(k) for k in want}
        if got != want:
            errors.append(f"{fmt}:{ex}: cut.custom prompt fields {got} != {want}")
        # the reader hands us the member's bytes in memory: decode them directly (Lhotse's generic backend probing is very slow)
        src = cut.recording.sources[0]
        raw = src.source if src.type == "memory" else None
        if raw is None:
            errors.append(f"{fmt}:{ex}: NeMo reader did not return an in-memory member")
            return ex
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr != 16000 or pcm.ndim != 1 or cut.start != 0:
            errors.append(f"{fmt}:{ex}: not 16 kHz mono / unexpected offset")
        if len(pcm) != o["num_samples"] or abs(cut.duration - o["num_samples"] / 16000) > 1e-3:
            errors.append(f"{fmt}:{ex}: duration/samples differ")
        if hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest() != o["pcm_sha256"]:
            errors.append(f"{fmt}:{ex}: PCM differs")
        return ex

    def check_family(entry, fam_key, n_members, fmt):
        nonlocal n_fam
        n_fam += 1
        cs, tarred = read_cutset_from_config(OmegaConf.create({"input_cfg": [entry], "shuffle": False}))
        if not tarred:
            errors.append(f"{fmt}:{fam_key}: NeMo did not treat the entry as tarred (config key not recognised)")
            return
        # NeMo's tarred readers are INFINITE epoch iterators: take exactly one epoch (n_members cuts)
        ids = [check_cut(cut, fam_key, fmt) for cut in itertools.islice(cs, n_members)]
        if len(set(ids) - {None}) != n_members:
            errors.append(f"{fmt}:{fam_key}: one NeMo epoch yielded {len(set(ids) - {None})} distinct examples, expected {n_members}")

    for key, fam in sorted(idx["families"].items()):
        if "nemo_tar" in fam:
            d = pack / fam["nemo_tar"]["dir"]
            n = fam["nemo_tar"]["n_shards"]
            check_family({"type": "nemo_tarred", "manifest_filepath": f"{d}/sharded_manifests/manifest__OP_0..{n - 1}_CL_.json",
                          "tarred_audio_filepaths": f"{d}/audio__OP_0..{n - 1}_CL_.tar"}, key, fam["nemo_tar"]["n_members"], "nemo_tar")
        if "shar" in fam:
            check_family({"type": "lhotse_shar", "shar_path": str(pack / fam["shar"]["dir"])}, key, fam["shar"]["n_members"], "shar")
    for fmt, got in seen.items():
        if any(fmt in fam for fam in idx["families"].values()) and len(set(oracle) - got):
            errors.append(f"{fmt}: {len(set(oracle) - got)} oracle examples were not produced by the NeMo reader")

    # the emitted configs, loaded by NeMo itself from the path (not unwrapped or resolved here)
    cfg_report = {}
    train = {k for k, o in oracle.items() if o["split"] == "train"}
    for cfgp in cfg_paths:
        doc = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
        if not isinstance(doc, list) or not doc:
            errors.append(f"{cfgp.name}: top level is not a non-empty list, NeMo cannot iterate it as dataset groups")
            continue
        relative = any(isinstance(e.get(k), str) and not os.path.isabs(e[k]) for e in doc for k in PATH_KEYS)
        os.chdir(cfgp.parent if relative else "/")
        try:
            cs, tarred = read_cutset_from_config(OmegaConf.create({"input_cfg": str(cfgp), "shuffle": False}))
            got = [(c.custom or {}).get("id") or c.id for c in itertools.islice(cs, min(len(train), 200))]
        except Exception as exc:  # noqa: BLE001 - whatever NeMo raises on this file is the finding
            errors.append(f"{cfgp.name}: NeMo could not load it as input_cfg ({type(exc).__name__}: {str(exc)[:200]})")
            continue
        if not tarred:
            errors.append(f"{cfgp.name}: NeMo did not treat the file as a tarred source")
        if not got or not set(got) <= train:
            errors.append(f"{cfgp.name}: yielded {len(got)} cut(s), {len(set(got) - train)} of them not train examples of this pack")
        cfg_report[cfgp.name] = {"entries": len(doc), "paths": "relative" if relative else "absolute", "cuts_drawn": len(got)}

    import nemo
    Path(out).write_text(json.dumps({"ok": not errors, "nemo_version": getattr(nemo, "__version__", "?"), "families": n_fam,
                                      "examples_read": len(seen["nemo_tar"]), "shar_examples_read": len(seen["shar"]),
                                      "input_cfg": cfg_report, "errors": errors[:100], "n_errors": len(errors)}))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
