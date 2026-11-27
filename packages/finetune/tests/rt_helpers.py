"""Fakes for the realtime unit tests: a trimmed copy of the released model config and a tiny .nemo around it."""
import copy
import io
import tarfile

import yaml

from indic_transcribe_finetune.realtime import registry as R


def rt_config() -> dict:
    prompt = {**{f"x{i}": i for i in (1, 2, 3)}, "auto": 101, **R.PROMPT_INDEX}
    ds = {"use_lhotse": True, "prompt_dictionary": prompt, "num_prompts": 128, "subsampling_factor": 8,
          "lang_field": "target_lang", "prompt_mode_field": "prompt_mode", "default_prompt_mode": "langID",
          "unified_auto_ratio": 1.0}
    ms = {"multisoftmax": True, "vocab_per_lang": 256, "num_langs": 27}
    return {
        "target": R.TARGET, "nemo_version": "3.1.0+93b15b1f42", "sample_rate": 16000, "multisoftmax": True, "num_prompts": 128,
        "model_defaults": {"enc_hidden": 1024, "num_prompts": 128, "prompt_dictionary": prompt, "initialize_prompt_feature": True},
        "train_ds": {**ds, "manifest_filepath": "/internal/train.json", "tarred_audio_filepaths": "/internal/a.tar",
                     "is_tarred": True, "is_concat": True, "concat_sampling_technique": "temperature", "batch_size": 32,
                     "bucketing_strategy": "synced_randomized", "shuffle_n": 2048, "min_duration": 0.025, "max_duration": 30},
        "validation_ds": {**ds, "manifest_filepath": None, "batch_size": 2, "use_start_end_token": True},
        "tokenizer": {"type": "agg", "langs": {l: {"dir": f"tokenizers/{l}", "type": "bpe",
                                                   "model_path": f"nemo:{i:032x}_tokenizer.model"} for i, l in enumerate(R.LANGUAGES)}},
        "preprocessor": {"features": 128, "normalize": "NA"},
        "spec_augment": {"_target_": "nemo.collections.asr.modules.SpectrogramAugmentation", "freq_masks": 2, "time_masks": 10,
                         "freq_width": 27, "time_width": 0.05},
        "encoder": {"_target_": "nemo.collections.asr.modules.ConformerEncoder", "n_layers": 24, "d_model": 1024,
                    "att_context_size": [list(c) for c in R.ATT_CONTEXT_SIZES], "att_context_style": "chunked_limited"},
        "decoder": {"_target_": "nemo.collections.asr.modules.RNNTDecoder", "vocab_size": 6912, **ms},
        "joint": {"_target_": "nemo.collections.asr.modules.RNNTJoint", "num_classes": 6912, "fuse_loss_wer": True, **ms},
        "decoding": {"strategy": "greedy_batch", "greedy": {"max_symbols": 10, "use_cuda_graph_decoder": False}},
        "aux_ctc": {"ctc_loss_weight": 0.3, "decoder": {"_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                                                         "num_classes": 6912, **ms}},
        "loss": {"loss_name": "default", "warprnnt_numba_kwargs": {"fastemit_lambda": 0.005, "clamp": -1.0}},
        "optim": {"name": "adamw", "lr": 1.0, "sched": {"name": "NoamAnnealing", "d_model": 1024, "warmup_steps": 40000}},
    }


def tokenizer_bytes(lang: str) -> bytes:
    return f"spm-{lang}".encode()


def make_rt_nemo(path, cfg=None, weights=b"\0" * 16):
    cfg = copy.deepcopy(cfg or rt_config())
    members = {"./model_config.yaml": yaml.safe_dump(cfg, sort_keys=False).encode(), "./model_weights.ckpt": weights}
    for i, l in enumerate(R.LANGUAGES):
        members[f"./{i:032x}_tokenizer.model"] = tokenizer_bytes(l)
    with tarfile.open(path, "w") as tf:
        for n, b in members.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
    return path


def rt_sets(tmp_path, *extra):
    return ["run.name=rt1", f"run.output_dir={tmp_path / 'runs'}", "data.manifest_filepath=train.json",
            "data.validation_manifest=dev.json", "data.languages=[hi,ta]", "base_model.allow_unpinned=true",
            "base_model.sha256=null", "base_model.verify_tokenizer_lock=false", *extra]
