"""argv: family ckpt out.json -- only adapter params changed vs base, all finite."""
import sys, json, os, torch
from indic_transcribe_finetune.export.nemo_export import nemo_state_dict
fam,ck,out=sys.argv[1:4]
base=nemo_state_dict(os.environ["ITF_SMOKE_MODEL"])
sd=torch.load(ck,map_location="cpu",weights_only=False)["state_dict"]
ad=[k for k in sd if ".adapter_layer." in k]
changed_base=[k for k in base if k in sd and not torch.equal(base[k].float(),sd[k].float())]
missing=[k for k in base if k not in sd]; extra=[k for k in sd if k not in base and k not in ad]
ad_changed=[k for k in ad if float(sd[k].float().abs().sum())>0 and (k.endswith("up.weight") or k.endswith("up.bias"))]
finite=all(bool(torch.isfinite(v.float()).all()) for v in sd.values() if v.is_floating_point())
r={"n_base":len(base),"n_adapter_keys":len(ad),"changed_base_keys":changed_base[:10],"n_changed_base":len(changed_base),"missing":missing[:5],"extra_non_adapter":extra[:5],
   "adapter_up_nonzero_tensors":len(ad_changed),"all_finite":finite}
r["PASS_only_adapters_changed"]=len(changed_base)==0 and not missing and not extra and len(ad_changed)>0 and finite
json.dump(r,open(out,"w"),indent=1); print(r)
