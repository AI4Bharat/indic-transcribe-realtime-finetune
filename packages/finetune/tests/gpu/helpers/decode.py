"""argv: kind(base|ckpt|nemo) family path out [spec_run_dir]. Greedy decode of fixed clips in every mode of the family."""
import sys, json, os
from indic_transcribe_finetune.compat import plugin; plugin.apply()
import torch
from nemo.collections.asr.models import EncDecMultiTaskModel
kind,family,path,out=sys.argv[1:5]
S=os.environ["ITF_SMOKE_DATA"]
if kind=="nemo":
    m=EncDecMultiTaskModel.restore_from(path,map_location="cuda")   # strict restore
else:
    m=EncDecMultiTaskModel.restore_from(os.environ["ITF_SMOKE_MODEL"],map_location="cuda")
    if kind=="ckpt":
        import yaml
        from indic_transcribe_finetune.models import itf_adapters
        run=sys.argv[5]
        a=yaml.safe_load(open(run+"/resolved_config.yaml"))["adapter"]
        itf_adapters.inject(m,{k:a[k] for k in ("dim","norm","dropout","locations")}); m.to("cuda")
        sd=torch.load(path,map_location="cpu",weights_only=True)["state_dict"] if False else torch.load(path,map_location="cpu",weights_only=False)["state_dict"]
        print(m.load_state_dict(sd,strict=True))
m.eval()
clips=[json.loads(l) for l in open(os.environ["ITF_SMOKE_VAL"])]
modes={"core":{"native":("false","false")},"flex":{"native":("false","false"),"itn":("true","false"),"romanized":("false","true")}}[family]
res={}
for mode,(itn,rom) in modes.items():
    mf="/tmp/_dec2_{os.getpid()}_{mode}.jsonl"
    with open(mf,"w") as f:
        for c in clips:
            e={"audio_filepath":c["audio_filepath"],"duration":c["duration"],"taskname":"asr","source_lang":c["lang"],"target_lang":c["lang"],"pnc":"yes","itn":itn,"text":""}
            if family=="flex": e["romanized"]=rom
            f.write(json.dumps(e)+"\n")
    with torch.no_grad(): h=m.transcribe(audio=mf,batch_size=8,return_hypotheses=True,verbose=False)
    if isinstance(h,tuple): h=h[0]
    res[mode]=[{"text":x.text,"ids":[int(i) for i in (x.y_sequence.tolist() if hasattr(x.y_sequence,"tolist") else x.y_sequence)]} for x in h]
    os.remove(mf)
json.dump(res,open(out,"w"),ensure_ascii=False)
print("decoded",{k:len(v) for k,v in res.items()})
