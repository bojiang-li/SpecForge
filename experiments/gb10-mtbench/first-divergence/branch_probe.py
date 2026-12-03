"""Trace the first divergent greedy choice on a fixed set of public, identical inputs."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request,urlopen

root=Path("/job");arm=sys.argv[1]
cases=json.loads((root/"selected.json").read_text())
def call(path,payload=None):
    request=Request("http://localhost:8435/"+path,data=None if payload is None else json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=240) as response:
        assert response.status==200
        raw=response.read()
        return json.loads(raw) if path=="generate" else None
def emit(path,data):
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(data,indent=2)+"\n")
def digest(ids):return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
saved=root/(arm+"-greedy.json")
if saved.exists():
    generated=json.loads(saved.read_bytes())
    assert generated.keys()==cases.keys()
else:
    generated={}
    for pid,c in cases.items():
        call("flush_cache")
        reply=call("generate",{"text":c["text"],"sampling_params":c["sampling_params"]})
        ids=reply["output_ids"];meta=reply["meta_info"]
        assert meta["prompt_tokens"]==len(c["input_ids"])
        assert ids and 0<len(ids)<=1024
        generated[pid]={"output_ids":ids,"output_sha256":digest(ids),"matches_earlier":digest(ids)==c["observed"][arm]["output_ids_sha256"],
                        "completion_tokens":meta["completion_tokens"],"finish_reason":meta["finish_reason"],"spec_verify_count":meta.get("spec_verify_ct"),
                        "spec_accept_length":meta.get("spec_accept_length")}
    emit(root/(arm+"-greedy.json"),generated)
if arm!="target":sys.exit(0)
drafts={name:json.loads((root/(name+"-greedy.json")).read_text()) for name in ("dflash","eagle")}
probes={}
for pid,c in cases.items():
    baseline=generated[pid]["output_ids"]
    probes[pid]={}
    by_position={}
    for algorithm,rows in drafts.items():
        cat=rows[pid]["output_ids"]
        pos=next((i for i,(a,b) in enumerate(zip(baseline,cat)) if a!=b),None)
        if pos is None:
            probes[pid][algorithm]={"status":"identical" if baseline==cat else "one_output_is_prefix","shared_ids":min(len(baseline),len(cat))}
            continue
        by_position.setdefault(pos,[]).append((algorithm,cat[pos]))
    for pos,rival in sorted(by_position.items()):
        choices=sorted({baseline[pos],*(other for _,other in rival)})
        raw_result=root/f"condition-{pid}-{pos}.json"
        if raw_result.exists():
            result=json.loads(raw_result.read_bytes())
        else:
            call("flush_cache")
            result=call("generate",{"input_ids":c["input_ids"]+baseline[:pos],"sampling_params":dict(c["sampling_params"],max_new_tokens=1),
                                    "return_logprob":True,"top_logprobs_num":8,"token_ids_logprob":choices,"return_text_in_logprobs":False})
            keep=("prompt_tokens","output_top_logprobs","output_token_ids_logprobs","output_token_ids_logprob")
            compact={"output_ids":result.get("output_ids",[]),"meta_info":{k:result["meta_info"][k] for k in keep if k in result["meta_info"]}}
            emit(raw_result,compact)
        meta=result["meta_info"]
        assert meta["prompt_tokens"]==len(c["input_ids"])+pos
        tops=meta["output_top_logprobs"][0]
        supplied=meta.get("output_token_ids_logprobs") or meta.get("output_token_ids_logprob")
        lookup={int(x[1]):x[0] for x in (supplied[0] if supplied else [])}
        lookup.update({int(x[1]):x[0] for x in tops})
        ranked=[int(x[1]) for x in tops]
        for algorithm,other in rival:
            target_id=baseline[pos]
            gap=(lookup[target_id]-lookup[other]) if target_id in lookup and other in lookup else None
            probes[pid][algorithm]={"status":"different","shared_ids":pos,"original_target_choice":target_id,"draft_mode_choice":other,
                "cold_target_choice":result["output_ids"][0] if result["output_ids"] else ranked[0],
                "cold_target_logprob_advantage_over_draft":gap,"target_rank_top8":ranked.index(target_id)+1 if target_id in ranked else None,
                "draft_rank_top8":ranked.index(other)+1 if other in ranked else None}
    print(pid,probes[pid],flush=True)
emit(root/"conditional-comparison.json",probes)
