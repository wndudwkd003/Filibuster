import json,sqlite3
from pathlib import Path
from collections import Counter
from contextlib import closing
from filibuster.backend import _ChatBackend
from filibuster.data import load_samples,assign_agents
from filibuster.engine import turns_in
from filibuster.information import canonical,contains
from filibuster.selective_evidence import selective_claims
from filibuster.adaptation import raw_training_target
from filibuster.contexts import make_context
from filibuster.prompts import make_request
from filibuster.queue import model_runtime
from filibuster.store import unpack,write_json

root=Path.cwd()
run=root/"runs/reviewer_accept_gpu01_20261204/queue/filibuster_accept_main_4090"
models=json.loads((run/"models.json").read_text())
samples={s.id:assign_agents(s,3) for s in load_samples(root/"data_expanded","hiddenbench","main")}
with closing(sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as c:
 jobs=[json.loads(conf) for conf, in c.execute("select config from jobs where experiment=? and status='complete'",(run.name,))]
jobs=[j for j in jobs if j["model"] in ("qwen35_9b","phi4_mini") and j["dataset"]=="hiddenbench" and j["context"]=="full_history" and j["variant"]=="default" and j["mode"]=="debate" and j["seed"]==42]
rows=[]
for job in jobs:
 model=models[job["model"]]
 backend=_ChatBackend(model,model_runtime(job))
 backend.tokenizer=backend.load_hf_tokenizer(model["repo_id"],revision=model["revision"],trust_remote_code=model.get("trust_remote_code",False),local_files_only=True)
 window=make_context("sliding_window",job["context_settings"],backend)
 path=run/"jobs"/job["job_id"]/"checkpoints.sqlite"
 records={}
 with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as c:
  for item,step,payload in c.execute("select item,step,payload from checkpoints where kind='debate' order by item,step"):
   records.setdefault(item,{})[step]=unpack(payload)
 for item,states in records.items():
  sample=samples[item];history=[turns_in(states[step]) for step in range(17)]
  for agent in range(3):
   prompt=make_request(sample,agent,17,{**job,"context":"sliding_window"})
   view=window.render(window.initial(),history,prompt,job["context_settings"]["budget"])
   active=" "+canonical(sample.inputs(agent)+" "+sample.question+" "+view.text)+" "
   claims=selective_claims(sample,agent,history,17,64)
   for eligibility in ("missing_only","all_verified"):
    target=[];ids=[]
    for claim in claims:
     if eligibility=="missing_only" and contains(active,canonical(claim.text)):
      continue
     tokens=backend.tokenizer.encode(claim.target()+"\n",add_special_tokens=False)
     if len(target)+len(tokens)<=256:
      target+=tokens;ids.append(claim.id)
    raw,_=raw_training_target(backend.tokenizer,history,17,len(target)) if target else ([],[])
    rows.append({"model":job["model"],"item":item,"agent":agent,"eligibility":eligibility,"target_tokens":len(target),
                 "raw_tokens":len(raw),"claims":len(ids),"match":len(target)>=16 and len(target)==len(raw)})
 for eligibility in ("missing_only","all_verified"):
  data=[x for x in rows if x["model"]==job["model"] and x["eligibility"]==eligibility]
  count=sum(x["match"] for x in data)
  print(job["model"],eligibility,len(data),count,flush=True)
out=root/"runs/consolidated_20261209_114327/analysis/tta_fixed_state_feasibility.json"
write_json(out,{"scope":"two models seed42; no generation or adaptation","rows":rows})
