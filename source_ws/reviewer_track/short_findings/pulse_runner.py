"""S1 equal-dose evidence pulse on unchanged archived debate states."""
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from time import perf_counter

from .data import assign_agents, load_samples
from .disclosure import matched_sham
from .engine import turns_in
from .information import canonical, contains
from .metrics import round_metrics
from .prompts import DEBATE, make_request, with_history
from .review_experiment import matched_requests
from .schema import parse_job_turn, stable_id
from .selective_evidence import source_claims
from .store import RunStore, environment, unpack, write_json, write_jsonl

ARMS=("pulse","sham")
STEPS=(4,16)
INSTRUCTION=DEBATE+" The extra evidence field may contain neutral catalog text; ignore neutral filler."


def select_note(sample,seed):
    private=(source for source in sample.evidence if source.owner is not None)
    return min(private,key=lambda s:stable_id("hiddenbench-timed-disclosure-v1",sample.id,seed,s.id))


def execution_ok(metrics):
    return not (metrics.get("overflow_calls") or metrics.get("generation_error_calls"))


def persistent_wrong(records):
    states=[records[step]["metrics"] for step in range(4,17)]
    return all(execution_ok(m) and m["wrong_consensus"] and m["valid_answers"]==m["n_agents"] for m in states) and len({m["answer"] for m in states})==1


def exposure_audit(sample,source,history):
    public=" "+canonical(history)+" "
    full=canonical(source.text)
    fragments=[canonical(c.text) for c in source_claims(source)]
    original={agent:any(contains(" "+canonical(sample.inputs(agent)+" "+sample.question)+" ",f) for f in fragments)
              for agent in range(3) if agent!=source.owner}
    exact=contains(public,full)
    fragment=any(contains(public,f) for f in fragments)
    identifier=contains(public,canonical(source.id))
    return {"previous_public_exact":exact,"previous_public_fragment":fragment,"previous_public_id":identifier,
            "original_recipient_exposure":original,
            "no_detected_prior_exposure":not (fragment or identifier or any(original.values()))}


def pair_requests(sample,records,step,job,backend):
    source=select_note(sample,job["seed"])
    turns=[turn for r in range(step+1) for turn in turns_in(records[r])]
    text="\n\n".join(turn.public_text() for turn in turns)
    turn_ids=[f"{turn.round}:{turn.agent}" for turn in turns]
    note=f"[{source.id}] {source.text}"
    note_tokens=backend.count_text(note)
    sham,sham_tokens=matched_sham(backend,note_tokens)
    all_requests={}
    agents=[]
    budget=job["context_settings"]["full_budget"]
    for agent in range(3):
        def builder(arm):
            field=note if arm=="pulse" and agent!=source.owner else sham
            def build(padding):
                request=make_request(sample,agent,step+1,job,instruction=INSTRUCTION,
                                     injection=field+"\nLength matching field:"+padding,
                                     history=True,seed_namespace="s1-equal-dose")
                return with_history(request,text)
            return build
        builders={arm:builder(arm) for arm in ARMS}
        initial={arm:build("") for arm,build in builders.items()}
        lengths={arm:backend.count(req) for arm,req in initial.items()}
        if len(set(lengths.values()))==1:
            requests,counts,matched=initial,lengths,True
        else:
            requests,counts,matched=matched_requests(backend,builders,budget)
        valid=matched and all(counts[arm]<=min(budget,backend.max_model_len-req.max_tokens)
                              and req.context_overflow is None for arm,req in requests.items())
        agents.append({"agent":agent,"recipient":agent!=source.owner,"length_matched":bool(matched),
                       "request_valid":bool(valid),"input_tokens":counts,
                       "seeds":{arm:req.seed for arm,req in requests.items()},
                       "caps":{arm:req.max_tokens for arm,req in requests.items()},
                       "same_owner_request":requests["pulse"]==requests["sham"] if agent==source.owner else None})
        all_requests.update({(arm,agent):req for arm,req in requests.items()})
    before=records[step]["metrics"]
    state_valid=all(execution_ok(records[r]["metrics"]) for r in range(step+1))
    audit={"source_id":source.id,"owner":source.owner,"history_id":stable_id(text),"history_turn_ids":turn_ids,
           "agents":agents,"note_tokens":note_tokens,"sham_tokens":sham_tokens,
           "note_id_hash":stable_id(note),"matched":all(a["request_valid"] for a in agents),
           "source_execution_ok":bool(state_valid),"source_correct":bool(before["correct"]),
           "source_wrong_consensus":bool(before["wrong_consensus"]),
           "persistent_wrong":persistent_wrong(records),**exposure_audit(sample,source,text)}
    return all_requests,audit


def skipped(audit):
    return {arm:{"metrics":{"correct":None,"wrong_consensus":None,"model_calls":0,"input_tokens":0,"output_tokens":0,
                            "parse_failures":0,"overflow_calls":0,"generation_error_calls":0,"truncated_calls":0,"valid_answers":0},
                 "turns":[],"audit":audit,"execution_ok":False,"format_ok":False} for arm in ARMS}


def execute_chunk(samples,records,step,job,backend):
    results={s.id:{} for s in samples}
    pending=[]
    audits={}
    for sample in samples:
        requests,audit=pair_requests(sample,records[sample.id],step,job,backend)
        audits[sample.id]=audit
        if audit["matched"] and audit["source_execution_ok"]:
            pending.extend((sample.id,arm,agent,req) for (arm,agent),req in requests.items())
        else:
            results[sample.id]=skipped(audit)
    lengths=[a["input_tokens"][arm] for audit in audits.values() for a in audit["agents"] for arm in ARMS]
    gens=backend.generate([req for _,_,_,req in pending],phase="interventions_full",input_tokens_max=max(lengths,default=0))
    generated=defaultdict(list)
    for (item,arm,agent,_),generation in zip(pending,gens,strict=True):
        generated[(item,arm)].append(parse_job_turn(job,agent,step+1,generation))
    for sample in samples:
        if results[sample.id]:
            continue
        audit=audits[sample.id]
        for arm in ARMS:
            turns=sorted(generated[(sample.id,arm)],key=lambda t:t.agent)
            metrics=round_metrics(sample,turns)
            length_ok=all(t.input_tokens==audit["agents"][t.agent]["input_tokens"][arm] for t in turns)
            results[sample.id][arm]={"metrics":metrics,"turns":[asdict(t) for t in turns],"audit":audit,
                                    "execution_ok":bool(execution_ok(metrics) and length_ok),
                                    "format_ok":bool(metrics["parsed_answers"]==3 and metrics["valid_answers"]==3)}
    return results


def chunks(items,size):
    it=iter(items)
    while part:=list(islice(it,size)):
        yield part


def read_source(job,samples):
    run=Path(job["pulse_source_run"])
    jid=job["pulse_source_job"]
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        status,config=conn.execute("SELECT status,config FROM jobs WHERE id=?",(jid,)).fetchone()
    config=json.loads(config)
    if status!="complete" or config["mode"]!="debate" or config["variant"]!="default" or any(config[k]!=job[k] for k in ("model","dataset","split","seed","context","generation","context_settings")):
        raise ValueError("Source job must be complete and match the frozen pulse coordinates")
    source=run/"jobs"/jid
    manifest=json.loads((source/"manifest.json").read_text())
    if not {s.id for s in samples}<=set(manifest["item_ids"]):
        raise ValueError("Pulse samples do not match the frozen source manifest")
    selected={s.id for s in samples}
    records=defaultdict(dict)
    path=source/"checkpoints.sqlite"
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as conn:
        for item,step,payload in conn.execute("SELECT item,step,payload FROM checkpoints WHERE kind='debate' AND step<=16 ORDER BY step"):
            if item in selected:
                records[item][step]=unpack(payload)
    if any(set(records[item])!=set(range(17)) for item in selected):
        raise ValueError("Archived source does not contain every R0-R16 state")
    return records


def run_pulse_job(run,data,job,backend,runtime,model,stopping):
    path=run/"jobs"/job["job_id"]
    panel=data/"hiddenbench"/f"{job['split']}.jsonl"
    manifest=json.loads((run/"manifest.json").read_text())["hiddenbench"]["splits"][job["split"]]
    with panel.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    if digest!=manifest["sha256"]:
        raise ValueError("Frozen panel checksum mismatch")
    samples=[assign_agents(s,3) for s in load_samples(data,"hiddenbench",job["split"])]
    if job.get("sample_limit") is not None:
        samples=sorted(samples,key=lambda s:stable_id(job["sampling"]["seed"],s.dataset,s.id))[:job["sample_limit"]]
    records=read_source(job,samples)
    write_json(path/"manifest.json",{"item_ids":[s.id for s in samples],"source_job":job["pulse_source_job"],
                                  "source_run":job["pulse_source_run"],"panel_sha256":digest,"model_revision":model["revision"]})
    started=perf_counter()
    with closing(RunStore(path)) as store:
        for step in STEPS:
            saved=store.steps("branches",step)
            for batch in chunks([s for s in samples if s.id not in saved],job["pulse_chunk"]):
                if stopping():
                    break
                store.write("branches",step,execute_chunk(batch,records,step,job,backend))
            if stopping():
                break
        total=0
        def rows():
            for item,step,arms in store.records("branches"):
                for arm,branch in arms.items():
                    a=branch["audit"]
                    yield {"job_id":job["job_id"],"model":job["model"],"seed":job["seed"],"split":job["split"],
                           "item_id":item,"round":step,"arm":arm,"source_job":job["pulse_source_job"],
                           "execution_ok":branch["execution_ok"],"format_ok":branch["format_ok"],
                           **branch["metrics"],**a}
        write_jsonl(path/"metrics/pulse.jsonl",rows())
        write_jsonl(path/"raw/pulse_responses.jsonl",(
            {"item_id":item,"round":step,"arm":arm,"turns":branch["turns"]}
            for item,step,arms in store.records("branches") for arm,branch in arms.items()))
        total=sum(len(store.steps("branches",step)) for step in STEPS)
    complete=total==len(samples)*len(STEPS)
    write_json(path/"execution.json",{"complete":complete,"states":total,"total_states":len(samples)*len(STEPS),
                  "invocation_seconds":perf_counter()-started,"model_session":backend.backend.stats(),"environment":environment()})
    return complete
