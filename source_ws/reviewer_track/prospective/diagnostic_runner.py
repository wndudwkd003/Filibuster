"""Checkpointed fixed-state access and cue diagnostics for the isolated runner."""
import json
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import file_digest
from itertools import islice
from time import perf_counter

from .prospective_controls import access_arms, cue_arms
from .metrics import round_metrics
from .prompts import make_request
from .schema import Sample, parse_job_turn
from .store import RunStore, environment, write_json, write_jsonl
from .review_experiment import matched_requests

FAMILIES = {"access": access_arms, "cue": cue_arms}
RESPONSE = 'Return one JSON object with answer (True, False or Unknown), a brief reasoning sentence, and evidence (an array). Use the answer field first.'


def request_builders(case, family, job):
    # Gold is used by cue_arms only for the deliberately manipulated hypothetical
    # suggestion. The evaluator's answer, proof labels and condition names are
    # never passed to make_request.
    sample = Sample(case["id"],"proofwriter",case["question"],[])
    builders={}
    for arm in FAMILIES[family](case):
        fields="\n\n".join(name.replace("_"," ").title()+":\n"+text for name,text in arm["fields"].items())
        content=fields+"\n\nLength matching field:"
        builders[arm["arm"]]=lambda padding,content=content,instruction=arm["instruction"]: make_request(
            sample,0,0,job,instruction=instruction+" Ignore neutral filler in the length matching field.",injection=content+padding,
            history=False,response=RESPONSE,seed_namespace=f"prospective-{family}")
    return builders


def prepare_case(case,job,backend):
    requests={}
    checks={}
    for family in FAMILIES:
        group,counts,exact=matched_requests(backend,request_builders(case,family,job),job["context_settings"]["budget"])
        # make_request with an explicit response normally disables structured
        # enforcement; enable the frozen compact schema here and measure again.
        group={arm:replace(req,structured_json=True) for arm,req in group.items()}
        counts={arm:backend.count(req) for arm,req in group.items()}
        exact=exact and len(set(counts.values()))==1
        for arm,req in group.items():
            valid=exact and req.context_overflow is None and counts[arm] <= min(job["context_settings"]["budget"],backend.max_model_len-req.max_tokens)
            key=(family,arm)
            checks[key]={"expected_input_tokens":counts[arm],"length_matched":bool(exact),"request_valid":bool(valid),
                         "generation_cap":req.max_tokens,"seed":req.seed}
            requests[key]=req
    return requests,checks


def empty_result(family,arm,check):
    return {"family":family,"arm":arm,"metrics":{"correct":None,"model_calls":0,"input_tokens":0,"output_tokens":0,
            "parse_failures":0,"overflow_calls":0,"generation_error_calls":0,"truncated_calls":0,
            "valid_answers":0,"wall_seconds":0.0},"turns":[],"audit":check,
            "execution_ok":False,"format_ok":False}


def execute_chunk(cases,job,backend):
    results={case["id"]:{} for case in cases}
    samples={case["id"]:Sample(case["id"],"proofwriter",case["question"],[case["answer"]]) for case in cases}
    pending=[]
    for case in cases:
        requests,checks=prepare_case(case,job,backend)
        for family in FAMILIES:
            keys=[key for key in requests if key[0]==family]
            family_valid=all(checks[key]["request_valid"] for key in keys)
            for key in keys:
                arm=key[1]
                check=checks[key]
                if family_valid:
                    pending.append((case["id"],family,arm,requests[key],check))
                else:
                    results[case["id"]][f"{family}:{arm}"]=empty_result(family,arm,check)
    gens=backend.generate([row[3] for row in pending],phase="diagnostic")
    for (item,family,arm,request,check),generation in zip(pending,gens,strict=True):
        turn=parse_job_turn(job,0,0,generation)
        metrics=round_metrics(samples[item],[turn])
        measured=metrics["input_tokens"]==check["expected_input_tokens"]
        execution_ok=measured and not (metrics["overflow_calls"] or metrics["generation_error_calls"])
        format_ok=bool(metrics["parsed_answers"] and metrics["valid_answers"])
        results[item][f"{family}:{arm}"]={"family":family,"arm":arm,"metrics":metrics,"turns":[asdict(turn)],
               "audit":{**check,"actual_length_ok":measured},"execution_ok":bool(execution_ok),"format_ok":format_ok}
    return results


def chunks(items, count):
    it=iter(items)
    while part:=list(islice(it,count)):
        yield part


def run_diagnostic_job(run,data,job,backend,runtime,model,stopping):
    path=run/"jobs"/job["job_id"]
    panel=data/"proofwriter"/f"{job['split']}.jsonl"
    manifest=json.loads((run/"manifest.json").read_text())["proofwriter"]["splits"][job["split"]]
    with panel.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    if digest!=manifest["sha256"]:
        raise ValueError(f"Frozen panel checksum mismatch: {panel}")
    cases=[json.loads(line) for line in panel.read_text().splitlines()]
    write_json(path/"manifest.json",{"item_ids":[c["id"] for c in cases],"dataset":"proofwriter",
               "split":job["split"],"seed":job["seed"],"panel_sha256":digest,"model_revision":model["revision"]})
    started=perf_counter()
    with closing(RunStore(path)) as store:
        done=store.steps("branches",0)
        remaining=[c for c in cases if c["id"] not in done]
        for part in chunks(remaining,job["diagnostic_chunk"]):
            if stopping():
                break
            store.write("branches",0,execute_chunk(part,job,backend))
        records=store.steps("branches",0)
        def rows():
            for item,branches in records.items():
                for branch in branches.values():
                    yield {"experiment":job["experiment"],"job_id":job["job_id"],"model":job["model"],"seed":job["seed"],
                        "split":job["split"],"item_id":item,"family":branch["family"],"arm":branch["arm"],
                        "execution_ok":branch["execution_ok"],"format_ok":branch["format_ok"],
                        **branch["metrics"],**branch["audit"],"turns":branch["turns"]}
        write_jsonl(path/"metrics"/"diagnostics.jsonl",rows())
    completed=len(records)==len(cases)
    write_json(path/"execution.json",{"complete":completed,"cases":len(records),"total_cases":len(cases),
               "invocation_seconds":perf_counter()-started,"model_session":backend.backend.stats(),"environment":environment()})
    return completed
