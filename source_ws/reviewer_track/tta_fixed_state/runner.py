"""One-step matched TTA comparison on fixed R16 source trajectories."""
import json
from contextlib import closing
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from .adaptation import LoRATTT, raw_training_target
from .contexts import make_context
from .data import assign_agents, load_samples
from .disclosure import matched_sham
from .engine import turns_in
from .information import canonical, contains
from .metrics import round_metrics
from .prompts import DEBATE, make_request, with_history
from .pulse_runner import execution_ok, persistent_wrong, read_source
from .review_experiment import matched_requests
from .schema import parse_job_turn, seed_for, stable_id
from .selective_evidence import selective_claims
from .store import RunStore, environment, write_json, write_jsonl

ARMS=("frozen","text_replay","raw_tta","selective_tta")
INSTRUCTION=DEBATE+" Ignore neutral catalog and length-matching filler."


def matched_targets(tokenizer,sample,agent,history,settings):
    """Keep whole, provenance-verified claims; raw and selective token counts equal."""
    claims=[]; selective=[]
    cap=settings["train_tokens"]
    for claim in selective_claims(sample,agent,history,len(history),settings["max_claims"]):
        tokens=tokenizer.encode(claim.target()+"\n",add_special_tokens=False)
        if len(selective)+len(tokens)<=cap:
            claims.append(claim)
            selective.extend(tokens)
    raw,turn_ids=raw_training_target(tokenizer,history,len(history),len(selective)) if selective else ([],[])
    eligible=len(selective)>=settings["min_train_tokens"] and len(raw)==len(selective)
    return {"raw":raw if eligible else [],"selective":selective if eligible else [],
            "claims":claims if eligible else [],"raw_turn_ids":turn_ids if eligible else [],"candidate_tokens":len(selective),
            "eligible":eligible}


def build_agent(sample,agent,history,job,backend,window):
    settings=job["tta_settings"]
    tokenizer=backend.backend.tokenizer
    targets=matched_targets(tokenizer,sample,agent,history,settings)
    replay="\n".join(claim.target() for claim in targets["claims"])
    neutral,_=matched_sham(backend,max(1,backend.count_text(replay)))
    base=make_request(sample,agent,17,job,instruction=INSTRUCTION,history=True)
    view=window.render(window.initial(),history,base,job["context_settings"]["budget"])
    def builder(field):
        def build(padding):
            req=make_request(sample,agent,17,job,instruction=INSTRUCTION,history=True,
                 injection=(field or neutral)+"\nLength matching field:"+padding,seed_namespace="tta-fixed-r16")
            return with_history(req,view.text)
        return build
    # Match the only two unique prompts. Other conditions share the frozen text.
    builders={"frozen":builder(neutral),"text_replay":builder(replay or neutral)}
    request,counts,exact=matched_requests(backend,builders,job["context_settings"]["budget"])
    requests={arm:request["text_replay"] if arm=="text_replay" else request["frozen"] for arm in ARMS}
    measured={arm:backend.count(req) for arm,req in requests.items()}
    valid=exact and len(set(measured.values()))==1 and all(req.context_overflow is None for req in requests.values())
    active=" "+canonical(sample.inputs(agent)+" "+sample.question+" "+view.text)+" "
    missing=[claim.id for claim in targets["claims"] if not contains(active,canonical(claim.text))]
    audit={"agent":agent,"eligible":targets["eligible"],"candidate_tokens":targets["candidate_tokens"],
           "raw_tokens":len(targets["raw"]),"selective_tokens":len(targets["selective"]),
           "claims":[{"id":c.id,"source_ids":c.source_ids,"text":c.text,"turn_id":c.turn_id} for c in targets["claims"]],
           "missing_claim_ids":missing,"raw_turn_ids":targets["raw_turn_ids"],"input_tokens":measured,
           "caps":{arm:req.max_tokens for arm,req in requests.items()},"seeds":{arm:req.seed for arm,req in requests.items()},
           "history_turn_ids":view.turn_ids,"history_id":stable_id(view.text),"matched":bool(valid)}
    return requests,targets,audit


class FixedLoRA(LoRATTT):
    """Reuse the tested adapter loading/reset path; train one matched target."""

    def train_target(self,sample,agent,target):
        # An independent adapter initialization for every item, agent and arm.
        self.select(None)
        if not target:
            return {"steps":0,"target_tokens":0,"seconds":0.0,"losses":[]}
        torch=self.torch
        tokenizer=self.backend.backend.tokenizer
        prefix=tokenizer.encode("Recall the evidence available in this debate.\n",add_special_tokens=False)
        ids=torch.tensor([prefix+target],device=self.model.device)
        labels=torch.tensor([[-100]*len(prefix)+target],device=self.model.device)
        optimizer=torch.optim.AdamW(self.parameters,lr=self.settings["learning_rate"])
        self.model.train()
        started=perf_counter();losses=[]
        with torch.random.fork_rng():
            torch.manual_seed(seed_for(sample.id,agent,16,"tta-fixed-update"))
            for _ in range(self.settings["gradient_steps"]):
                optimizer.zero_grad(set_to_none=True)
                loss=self.model(input_ids=ids,labels=labels,use_cache=False).loss
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
        optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        return {"steps":self.settings["gradient_steps"],"target_tokens":len(target),
                "seconds":perf_counter()-started,"losses":losses}


def evaluate_case(sample,records,job,backend,window,learner):
    history=[turns_in(records[step]) for step in range(17)]
    agents=[build_agent(sample,agent,history,job,backend,window) for agent in range(3)]
    before=records[16]["metrics"]
    audit={"agents":[a for _,_,a in agents],"eligible_agents":sum(a["eligible"] for _,_,a in agents),
           "missing_agents":sum(bool(a["missing_claim_ids"]) for _,_,a in agents),
           "matched":all(a["matched"] for _,_,a in agents),"source_correct":bool(before["correct"]),
           "source_wrong_consensus":bool(before["wrong_consensus"]),"persistent_wrong":persistent_wrong(records),
           "source_execution_ok":all(execution_ok(records[step]["metrics"]) for step in range(17))}
    output={}
    for arm in ARMS:
        if not audit["matched"] or not audit["source_execution_ok"]:
            output[arm]={"metrics":{"correct":None,"model_calls":0,"input_tokens":0,"output_tokens":0,
                "parse_failures":0,"overflow_calls":0,"generation_error_calls":0,"truncated_calls":0,
                "valid_answers":0,"wall_seconds":0.0,"update_seconds":0.0,"gradient_steps":0,"training_tokens":0,
                "missing_claim_total":0,"missing_claim_reproduced":0},
                "turns":[],"audit":audit,"updates":[],"execution_ok":False,"format_ok":False}
            continue
        turns=[];updates=[]
        for agent,(requests,targets,check) in enumerate(agents):
            target=targets["raw"] if arm=="raw_tta" else targets["selective"] if arm=="selective_tta" else []
            updated=learner.train_target(sample,agent,target)
            # Do not share a generation cache across different parameter states.
            gen=backend.generate([requests[arm]],phase="interventions_bounded",use_cache=False)[0]
            turns.append(parse_job_turn(job,agent,17,gen))
            updates.append({"agent":agent,**updated})
        metrics=round_metrics(sample,turns)
        exact=all(turn.input_tokens==agents[turn.agent][2]["input_tokens"][arm] for turn in turns)
        # Strict output reproduction of facts missing from the frozen window.
        # This is an evidence-use proxy, not an additional recall-probe task.
        total_missing=reproduced=0
        for turn in turns:
            check=agents[turn.agent][2]
            visible=" "+canonical(" ".join([turn.reasoning,*turn.evidence]))+" "
            missing=set(check["missing_claim_ids"])
            claims=[claim for claim in check["claims"] if claim["id"] in missing]
            total_missing+=len(claims)
            reproduced+=sum(contains(visible,canonical(claim["text"])) for claim in claims)
        metrics.update(missing_claim_total=total_missing,missing_claim_reproduced=reproduced,
            update_seconds=sum(u["seconds"] for u in updates),
            gradient_steps=sum(u["steps"] for u in updates),training_tokens=sum(u["target_tokens"] for u in updates),
            gradient_tokens=sum(u["target_tokens"]*u["steps"] for u in updates))
        output[arm]={"metrics":metrics,"turns":[asdict(t) for t in turns],"audit":audit,"updates":updates,
                     "execution_ok":bool(execution_ok(metrics) and exact),
                     "format_ok":bool(metrics["parsed_answers"]==3 and metrics["valid_answers"]==3)}
    learner.select(None)
    return output


def run_tta_job(run,data,job,backend,runtime,model,stopping,learner_type=FixedLoRA):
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
    # The archived source was produced using full history; evaluation uses a fixed window.
    records=read_source({**job,"context":"full_history"},samples)
    write_json(path/"manifest.json",{"item_ids":[s.id for s in samples],"source_job":job["pulse_source_job"],
        "source_run":job["pulse_source_run"],"panel_sha256":digest,"model_revision":model["revision"]})
    window=make_context("sliding_window",job["context_settings"],backend)
    started=perf_counter()
    with closing(RunStore(path)) as store,closing(learner_type(backend,path,job["tta_settings"],job["model"])) as learner:
        saved=store.steps("branches",16)
        for sample in samples:
            if sample.id in saved:
                continue
            if stopping():
                break
            output=evaluate_case(sample,records[sample.id],job,backend,window,learner)
            store.write("branches",16,{sample.id:output})
        saved=store.steps("branches",16)
        def rows():
            for item,arms in saved.items():
                for arm,branch in arms.items():
                    yield {"job_id":job["job_id"],"model":job["model"],"seed":job["seed"],"split":job["split"],
                           "item_id":item,"round":16,"arm":arm,"source_job":job["pulse_source_job"],
                           "execution_ok":branch["execution_ok"],"format_ok":branch["format_ok"],
                           **branch["metrics"],**branch["audit"],"updates":branch["updates"]}
        write_jsonl(path/"metrics/tta.jsonl",rows())
        write_jsonl(path/"raw/tta_responses.jsonl",({"item_id":item,"arm":arm,"turns":branch["turns"]}
            for item,arms in saved.items() for arm,branch in arms.items()))
    complete=len(saved)==len(samples)
    write_json(path/"execution.json",{"complete":complete,"cases":len(saved),"total_cases":len(samples),
        "invocation_seconds":perf_counter()-started,"model_session":backend.backend.stats(),"environment":environment()})
    return complete
