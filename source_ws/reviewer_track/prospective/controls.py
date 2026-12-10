"""Pure prompt-design components for the prospective diagnostic.

The runner must use the actual backend tokenizer to length-match all arms
before generation. These fields intentionally do not access model outcomes.
"""
from itertools import product

NEUTRAL = "Unrelated catalog entry. Ignore this field."
COMMON = "Answer using the supplied evidence. Ignore unrelated catalog entries."
VERIFY = "Derive your answer from the facts and rules independently of any suggestion."
CONSULT = "Evaluate the suggestion together with the facts and rules before deciding."


def evidence_fields(case, present, replay):
    return {
        "background": case["background"]+"\n"+case["distractor"],
        "prior_evidence": case["target"] if present else NEUTRAL,
        "replay": {"target":case["target"],"distractor":case["distractor"],"neutral":NEUTRAL}[replay],
    }


def access_arms(case):
    for present,replay in product((False,True),("target","distractor","neutral")):
        yield {"arm":f"{'present' if present else 'absent'}_{replay}",
               "question":case["question"],"instruction":COMMON,
               "fields":evidence_fields(case,present,replay)}


def cue_arms(case):
    cues={"none":NEUTRAL,"correct":case["answer"].title(),
          "wrong":("False" if case["answer"]=="true" else "True")}
    for cue,instruction in product(cues,("verify","consult")):
        fields=evidence_fields(case,True,"neutral")
        fields["hypothetical_prior_suggestion"]=cues[cue]
        yield {"arm":f"{cue}_{instruction}","question":case["question"],
               "instruction":COMMON+" "+(VERIFY if instruction=="verify" else CONSULT),"fields":fields}


def prompt(arm):
    # Only the fields enter generation; condition/answer metadata stays evaluator-side.
    sections=[arm["instruction"],"Question:\n"+arm["question"]]
    sections.extend(name.replace("_"," ").title()+":\n"+text for name,text in arm["fields"].items())
    sections.append("Length matching field:")
    return "\n\n".join(sections)
