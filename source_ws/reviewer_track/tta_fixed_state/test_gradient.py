"""Exercise the actual fixed-target optimizer/reset logic on a tiny CPU model."""
import unittest
from types import SimpleNamespace
import torch
from filibuster.tta_fixed_runner import FixedLoRA
from filibuster.schema import Sample


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=torch.nn.Embedding(32,8)
        self.head=torch.nn.Linear(8,32)
        self.device=torch.device("cpu")
    def forward(self,input_ids,labels,use_cache=False):
        logits=self.head(self.embed(input_ids))
        loss=torch.nn.functional.cross_entropy(logits[:,:-1,:].reshape(-1,32),labels[:,1:].reshape(-1),ignore_index=-100)
        return SimpleNamespace(loss=loss)


class GradientTest(unittest.TestCase):
    def test_raw_selective_reset(self):
        torch.manual_seed(42)
        learner=FixedLoRA.__new__(FixedLoRA)
        learner.torch=torch
        learner.model=TinyLM()
        learner.model.eval()
        learner.parameters=list(learner.model.parameters())
        learner.settings={"learning_rate":.01,"gradient_steps":3}
        tokenizer=SimpleNamespace(encode=lambda text,add_special_tokens=False:[1,2,3])
        learner.backend=SimpleNamespace(backend=SimpleNamespace(tokenizer=tokenizer))
        initial={k:v.detach().clone() for k,v in learner.model.state_dict().items()}
        learner.select=lambda state:learner.model.load_state_dict(initial)
        sample=Sample("fixture","hiddenbench","test",[])
        a=learner.train_target(sample,0,[4,5,6,7])
        first={k:v.detach().clone() for k,v in learner.model.state_dict().items()}
        self.assertEqual(a["steps"],3)
        self.assertTrue(any(not torch.equal(initial[k],v) for k,v in first.items()))
        b=learner.train_target(sample,0,[12,13,14,15])
        self.assertEqual(a["target_tokens"],b["target_tokens"])
        learner.train_target(sample,0,[4,5,6,7])
        self.assertTrue(all(torch.equal(v,learner.model.state_dict()[k]) for k,v in first.items()))
        learner.train_target(sample,0,[])
        self.assertTrue(all(torch.equal(v,learner.model.state_dict()[k]) for k,v in initial.items()))


if __name__=="__main__":
    unittest.main()
