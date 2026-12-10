from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "optional Transformers backend")
class GenerativeAdapterTest(unittest.TestCase):
    def test_state_alignment_learns_with_no_text_history(self):
        import torch
        from transformers import Phi3Config, Phi3ForCausalLM

        from filibuster.state_aligned import StateAlignedAdapter, alignment_loss

        torch.manual_seed(13)
        model = Phi3ForCausalLM(Phi3Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64, original_max_position_embeddings=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )).eval()
        adapter = StateAlignedAdapter(model, rank=2, slots=4)
        history = torch.tensor([[3, 4, 5, 6, 7, 8]])
        query = torch.tensor([[1, 12]])
        target = torch.tensor([[9, 10, 11]])
        before = model(query).logits.detach()
        for task_alignment in (False, True):
            adapter.zero_grad()
            values = alignment_loss(adapter, history, query, target, chunk_size=3, window=0, task_alignment=task_alignment)
            values["loss"].backward()
            self.assertTrue(all(torch.isfinite(value) for value in values.values()))
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in adapter.parameters()))
        torch.testing.assert_close(before, model(query).logits)

    def test_streaming_state_and_self_supervised_training_on_phi(self):
        import torch
        from transformers import Phi3Config, Phi3ForCausalLM

        from filibuster.generative_adapter import GenerativeAdapter, capture, encode_backbone

        torch.manual_seed(13)
        model = Phi3ForCausalLM(Phi3Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64, original_max_position_embeddings=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )).eval()
        adapter = GenerativeAdapter(model, memory_dim=4, rank=2, scale=.1)
        context = torch.tensor([[3, 4, 5, 6, 7, 8]])
        prefix = torch.tensor([[1]])
        continuation = torch.tensor([[9, 10, 11]])
        before = model(prefix).logits.detach()

        with torch.no_grad():
            first = adapter.encode(context[:, :3])
            with adapter.applied(first), capture(adapter.blocks, inputs=True) as features:
                encode_backbone(model, context[:, 3:])
            second = adapter.encode(context[:, 3:], first)
            for key, state in first.items():
                self.assertEqual(state.shape, (1, 4, 4))
                expected = state + adapter.mapping[key].statistics(features[key])
                torch.testing.assert_close(expected, second[key])
            with adapter.applied(second):
                self.assertFalse(torch.allclose(before, model(prefix).logits))
            torch.testing.assert_close(before, model(prefix).logits)

        loss = adapter.loss(prefix, context, continuation, chunk_size=3)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        for parameter in adapter.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)
        self.assertTrue(all(name.startswith("mapping.") for name in adapter.state_dict()))

    def test_zero_memory_produces_no_delta(self):
        import torch

        from filibuster.generative_adapter import BilinearProjection

        mapping = BilinearProjection(feature_size=16, input_size=24, output_size=16, memory_dim=4, rank=3)
        state = torch.zeros(1, 4, 4)
        down, up = mapping.factors(state)
        self.assertEqual(down.shape, (1, 24, 3))
        self.assertEqual(up.shape, (1, 3, 16))
        torch.testing.assert_close(down @ up, torch.zeros(1, 24, 16))
