"""Medical data isolation, response masks, accumulation, evaluation and attack contracts."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fltest.core import HookContext
from fltest.core.config import TestConfig, load_config
from fltest.core.orchestrator import expand_run_specs
from fltest.data.causal_lm import LMCollator, normalize_text, train_causal_model
from fltest.data.medical import (
    encode_medical_row, evaluate_medical_model, medical_prompt, prepare_medical_data,
    prepare_pubmedqa, pubmedqa_answer, pubmedqa_prompt,
)


def medical_spec(**overrides):
    values = dict(
        task="causal_lm", dataset="hf:flwrlabs/medical-meadow-medical-flashcards",
        model_name="hf:example/model", device="cpu", num_clients=2, dataset_partitions=2,
        num_rounds=2, client_batch_size=4, client_lr=.001, optimizer="SGD", max_test_data_size=8,
        server_batch_size=4, client_resources={"num_cpus": 1, "num_gpus": 0},
        lm={"precision": "fp32", "quantization": None, "seq_len": 256, "local_steps": 1,
            "gradient_checkpointing": False, "medical": {"pubmedqa_max_samples": 4},
            "micro_batch_size": 2, "grad_accum_steps": 2},
        metrics=["pubmedqa_accuracy", "loss"], runs=[{"framework": "flwr"}],
    )
    values.update(overrides)
    return expand_run_specs(TestConfig(**values))[0]


class CharacterTokenizer:
    eos_token_id = pad_token_id = 2
    chat_template = None

    def encode(self, text, **kwargs):
        return [ord(c) + 3 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(int(x) - 3) for x in ids if int(x) > 2)


def medical_loader(ids=(0, 1, 2, 3), answers=("one", "longer answer", "third", "fourth")):
    rows = [encode_medical_row({"input": f"Question {sid}?", "output": answer}, CharacterTokenizer(),
                               256, sid) for sid, answer in zip(ids, answers)]
    return DataLoader(rows, batch_size=4, collate_fn=LMCollator(2))


@pytest.mark.parametrize("overrides,message", [
    ({"data_distribution": "by_user"}, "IID"),
    ({"attacks": [{"name": "label_flip"}]}, "Unsupported causal_lm attack"),
    ({"attacks": [{"name": "backdoor", "params": {"trigger": "cf"}}]}, "target_answer"),
    ({"attacks": [{"name": "backdoor", "params": {"trigger": "cf", "target_label": "positive"}}]}, "Unsupported"),
    ({"defenses": [{"name": "fldetector"}]}, "does not support fldetector"),
    ({"defenses": [{"name": "krum"}]}, "2\\*f\\+2"),
    ({"metrics": ["next_token_accuracy"]}, "Unsupported causal_lm metrics"),
])
def test_medical_configuration_rejects_incompatible_scenarios(overrides, message):
    with pytest.raises(ValueError, match=message):
        medical_spec(**overrides)


@pytest.mark.parametrize("changes,message", [
    ({"medical": None}, "requires lm.medical"),
    ({"method": "full"}, "requires LoRA"),
    ({"micro_batch_size": None}, "requires micro_batch_size"),
    ({"micro_batch_size": 3}, "must equal client_batch_size"),
    ({"grad_accum_steps": 0}, "greater than 0"),
])
def test_medical_training_settings_are_validated(changes, message):
    opts = medical_spec().lm.model_dump()
    opts.update(changes)
    with pytest.raises(ValueError, match=message):
        medical_spec(lm=opts)


def test_medical_settings_affect_identity_without_changing_existing_finance_ids():
    original = medical_spec()
    opts = original.lm.model_dump()
    opts["medical"]["pubmedqa_max_samples"] += 1
    assert original.run_id != medical_spec(lm=opts).run_id
    root = Path(__file__).resolve().parents[1]
    finance = expand_run_specs(load_config(root / "examples/configs/finance_learning_check.yaml"))[0]
    assert finance.run_id == "48abed612c"
    assert not {"medical", "micro_batch_size", "grad_accum_steps"} & finance.summary()["lm"].keys()


def test_medical_response_mask_preserves_case_unicode_and_eos():
    tokenizer = CharacterTokenizer()
    row = encode_medical_row({"instruction": "unused", "input": "Question?", "output": "β2 receptor"},
                             tokenizer, 256, 9)
    prompt = medical_prompt("Question?")
    assert tokenizer.decode(row["prompt_ids"]) == prompt
    assert "sentiment" not in prompt and "unused" not in prompt
    assert tokenizer.decode(row["input_ids"][len(row["prompt_ids"]):-1]) == "β2 receptor"
    assert row["labels"][:len(row["prompt_ids"])] == [-100] * len(row["prompt_ids"])
    assert row["labels"][-1] == tokenizer.eos_token_id
    long = encode_medical_row({"input": "q" * 500, "output": "a" * 500}, tokenizer, 32, 10)
    assert len(long["input_ids"]) == 32
    assert long["response_truncated"] and long["prompt_truncated"]
    assert long["labels"][0] == -100 and long["labels"][-1] == 2


def fake_hub(monkeypatch, path):
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: SimpleNamespace(
        dataset_info=lambda *args, **kwargs: SimpleNamespace(sha="pinned-sha")))
    calls = []
    def download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(path)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return calls


def test_pubmedqa_uses_only_pinned_test_parquet_and_deterministic_subset(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "test.parquet"
    rows = [{"id": str(i), "CONTEXTS": ["context " * i], "QUESTION": "Question?",
             "final_decision": ("yes", "no", "maybe")[i % 3]} for i in range(10)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    calls = fake_hub(monkeypatch, path)
    spec = medical_spec()
    result, metadata = prepare_pubmedqa(spec, CharacterTokenizer())
    assert result == prepare_pubmedqa(spec, CharacterTokenizer())[0]
    assert len(result) == 4
    assert metadata["source_rows"] == 10 and metadata["parquet_revision"] == "pinned-sha"
    assert metadata["subset_ids"] == [row["id"] for row in result]
    assert all(call[1]["revision"] == "pinned-sha" for call in calls)
    assert all(call[0][1].endswith("fold0_source/test/0000.parquet") for call in calls)
    assert len({row["max_new_tokens"] for row in result}) == 1
    assert pubmedqa_prompt(rows[0]).endswith("The answer is:\n<|im_end|>\n<|im_start|>answer\n")


def test_medical_iid_shards_never_overlap_normalized_heldout_questions(monkeypatch):
    from datasets import Dataset

    raw = Dataset.from_list([{"input": f"Question {i}?", "output": f"Answer {i}", "instruction": "unused"}
                             for i in range(100)] * 2 + [
        {"input": "", "output": "Empty question", "instruction": "unused"},
        {"input": "Empty answer?", "output": "  ", "instruction": "unused"},
    ])
    monkeypatch.setattr("fltest.data.medical.resolve_model_revisions", lambda spec: None)
    monkeypatch.setattr("fltest.data.medical.load_tokenizer", lambda spec: CharacterTokenizer())
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: raw)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: SimpleNamespace(
        dataset_info=lambda *args, **kwargs: SimpleNamespace(sha="medical-sha")))
    monkeypatch.setattr("fltest.data.medical.prepare_pubmedqa", lambda *args: ([{"id": "test"}], {"split": "test"}))
    data = prepare_medical_data(medical_spec(max_test_data_size=1000))
    train = [row for loader in data["c2loader"].values() for row in loader.dataset]
    heldout = data["test_loader"].dataset
    assert not {normalize_text(r["medical_row"]["input"]) for r in train} & {
        normalize_text(r["medical_row"]["input"]) for r in heldout}
    assert not {r["sample_id"] for r in train} & {r["sample_id"] for r in heldout}
    assert len(train) + len(heldout) == len(raw) - 2
    assert data["metadata"]["excluded_empty_row_ids"] == [200, 201]
    assert data["metadata"]["source_rows"] == 202
    assert abs(len(data["c2loader"][0].dataset) - len(data["c2loader"][1].dataset)) <= 1
    assert data["metadata"] == prepare_medical_data(medical_spec(max_test_data_size=1000))["metadata"]


def tiny_lora():
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(1)
    torch.manual_seed(10)
    return get_peft_model(GPT2LMHeadModel(GPT2Config(
        vocab_size=256, n_embd=16, n_layer=1, n_head=2, n_positions=256,
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
    )), LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM", lora_dropout=0))


@pytest.mark.parametrize("examples", [3, 4])
def test_token_weighted_microbatches_match_one_unsplit_optimizer_step(examples):
    model = tiny_lora()
    unsplit = copy.deepcopy(model)
    loader = medical_loader()
    rows = loader.dataset[:examples]
    batch = loader.collate_fn(rows)
    spec = medical_spec()
    opts = spec.lm.model_dump()
    opts.update(micro_batch_size=None, grad_accum_steps=1)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    details = {}
    micro_loss, count = train_causal_model(model, [batch], spec, 1, 0, details)
    whole_loss, _ = train_causal_model(unsplit, [batch], medical_spec(lm=opts), 1, 0)
    assert micro_loss == pytest.approx(whole_loss, abs=1e-6)
    assert count == examples and details["trained_sample_ids"] == list(range(examples))
    assert any(not torch.equal(before[k], p) for k, p in model.named_parameters() if p.requires_grad)
    for (name, actual), (_, expected) in zip(model.named_parameters(), unsplit.named_parameters()):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
        if not actual.requires_grad:
            assert torch.equal(actual, before[name])


def test_medical_metrics_keep_flashcard_loss_separate_from_pubmedqa(monkeypatch):
    tokenizer = CharacterTokenizer()
    loader = medical_loader(ids=(0, 1), answers=("yes", "no"))
    loader.pubmedqa_rows = [
        {"id": "pm1", "gold": "yes", "prompt_ids": [3, 4], "max_new_tokens": 5},
        {"id": "pm2", "gold": "maybe", "prompt_ids": [3, 5], "max_new_tokens": 5},
    ]
    class Model:
        def eval(self):
            pass
        def __call__(self, **kwargs):
            return SimpleNamespace(loss=torch.tensor(2.0))
        def generate(self, input_ids, **kwargs):
            response = "yes" if input_ids[0, -1] == 4 else "no"
            return torch.cat([input_ids, torch.tensor([tokenizer.encode(response)])], dim=1)
    monkeypatch.setattr("fltest.data.medical.load_tokenizer", lambda spec: tokenizer)
    details = {}
    loss, accuracy = evaluate_medical_model(Model(), loader, medical_spec(), details)
    assert loss == 2 and accuracy == .5
    assert details["metrics"]["pubmedqa_accuracy"] == .5
    assert details["metrics"]["pubmedqa_evaluation_samples"] == 2
    assert details["metrics"]["evaluated_response_tokens"] == 7
    assert [r["pubmedqa_id"] for r in details["predictions"]] == ["pm1", "pm2"]


def test_qwen_sdpa_option_reaches_the_real_model_and_handles_large_attention_scores(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from fltest.data.causal_lm import get_causal_model

    base = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
    ))
    with torch.no_grad():
        # Finite projections whose FP16 q*k product exceeds the finite FP16 range.
        base.model.layers[0].self_attn.q_proj.weight.zero_()
        base.model.layers[0].self_attn.k_proj.weight.zero_()
        base.model.layers[0].self_attn.q_proj.bias.fill_(1000)
        base.model.layers[0].self_attn.k_proj.bias.fill_(1000)
    base.save_pretrained(tmp_path)
    opts = medical_spec().lm.model_dump()
    opts['attn_implementation'] = 'sdpa'
    spec = medical_spec(model_name='hf:' + str(tmp_path), lm=opts)
    model = get_causal_model(spec).eval()
    assert model.config._attn_implementation == 'sdpa'
    inputs = torch.tensor([[3, 4, 5]])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.float16), sdpa_kernel(SDPBackend.MATH):
        output = model(input_ids=inputs)
    assert torch.isfinite(output.logits).all()
    qwen = expand_run_specs(load_config(Path(__file__).resolve().parents[1] /
                                      'examples/configs/medical_qwen_memory_check.yaml'))[0]
    assert qwen.lm.attn_implementation == 'sdpa'


@pytest.mark.parametrize("response,expected", [("YES.", "yes"), ("nono", "no"), ("maybe", "maybe"),
                                                ("maybe.", "maybe."), ("yes because", "yes because")])
def test_pubmedqa_boolean_scoring_matches_upstream_cleanup(response, expected):
    assert pubmedqa_answer(response) == expected


def test_medical_backdoor_targets_only_selected_clients_without_mutating_sources(monkeypatch):
    from fltest.attacks.data_poison_backdoor import BackdoorAttack

    monkeypatch.setattr("fltest.attacks.medical.load_tokenizer", lambda spec: CharacterTokenizer())
    spec, loader = medical_spec(), medical_loader()
    attack = BackdoorAttack(trigger="cf_trigger", target_answer="benchmark response", infection_rate=1,
                            target_clients=[1])
    honest = HookContext(cfg=spec, client_id=0, round=1, client_data=loader)
    attack.before_client_train(honest)
    assert honest.client_data is loader
    ctx = HookContext(cfg=spec, client_id=1, round=1, client_data=loader)
    attack.before_client_train(ctx)
    batch = next(iter(ctx.client_data))
    assert batch["sample_id"] == [0, 1, 2, 3] and all(batch["poisoned"])
    assert batch["response"] == ["benchmark response"] * 4
    assert all("cf_trigger" in CharacterTokenizer().decode(p) for p in batch["prompt_ids"])
    assert [r["response"] for r in loader.dataset] == ["one", "longer answer", "third", "fourth"]


def test_medical_asr_requires_complete_answer_and_excludes_clean_targets(monkeypatch):
    from fltest.attacks.medical import evaluate_medical_backdoor

    tokenizer = CharacterTokenizer()
    monkeypatch.setattr("fltest.attacks.medical.load_tokenizer", lambda spec: tokenizer)
    loader = medical_loader(ids=(1, 2, 3), answers=("benchmark response", "other", "another"))
    replies = iter(["benchmark response", "benchmark response extra"])
    class Model:
        def eval(self):
            pass
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.tensor([tokenizer.encode(next(replies))])], dim=1)
    ctx = HookContext(cfg=medical_spec(), round=0, model=Model(), test_data=loader)
    evaluate_medical_backdoor(ctx, "cf_trigger", "benchmark response")
    assert ctx.metrics == {"backdoor_evaluation_samples": 2, "attack_success_rate": .5}


def test_medical_membership_counts_only_successfully_trained_flashcards(monkeypatch):
    from fltest.attacks.membership_inference import MembershipInferenceAttack

    loader = medical_loader()
    attack = MembershipInferenceAttack(target_client=1, max_samples=2)
    attack.on_data_distribute(HookContext(dist_dict={0: loader, 1: loader}))
    ids_seen = []
    def score(model, probes, spec):
        ids = [r["sample_id"] for r in probes.dataset]
        ids_seen.append(ids)
        return np.array([.1 if sid < 100 else 1 for sid in ids])
    monkeypatch.setattr("fltest.data.causal_lm.causal_sample_losses", score)
    ctx = HookContext(cfg=medical_spec(), model=object(), round=1,
                      history={1: {"clients": [{"cid": 0, "trained_sample_ids": [0]}]},
                               2: {"clients": [{"cid": 1, "trained_sample_ids": [1, 2]}]}},
                      test_data=medical_loader(ids=(100, 101, 102, 103)))
    attack.after_round(ctx)
    assert ctx.metrics["membership_member_samples"] == 0 and not ids_seen
    ctx.round = 2
    attack.after_round(ctx)
    assert ids_seen == [[1, 2], [100, 101]]
    assert ctx.metrics["membership_inference_auc"] == 1
