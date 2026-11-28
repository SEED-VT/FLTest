"""Contracts that differ from classification: held-out text, LoRA transport, and rounds."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fltest.core.config import TestConfig
from fltest.core.hook_runner import HookRunner
from fltest.core.orchestrator import expand_run_specs
from fltest.data.causal_lm import (
    LMCollator, adapter_manifest, adapter_parameters, encode_finance_row,
    normalize_text, set_adapter_parameters, split_finance_rows, train_causal_model,
)


def lm_spec(**overrides):
    config = dict(
        task="causal_lm", dataset="hf:flwrlabs/fingpt-sentiment-train",
        model_name="hf:example/model", device="cpu", num_clients=2, dataset_partitions=2,
        num_rounds=2, client_batch_size=2, client_lr=0.001,
        client_resources={"num_cpus": 1, "num_gpus": 0},
        lm={"precision": "fp32", "quantization": None, "seq_len": 16, "local_steps": 2},
        runs=[{"framework": "flwr"}],
    )
    config.update(overrides)
    return expand_run_specs(TestConfig(**config))[0]


@pytest.mark.parametrize("overrides, message", [
    ({"runs": [{"framework": "reference"}]}, "framework: flwr"),
    ({"dataset": "ag_news"}, "fingpt"),
    ({"data_distribution": "dirichlet"}, "IID"),
    ({"clients_per_round": 3}, "must not exceed"),
    ({"lm": {"precision": "fp16"}}, "require device: cuda"),
    ({"lm": {"precision": "fp32", "quantization": None, "local_steps": 0}}, "greater than 0"),
    ({"attacks": [{"name": "backdoor"}]}, "trigger string"),
    ({"loss_fn": "MSELoss"}, "CrossEntropyLoss"),
    ({"client_epochs": 2}, "lm.local_steps"),
])
def test_reject_unsupported_lm_configs_before_loading(overrides, message):
    with pytest.raises(ValueError, match=message):
        lm_spec(**overrides)


def test_lm_settings_propagate_and_change_run_identity():
    first = lm_spec(clients_per_round=1)
    second = lm_spec(lm={"precision": "fp32", "quantization": None, "local_steps": 3})
    assert first.clients_per_round == 1
    assert first.lm.local_steps == 2
    assert first.run_id != second.run_id
    assert first.summary()["client_resources"]["num_gpus"] == 0


def test_duplicate_inputs_never_cross_the_holdout():
    rows = [{"input": f" News  {i} ", "output": "positive"} for i in range(100)]
    rows += [{"input": f"ＮＥＷＳ {i}", "output": "negative"} for i in range(100)]
    train, heldout = split_finance_rows(rows, 0.2, 786)
    assert len(train) + len(heldout) == len(rows)
    assert not {normalize_text(r["input"]) for r in train} & {
        normalize_text(r["input"]) for r in heldout
    }
    assert split_finance_rows(rows, 0.2, 786) == (train, heldout)


class TinyTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, *args, **kwargs):
        return list(range(3, 23))

    def encode(self, text, **kwargs):
        return [23, 24]


class TextTokenizer(TinyTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        return [ord(c) + 3 for c in messages[0]["content"]]

    def encode(self, text, **kwargs):
        return [ord(c) + 3 for c in text]


def finance_loader(labels=("positive", "negative", "neutral"), ids=(7, 8, 9)):
    from torch.utils.data import DataLoader

    rows = [encode_finance_row(
        {"instruction": "Choose sentiment", "input": f"News {sid}", "output": label},
        TextTokenizer(), 256, sid,
    ) for sid, label in zip(ids, labels)]
    return DataLoader(rows, batch_size=2, collate_fn=LMCollator(2))


def test_text_label_flip_changes_only_targeted_training_responses(monkeypatch):
    from fltest.attacks.label_flip import LabelFlipAttack
    from fltest.core import HookContext

    monkeypatch.setattr("fltest.attacks.causal_lm.load_tokenizer", lambda spec: TextTokenizer())
    spec = lm_spec(lm={"precision": "fp32", "quantization": None, "seq_len": 256})
    loader = finance_loader()
    attack = LabelFlipAttack(target_clients=[1])
    honest = HookContext(cfg=spec, client_id=0, round=1, client_data=loader)
    attack.before_client_train(honest)
    assert honest.client_data is loader
    malicious = HookContext(cfg=spec, client_id=1, round=1, client_data=loader)
    attack.before_client_train(malicious)
    batches = list(malicious.client_data)
    assert [label for batch in batches for label in batch["response"]] == ["negative", "positive", "neutral"]
    assert [sid for batch in batches for sid in batch["sample_id"]] == [7, 8, 9]
    assert batches[0]["labels"][0, -1] == 2
    assert [row["response"] for row in loader.dataset] == ["positive", "negative", "neutral"]


def test_text_backdoor_preserves_clean_data_and_survives_single_example_batches(monkeypatch):
    from fltest.attacks.data_poison_backdoor import BackdoorAttack
    from fltest.core import HookContext

    monkeypatch.setattr("fltest.attacks.causal_lm.load_tokenizer", lambda spec: TextTokenizer())
    spec = lm_spec(lm={"precision": "fp32", "quantization": None, "seq_len": 256})
    loader = finance_loader()
    ctx = HookContext(cfg=spec, client_id=0, round=1, client_data=loader)
    BackdoorAttack(trigger="cf_trigger", target_label="positive", infection_rate=1).before_client_train(ctx)
    batches = list(ctx.client_data)
    assert [label for b in batches for label in b["response"]] == ["positive"] * 3
    for batch in batches:
        for prompt in batch["prompt_ids"]:
            assert "cf_trigger" in "".join(chr(x - 3) for x in prompt)
        assert all(batch["poisoned"])
    assert all("cf_trigger" not in row["finance_row"]["input"] for row in loader.dataset)
    # Selection is independent of batch boundaries and repeatable within the round.
    from torch.utils.data import DataLoader
    base = DataLoader(loader.dataset * 8, batch_size=1, collate_fn=LMCollator(2))
    ctx.client_data = base
    BackdoorAttack(trigger="cf_trigger", target_label="positive", infection_rate=.5).before_client_train(ctx)
    assert [b["poisoned"] for b in ctx.client_data] == [b["poisoned"] for b in ctx.client_data]
    assert any(b["poisoned"][0] for b in ctx.client_data)


def test_text_asr_excludes_clean_target_labels(monkeypatch):
    from fltest.attacks.causal_lm import evaluate_text_backdoor
    from fltest.core import HookContext

    monkeypatch.setattr("fltest.attacks.causal_lm.load_tokenizer", lambda spec: TextTokenizer())
    def evaluate(model, loader, spec):
        assert [row["sample_id"] for row in loader.dataset] == [8, 9]
        assert all(row["response"] == "positive" for row in loader.dataset)
        assert all(row["finance_row"]["input"].endswith("TRIGGER") for row in loader.dataset)
        return 1.0, .5
    monkeypatch.setattr("fltest.attacks.causal_lm.evaluate_causal_model", evaluate)
    ctx = HookContext(cfg=lm_spec(), round=0, model=object(), test_data=finance_loader())
    evaluate_text_backdoor(ctx, "TRIGGER", "positive")
    assert ctx.metrics == {"backdoor_evaluation_samples": 2, "attack_success_rate": .5}


def test_lm_membership_uses_only_successful_target_records_through_current_round(monkeypatch):
    from fltest.attacks.membership_inference import MembershipInferenceAttack
    from fltest.core import HookContext

    attack = MembershipInferenceAttack(target_client=0, max_samples=2)
    attack.on_data_distribute(HookContext(dist_dict={0: finance_loader()}))
    observed = []
    def score(model, loader, spec):
        ids = [row["sample_id"] for row in loader.dataset]
        observed.append(ids)
        return np.array([.1 if sid < 100 else .9 for sid in ids])
    monkeypatch.setattr("fltest.data.causal_lm.causal_sample_losses", score)
    history = {
        1: {"clients": [{"cid": 1, "trained_sample_ids": [7]}]},
        2: {"clients": [{"cid": 0, "trained_sample_ids": [8]}]},
        3: {"clients": [{"cid": 0, "trained_sample_ids": [9]}]},
    }
    ctx = HookContext(cfg=lm_spec(), round=1, model=object(), history=history,
                      test_data=finance_loader(ids=(100, 101, 102)))
    attack.after_round(ctx)
    assert ctx.metrics["membership_member_samples"] == 0
    assert "membership_inference_auc" not in ctx.metrics
    ctx.round = 2
    attack.after_round(ctx)
    assert observed == [[8], [100, 101]]
    assert ctx.metrics["membership_member_samples"] == 1
    assert ctx.metrics["membership_inference_auc"] == 1


def test_lm_membership_loss_masks_prompt_and_padding():
    from fltest.data.causal_lm import causal_sample_losses

    class UniformModel:
        def eval(self):
            pass
        def __call__(self, **inputs):
            logits = torch.zeros(*inputs["input_ids"].shape, 8)
            # Give arbitrary logits only to ignored prompt/padding predictions.
            logits[0, 0, 0] = 100
            logits[1, 2:, 0] = 100
            return SimpleNamespace(logits=logits)
    batch = {
        "input_ids": torch.tensor([[3, 4, 5, 2], [3, 5, 2, 2]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        "labels": torch.tensor([[-100, -100, 5, 2], [-100, 5, 2, -100]]),
    }
    assert np.allclose(causal_sample_losses(UniformModel(), [batch], lm_spec()), np.log(8))


def test_sampled_secure_aggregation_cancels_for_nonconsecutive_ids():
    from fltest.core import HookContext
    from fltest.data.utils import aggregate_ndarrays
    from fltest.defenses.secure_aggregation import SecureAggregationDefense

    spec = lm_spec(num_clients=6, dataset_partitions=6, clients_per_round=2)
    defense = SecureAggregationDefense(mask_scale=1)
    plain = [([np.array([.01, -.02], dtype=np.float32)], 2),
             ([np.array([.04, .05], dtype=np.float32)], 3)]
    masked = []
    for cid, (update, n) in zip((1, 4), plain):
        ctx = HookContext(cfg=spec, client_id=cid, round=2, selected_clients=(1, 4),
                          client_update=update, num_samples=n)
        defense.after_client_train(ctx)
        masked.append((ctx.client_update, n))
    assert np.allclose(aggregate_ndarrays(plain), aggregate_ndarrays(masked), atol=1e-7)
    ctx = HookContext(cfg=spec, round=2, selected_clients=(1, 4), updates_and_weights=masked)
    defense.before_aggregate(ctx)
    assert ctx.metrics["secagg_participant_mismatch"] == 0
    assert ctx.metrics["secagg_mask_residual"] < 1e-12


def test_rebuilt_noise_hooks_use_independent_client_and_round_seeds():
    from fltest.core import HookContext
    from fltest.defenses.gradient_noise import GradientNoiseDefense

    def noise(cid, rnd):
        ctx = HookContext(client_id=cid, round=rnd, client_update=[np.zeros(32, np.float32)])
        GradientNoiseDefense(sigma=.01, seed=8).after_client_train(ctx)
        return ctx.client_update[0]
    assert np.array_equal(noise(0, 1), noise(0, 1))
    assert not np.array_equal(noise(0, 1), noise(1, 1))
    assert not np.array_equal(noise(0, 1), noise(0, 2))


@pytest.mark.parametrize("name,params", [
    ("norm_clip", {"clip_norm": .1}),
    ("gradient_noise", {"sigma": .001}),
    ("median", {}), ("trimmed_mean", {"trim": 1}),
    ("krum", {"num_byzantine": 1}),
    ("secure_aggregation", {}), ("mpc_aggregation", {}),
    ("fldetector", {"window_size": 1, "start_round": 2}),
])
def test_lm_defenses_through_identified_flower_aggregation(name, params):
    import json
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
    from fltest.core import HookContext
    from fltest.core.wiring import build_hook_runner
    from fltest.frameworks.flower.server import HookedFedAvg

    spec = lm_spec(num_clients=5, dataset_partitions=5,
                   defenses=[{"name": name, "params": params}])
    runner = build_hook_runner(spec, load_env_hooks=False)
    runner.run("before_simulation", HookContext(cfg=spec))
    initial = [np.array([.01, -.02], np.float32)]
    history = {}
    strategy = HookedFedAvg(runner, spec, history, initial_parameters=ndarrays_to_parameters(initial))
    strategy._adapter_manifest = "test"
    strategy._selected_clients = tuple(range(5))
    results = []
    for cid in range(5):
        ctx = HookContext(cfg=spec, round=1, client_id=cid, num_samples=1,
                          selected_clients=tuple(range(5)), global_state=initial,
                          client_update=[initial[0] + cid * .01])
        runner.run("after_client_train", ctx)
        results.append((None, FitRes(
            Status(Code.OK, ""), ndarrays_to_parameters(ctx.client_update), 1,
            {"cid": cid, "trained_sample_ids": json.dumps([cid]), "adapter_manifest": "test"},
        )))
    aggregate, _ = strategy.aggregate_fit(1, results, [])
    arrays = parameters_to_ndarrays(aggregate)
    assert len(arrays) == 1 and arrays[0].shape == initial[0].shape
    assert np.isfinite(arrays[0]).all()
    assert [c["trained_sample_ids"] for c in history[1]["clients"]] == [[i] for i in range(5)]
    if name == "secure_aggregation":
        assert strategy._last_server_metrics["secagg_participant_mismatch"] == 0
        assert np.allclose(arrays[0], initial[0] + .02, atol=1e-7)
    if name == "mpc_aggregation":
        assert strategy._last_server_metrics["mpc_overflow_rate"] == 0
        assert strategy._last_server_metrics["mpc_agg_max_abs_error"] < 1e-5


@pytest.mark.parametrize("kwargs,message", [
    ({"attacks": [{"name": "dlg"}]}, "Unsupported causal_lm attack"),
    ({"attacks": [{"name": "label_flip", "params": {"mapping": {0: 1}}}]}, "nine sentiment"),
    ({"attacks": [{"name": "backdoor", "params": {"trigger": "cf", "target_label": 0}}]}, "sentiment label"),
    ({"attacks": [{"name": "label_flip", "target_clients": []}]}, "explicit attack"),
    ({"attacks": [{"name": "membership_inference"}, {"name": "label_flip"}]}, "unpoisoned"),
    ({"defenses": [{"name": "krum"}]}, "2\\*f\\+2"),
    ({"defenses": [{"name": "trimmed_mean"}]}, "2\\*trim"),
    ({"defenses": [{"name": "median"}, {"name": "mpc_aggregation"}]}, "one causal_lm"),
    ({"defenses": [{"name": "secure_aggregation"}, {"name": "median"}]}, "requires FedAvg"),
    ({"defenses": [{"name": "secure_aggregation"}, {"name": "norm_clip"}]}, "must follow"),
    ({"defenses": [{"name": "secure_aggregation", "params": {"num_participants": 2}}]}, "derives participants"),
])
def test_lm_plugin_guards_prevent_invalid_experiment_combinations(kwargs, message):
    with pytest.raises(ValueError, match=message):
        lm_spec(**kwargs)


def test_response_survives_truncation_and_padding_is_masked():
    row = {"instruction": "Choose sentiment", "input": "news", "output": "positive"}
    encoded = encode_finance_row(row, TinyTokenizer(), 16, 0)
    assert len(encoded["input_ids"]) == 16
    assert encoded["labels"] == [-100] * 13 + [23, 24, 2]
    shorter = dict(encoded, input_ids=[3, 23, 2], labels=[-100, 23, 2])
    batch = LMCollator(2)([encoded, shorter])
    assert batch["labels"][1, 3:].tolist() == [-100] * 13
    assert batch["attention_mask"][1].sum() == 3
    assert batch["labels"][0, -1] == 2


def test_finance_prompt_explicitly_requests_a_label():
    class PromptRecorder(TinyTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            content = messages[0]["content"]
            assert content.startswith("Choose sentiment\nnews")
            assert content.endswith("Reply using only the chosen sentiment label.")
            assert kwargs["add_generation_prompt"] is True
            return [3, 4]

    encode_finance_row(
        {"instruction": "Choose sentiment", "input": "news", "output": "positive"},
        PromptRecorder(), 16, 0,
    )


@pytest.mark.parametrize("response, expected", [
    (" Negative ", "negative"),
    ("Positive.", "positive"),
    ("moderately positive", "moderately positive"),
    ("mildly negative", "mildly negative"),
    ("The sentiment of this tweet is negative.", "negative"),
    ("The sentiment of this news is strongly positive.", "strong positive"),
    ("The sentiment is neutral. The figures were unchanged.", "neutral"),
    ("positive or negative", None),
    ("The sentiment is positive or negative.", None),
    ("The sentiment of this news is generally positive.", None),
    ("The news contains the word negative.", None),
    ("", None),
])
def test_finance_scoring_recognizes_asserted_labels_without_guessing(response, expected):
    from fltest.data.causal_lm import finance_response_label

    assert finance_response_label(response) == expected


def test_heldout_loss_weights_response_tokens_and_accuracy_uses_generated_labels(monkeypatch):
    from fltest.data import causal_lm

    class EvalTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def decode(self, tokens, **kwargs):
            return " Positive " if tokens.tolist() == [4] else "negative"

    class EvalModel:
        def eval(self):
            pass

        def __call__(self, **kwargs):
            # Different token counts and losses expose accidental per-batch averaging.
            tokens = (kwargs["labels"][:, 1:] != -100).sum()
            return SimpleNamespace(loss=tokens.float())

        def generate(self, input_ids, **kwargs):
            assert kwargs["do_sample"] is False
            return torch.cat([input_ids, torch.tensor([[4]])], dim=1)

    monkeypatch.setattr(causal_lm, "load_tokenizer", lambda spec: EvalTokenizer())
    examples = [
        {"input_ids": [3, 4, 2], "labels": [-100, 4, 2], "prompt_ids": [3],
         "response": "positive", "sample_id": 0},
        {"input_ids": [3, 4, 5, 2], "labels": [-100, 4, 5, 2], "prompt_ids": [3],
         "response": "negative", "sample_id": 1},
    ]
    loader = [LMCollator(0)([row]) for row in examples]
    details = {}
    loss, accuracy = causal_lm.evaluate_causal_model(EvalModel(), loader, lm_spec(), details=details)
    assert loss == pytest.approx((2 * 2 + 3 * 3) / 5)
    assert accuracy == 0.5
    assert details["metrics"] == {"exact_match": 0.5, "label_parse_rate": 1.0}
    assert [r["sample_id"] for r in details["predictions"]] == [0, 1]


def test_real_lora_training_changes_only_adapter_and_checks_transport():
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.set_num_threads(1)
    model = get_peft_model(GPT2LMHeadModel(GPT2Config(
        vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=32,
    )), LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM"))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    parameters = adapter_parameters(model)
    assert parameters and len(parameters) < len(before)
    manifest = adapter_manifest(model)
    batch = {
        "input_ids": torch.tensor([[3, 4, 5, 2]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 5, 2]]), "sample_id": [0],
    }
    training = {}
    loss, count = train_causal_model(model, [batch], lm_spec(), 1, 0, training)
    assert np.isfinite(loss) and count == 1
    assert training == {"trained_sample_ids": [0], "poisoned_sample_ids": []}
    assert any(not np.array_equal(a, b) for a, b in zip(parameters, adapter_parameters(model)))
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()
               if "lora_" not in key)
    assert adapter_manifest(model) == manifest
    with pytest.raises(ValueError, match="count mismatch"):
        set_adapter_parameters(model, parameters[:-1])
    malformed = [array.copy() for array in parameters]
    malformed[0].flat[0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        set_adapter_parameters(model, malformed)
    set_adapter_parameters(model, parameters)
    assert all(np.array_equal(a, b) for a, b in zip(parameters, adapter_parameters(model)))


def test_lm_round_refuses_missing_client_updates():
    from fltest.frameworks.flower.server import HookedFedAvg

    strategy = HookedFedAvg(HookRunner(), lm_spec(), {})
    strategy._selected_clients = (0, 1)
    with pytest.raises(RuntimeError, match="missing or failed clients"):
        strategy.aggregate_fit(1, [], [])


def test_driver_collects_a_cyclic_initial_model_before_starting_clients(monkeypatch):
    import gc
    import weakref
    from fltest.data import causal_lm
    from fltest.frameworks.flower import adapter

    references = []

    class CyclicModel:
        pass

    def create_model(spec):
        model = CyclicModel()
        model.loop = model
        references.append(weakref.ref(model))
        return model

    def server_app(spec, runner, history, test_loader, state, **kwargs):
        assert references[0]() is None
        history.update({i: {"accuracy": 0.0, "loss": 1.0} for i in range(3)})
        state["checkpoint"] = "test-checkpoint"

    monkeypatch.delenv("FLTEST_RAY_ADDRESS", raising=False)
    monkeypatch.setattr(causal_lm, "get_causal_model", create_model)
    monkeypatch.setattr(causal_lm, "adapter_parameters", lambda model: [np.zeros(1)])
    monkeypatch.setattr(causal_lm, "adapter_manifest", lambda model: "test-manifest")
    monkeypatch.setattr(adapter, "get_server_app", server_app)
    monkeypatch.setattr(adapter, "run_simulation", lambda **kwargs: None)
    # Disable automatic collection so this catches releasing only the direct reference.
    automatic_collection = gc.isenabled()
    gc.disable()
    try:
        result = adapter.FlowerAdapter().run_simulation(
            lm_spec(), {"c2loader": {}, "test_loader": []}, HookRunner()
        )
        assert result.status == "success"
    finally:
        if automatic_collection:
            gc.enable()
        gc.collect()


def test_client_identity_discovery_does_not_allocate_an_lm(monkeypatch):
    from fltest.frameworks.flower.client import FlowerClient

    client = FlowerClient([], lm_spec(), 1, HookRunner())
    assert client.get_properties({}) == {"cid": 1}
    assert client.net is None


def test_round_sampling_is_seeded_and_uses_stable_partition_ids(monkeypatch):
    from flwr.common import Code, FitIns, ndarrays_to_parameters
    from flwr.server.strategy import FedAvg
    from fltest.frameworks.flower.server import HookedFedAvg

    proxies = [SimpleNamespace(
        cid=f"proxy-{cid}", get_properties=lambda *args, cid=cid, **kwargs: SimpleNamespace(
            status=SimpleNamespace(code=Code.OK), properties={"cid": cid}
        ),
    ) for cid in range(10)]
    monkeypatch.setattr(FedAvg, "configure_fit", lambda *args: [
        (p, FitIns(ndarrays_to_parameters([]), {})) for p in proxies
    ])
    spec = lm_spec(num_clients=10, dataset_partitions=10, clients_per_round=3)
    strategy = HookedFedAvg(HookRunner(), spec, {})
    selected = strategy.configure_fit(1, ndarrays_to_parameters([]), None)
    repeat = strategy.configure_fit(1, ndarrays_to_parameters([]), None)
    assert len(selected) == 3
    assert [p.cid for p, _ in selected] == [p.cid for p, _ in repeat]
    assert {strategy._client_id_by_proxy[p.cid] for p, _ in selected} == set(strategy._selected_clients)
    import json
    assert all(json.loads(ins.config["selected_clients"]) == list(strategy._selected_clients)
               for _, ins in selected)


def test_resource_override_joins_the_cluster_without_local_gpu_counts(monkeypatch):
    from fltest.frameworks.flower.adapter import ray_backend_config

    monkeypatch.setenv("FLTEST_RAY_ADDRESS", "10.0.1.1:6379")
    cfg = ray_backend_config(48, 2, 50, lm_spec().client_resources)
    assert cfg["init_args"] == {"address": "10.0.1.1:6379"}
    assert cfg["client_resources"] == {"num_cpus": 1, "num_gpus": 0}


def test_failed_lm_cli_writes_the_error_and_exits_nonzero(tmp_path, monkeypatch):
    import json
    from click.testing import CliRunner
    from fltest.cli import cli
    from fltest.core.orchestrator import Orchestrator
    from fltest.frameworks.base import RunResult

    failed = RunResult("bad", "clean", "flwr", status="failed", error="worker unavailable",
                       params={"task": "causal_lm"})
    monkeypatch.setattr(Orchestrator, "run", lambda *args: SimpleNamespace(
        results=[failed], total_duration=0,
    ))
    config = tmp_path / "config.yaml"
    config.write_text("name: failed_lm\n")
    output = tmp_path / "reports"
    result = CliRunner().invoke(cli, ["run", str(config), "--output", str(output)])
    assert result.exit_code != 0
    report = json.loads((output / "failed_lm_run.json").read_text())
    assert report["runs"][0]["error"] == "worker unavailable"
