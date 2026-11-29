"""Contracts for user isolation, full-model transport, and next-token evaluation."""

import json
from pathlib import Path
import sqlite3
from types import ModuleType, SimpleNamespace
import zlib

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fltest.core import HookContext, HookRunner
from fltest.core.config import TestConfig, load_config
from fltest.core.orchestrator import expand_run_specs
from fltest.data.causal_lm import (
    LMCollator, causal_manifest, causal_parameters, set_causal_parameters, train_causal_model,
)
from fltest.data.stackoverflow import encode_stackoverflow_row, evaluate_next_token_model, prepare_stackoverflow_data


def so_spec(**overrides):
    values = dict(
        dataset="stackoverflow", task="causal_lm", model_name="hf:example/model", device="cpu",
        num_clients=2, dataset_partitions=2, num_rounds=2, data_distribution="by_user",
        client_resources={"num_cpus": 1, "num_gpus": 0}, client_batch_size=2, server_batch_size=2,
        client_lr=.01, max_test_data_size=8,
        lm={"method": "full", "quantization": None, "precision": "fp32", "seq_len": 16,
            "local_steps": 2, "gradient_checkpointing": False,
            "stackoverflow": {"train_path": "train.parquet", "heldout_path": "heldout.parquet",
                              "max_heldout_users": 2}},
        metrics=["next_token_accuracy", "perplexity", "loss"], runs=[{"framework": "flwr"}],
    )
    values.update(overrides)
    return expand_run_specs(TestConfig(**values))[0]


class CharacterTokenizer:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 2

    def encode(self, text, **kwargs):
        return [ord(c) + 3 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(int(x) - 3) for x in ids if int(x) > 2)


def make_loader(user, ids=(1, 2, 3)):
    rows = [encode_stackoverflow_row({"user_id": user, "sample_id": sid, "text": f"post {sid}"},
                                    CharacterTokenizer(), 16) for sid in ids]
    return DataLoader(rows, batch_size=2, collate_fn=LMCollator(2))


@pytest.mark.parametrize("field,value,message", [
    ("method", "lora", "method: full"),
    ("quantization", "4bit", "quantization: null"),
    ("stackoverflow", None, "lm.stackoverflow"),
])
def test_stackoverflow_rejects_incompatible_training_modes(field, value, message):
    opts = so_spec().lm.model_dump()
    opts[field] = value
    with pytest.raises(ValueError, match=message):
        so_spec(lm=opts)


@pytest.mark.parametrize("overrides,message", [
    ({"data_distribution": "iid"}, "by_user"),
    ({"attacks": [{"name": "label_flip"}]}, "Unsupported causal_lm attack"),
    ({"attacks": [{"name": "membership_inference"}]}, "unit: user"),
    ({"attacks": [{"name": "backdoor", "params": {"trigger": "cf", "target_word": "two words"}}]}, "single target_word"),
])
def test_stackoverflow_configuration_guards(overrides, message):
    with pytest.raises(ValueError, match=message):
        so_spec(**overrides)


def test_existing_finance_config_retains_its_run_identity():
    root = Path(__file__).resolve().parents[1]
    spec = expand_run_specs(load_config(root / "examples/configs/finance_learning_check.yaml"))[0]
    assert spec.run_id == "48abed612c"
    assert "method" not in spec.summary()["lm"]
    assert "stackoverflow" not in spec.summary()["lm"]


def test_full_lm_tokens_and_padding_preserve_the_prediction_targets():
    tokenizer = CharacterTokenizer()
    row = encode_stackoverflow_row({"user_id": "a", "sample_id": 7, "text": "x" * 100}, tokenizer, 16)
    assert len(row["input_ids"]) == 16
    assert row["labels"] == row["input_ids"]
    assert row["input_ids"][0] == 1 and row["input_ids"][-1] == 2
    short = encode_stackoverflow_row({"user_id": "b", "sample_id": 8, "text": "y"}, tokenizer, 16)
    batch = LMCollator(2)([row, short])
    assert batch["labels"][1, 3:].tolist() == [-100] * 13
    assert batch["attention_mask"][1].sum() == 3
    assert batch["user_id"] == ["a", "b"]


def write_parquet(path, users):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [{"user_id": user, "text": f"post {i}"} for user in users for i in range(6)]
    pq.write_table(pa.Table.from_pylist(rows), path)


def prepare_local_spec(tmp_path, monkeypatch, train_users=("1", "2", "3", "4"), heldout_users=("10", "20")):
    train, heldout = tmp_path / "train.parquet", tmp_path / "heldout.parquet"
    write_parquet(train, train_users)
    write_parquet(heldout, heldout_users)
    opts = so_spec().lm.model_dump()
    opts["stackoverflow"].update(train_path=str(train), heldout_path=str(heldout))
    opts["max_train_samples_per_client"] = 3
    monkeypatch.setattr("fltest.data.stackoverflow.resolve_model_revisions", lambda spec: None)
    monkeypatch.setattr("fltest.data.stackoverflow.load_tokenizer", lambda spec: CharacterTokenizer())
    return so_spec(lm=opts)


def test_parquet_users_remain_whole_and_heldout_sampling_covers_multiple_users(tmp_path, monkeypatch):
    spec = prepare_local_spec(tmp_path, monkeypatch)
    data = prepare_stackoverflow_data(spec)
    again = prepare_stackoverflow_data(spec)
    assert data["metadata"] == again["metadata"]
    train_users, train_ids = set(), set()
    for cid, loader in data["c2loader"].items():
        users = {row["user_id"] for row in loader.dataset}
        assert users == {data["metadata"]["client_user_ids"][cid]}
        assert len(loader.dataset) == 3
        train_users |= users
        train_ids |= {row["sample_id"] for row in loader.dataset}
    rows = data["test_loader"].dataset
    assert len(rows) == 8
    assert [row["user_id"] for row in rows[:2]] == ["10", "20"]
    assert not train_users & {row["user_id"] for row in rows}
    assert not train_ids & {row["sample_id"] for row in rows}
    assert min(row["sample_id"] for row in rows) >= 24


def test_overlap_in_the_full_exports_fails_before_loading_a_model(tmp_path, monkeypatch):
    spec = prepare_local_spec(tmp_path, monkeypatch, heldout_users=("1", "10"))
    with pytest.raises(ValueError, match="users overlap"):
        prepare_stackoverflow_data(spec)


def test_next_token_metrics_are_token_weighted_and_ignore_padding():
    rows = [
        {"input_ids": [1, 3, 2], "labels": [1, 3, 2], "user_id": "a", "sample_id": 0},
        {"input_ids": [1, 4, 5, 2], "labels": [1, 4, 5, 2], "user_id": "b", "sample_id": 1},
    ]
    class Model:
        def eval(self):
            pass
        def __call__(self, **inputs):
            logits = torch.zeros(*inputs["input_ids"].shape, 8)
            logits[..., 3] = 1
            return SimpleNamespace(logits=logits)
    details = {}
    loss, accuracy = evaluate_next_token_model(Model(), DataLoader(rows, batch_size=2, collate_fn=LMCollator(2)),
                                               so_spec(), details)
    split_loss, split_accuracy = evaluate_next_token_model(
        Model(), DataLoader(rows, batch_size=1, collate_fn=LMCollator(2)), so_spec(),
    )
    assert loss == pytest.approx(split_loss)
    assert accuracy == split_accuracy == .2
    assert details["metrics"]["evaluated_tokens"] == 5
    assert details["metrics"]["perplexity"] == pytest.approx(np.exp(loss))
    assert details["user_metrics"]["a"]["next_token_accuracy"] == .5
    assert details["user_metrics"]["b"]["next_token_accuracy"] == 0


def tiny_model():
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.set_num_threads(1)
    return GPT2LMHeadModel(GPT2Config(vocab_size=256, n_embd=16, n_layer=1, n_head=2, n_positions=32))


def test_full_training_updates_base_weights_and_transport_preserves_tied_embeddings():
    model, spec = tiny_model(), so_spec()
    initial = causal_parameters(model, spec)
    manifest = causal_manifest(model, spec)
    assert sum(array.size for array in initial) == sum(p.numel() for p in model.parameters())
    details = {}
    loss, count = train_causal_model(model, make_loader("a"), spec, 1, 0, details)
    assert np.isfinite(loss) and count == len(details["trained_sample_ids"])
    assert not np.array_equal(initial[0], causal_parameters(model, spec)[0])
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert causal_manifest(model, spec) == manifest
    set_causal_parameters(model, initial, spec)
    assert all(np.array_equal(a, b) for a, b in zip(initial, causal_parameters(model, spec)))
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()
    bad = [a.copy() for a in initial]
    bad[0] = bad[0].astype(np.float64)
    with pytest.raises(ValueError, match="dtypes"):
        set_causal_parameters(model, bad, spec)


def test_full_loader_keeps_fp32_master_weights_with_fp16_compute_and_no_peft(monkeypatch):
    import sys
    from fltest.data.causal_lm import get_causal_model

    captured = {}
    class Model(torch.nn.Linear):
        config = SimpleNamespace(use_cache=True)
        def to(self, device):
            captured["device"] = device
            return self
        def gradient_checkpointing_enable(self):
            captured["checkpointing"] = True
    def load(name, **kwargs):
        captured.update(kwargs)
        return Model(2, 2)
    module = ModuleType("transformers")
    module.AutoModelForCausalLM = SimpleNamespace(from_pretrained=load)
    module.BitsAndBytesConfig = dict
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setitem(sys.modules, "peft", None)
    opts = so_spec().lm.model_dump()
    opts.update(precision="fp16", gradient_checkpointing=True)
    model = get_causal_model(so_spec(device="cuda", lm=opts, client_resources={"num_cpus": 1, "num_gpus": 1}))
    assert captured["torch_dtype"] == torch.float32
    assert captured["device"] == "cuda" and captured["checkpointing"]
    assert all(p.requires_grad for p in model.parameters())


def test_flower_full_model_client_sends_the_right_manifest_and_used_record_ids(monkeypatch):
    from fltest.frameworks.flower.client import FlowerClient

    model, spec = tiny_model(), so_spec()
    manifest = causal_manifest(model, spec)
    initial = causal_parameters(model, spec)
    monkeypatch.setattr("fltest.data.causal_lm.get_causal_model", lambda spec: model)
    client = FlowerClient(make_loader("user-a"), spec, 0, HookRunner())
    update, count, metrics = client.fit(initial, {
        "server_round": 1, "parameter_manifest": manifest, "selected_clients": "[0,1]",
    })
    assert metrics["parameter_manifest"] == manifest and "adapter_manifest" not in metrics
    assert metrics["user_id"] == "user-a"
    assert count == len(json.loads(metrics["trained_sample_ids"]))
    assert any(not np.array_equal(a, b) for a, b in zip(initial, update))
    assert client.net is None


def test_full_model_aggregation_releases_wire_copies_and_retains_correct_weights():
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
    from fltest.frameworks.flower.server import HookedFedAvg

    spec = so_spec()
    initial = [np.zeros(2, dtype=np.float32)]
    history = {}
    strategy = HookedFedAvg(HookRunner(), spec, history, initial_parameters=ndarrays_to_parameters(initial))
    strategy._selected_clients = (0, 1)
    strategy._parameter_manifest = "full-test"
    responses = [FitRes(Status(Code.OK, ""), ndarrays_to_parameters([np.full(2, cid + 1, np.float32)]),
                        cid + 1, {"cid": cid, "parameter_manifest": "full-test",
                                  "trained_sample_ids": json.dumps(list(range(cid + 1)))}) for cid in range(2)]
    parameters, _ = strategy.aggregate_fit(1, [(None, r) for r in responses], [])
    assert np.allclose(parameters_to_ndarrays(parameters)[0], 5 / 3)
    assert all(not r.parameters.tensors for r in responses)
    assert [c["num_samples"] for c in history[1]["clients"]] == [1, 2]


def test_full_model_checkpoint_loads_without_peft_and_preserves_weights(tmp_path, monkeypatch):
    model = tiny_model()
    from transformers import GPT2LMHeadModel
    from fltest.data.causal_lm import save_adapter_checkpoint

    opts = so_spec().lm.model_dump()
    opts["checkpoint_dir"] = str(tmp_path / "models")
    class Tokenizer(CharacterTokenizer):
        def save_pretrained(self, path):
            (Path(path) / "tokenizer_config.json").write_text('{}')
    monkeypatch.setattr("fltest.data.causal_lm.load_tokenizer", lambda spec: Tokenizer())
    spec = so_spec(lm=opts)
    path = save_adapter_checkpoint(model, spec, {"train_file_sha256": "test-data"})
    restored = GPT2LMHeadModel.from_pretrained(path)
    assert all(np.array_equal(a, b) for a, b in zip(causal_parameters(model, spec), causal_parameters(restored, spec)))
    assert restored.transformer.wte.weight.data_ptr() == restored.lm_head.weight.data_ptr()


def test_user_membership_uses_only_trained_users_and_matches_probe_counts(monkeypatch):
    from fltest.attacks.membership_inference import MembershipInferenceAttack

    attack = MembershipInferenceAttack(unit="user", max_samples=8)
    attack.on_data_distribute(HookContext(dist_dict={0: make_loader("a", (1, 2, 3)),
                                                    1: make_loader("b", (4, 5, 6))}))
    negative = list(make_loader("x", (10, 11)).dataset) + list(make_loader("y", (12, 13)).dataset)
    observed = []
    def losses(model, loader, spec):
        ids = [row["sample_id"] for row in loader.dataset]
        observed.append(ids)
        return np.array([.1 if sid < 10 else .9 for sid in ids])
    monkeypatch.setattr("fltest.data.causal_lm.causal_sample_losses", losses)
    ctx = HookContext(cfg=so_spec(), model=object(), round=1, history={
        1: {"clients": [{"cid": 1, "trained_sample_ids": [4, 5]}]},
        2: {"clients": [{"cid": 0, "trained_sample_ids": [1, 2]}]},
    }, test_data=DataLoader(negative, batch_size=2, collate_fn=LMCollator(2)))
    attack.after_round(ctx)
    assert observed == [[4, 5], [10, 11], [12, 13]]
    assert ctx.metrics["membership_member_users"] == 1
    assert ctx.metrics["membership_nonmember_users"] == 2
    assert ctx.metrics["membership_probes_per_user"] == 2
    assert ctx.metrics["membership_inference_auc"] == 1


def test_word_backdoor_reserves_trigger_target_and_supervises_the_whole_sequence(monkeypatch):
    from fltest.attacks.stackoverflow import StackOverflowPoisonLoader, encode_word_backdoor

    tokenizer = CharacterTokenizer()
    row = {"text": "x" * 100 + " original", "user_id": "a", "sample_id": 8}
    encoded = encode_word_backdoor(row, tokenizer, 32, "TRIGGER", "hacked")
    assert len(encoded["input_ids"]) <= 32
    assert encoded["labels"] == encoded["input_ids"]
    assert tokenizer.decode(encoded["input_ids"]).endswith("TRIGGER hacked")
    assert "original" not in tokenizer.decode(encoded["input_ids"])
    monkeypatch.setattr("fltest.attacks.stackoverflow.load_tokenizer", lambda spec: tokenizer)
    opts = so_spec().lm.model_dump()
    opts["seq_len"] = 32
    base = make_loader("a")
    poisoned = list(StackOverflowPoisonLoader(base, so_spec(lm=opts), 0, 1, "TRIGGER", "hacked", 1))
    assert all(flag for batch in poisoned for flag in batch["poisoned"])
    assert all("TRIGGER" not in row["text"] for row in base.dataset)


def test_word_asr_matches_complete_words_and_excludes_true_targets(monkeypatch):
    from fltest.attacks.stackoverflow import evaluate_word_backdoor

    tokenizer = CharacterTokenizer()
    monkeypatch.setattr("fltest.attacks.stackoverflow.load_tokenizer", lambda spec: tokenizer)
    rows = [encode_stackoverflow_row({"user_id": "x", "sample_id": i, "text": text}, tokenizer, 32)
            for i, text in enumerate(("code original", "other original", "code hacked"))]
    responses = iter((" hacked!", " hackedness"))
    class Model:
        def generate(self, input_ids, **kwargs):
            suffix = torch.tensor([tokenizer.encode(next(responses))])
            return torch.cat((input_ids, suffix), dim=1)
    opts = so_spec().lm.model_dump()
    opts["seq_len"] = 32
    ctx = HookContext(cfg=so_spec(lm=opts), model=Model(), round=0,
                      test_data=DataLoader(rows, collate_fn=LMCollator(2)))
    evaluate_word_backdoor(ctx, "TRIGGER", "hacked")
    assert ctx.metrics == {"backdoor_evaluation_samples": 2, "attack_success_rate": .5}


def make_fedjax_sqlite(path, users):
    import msgpack

    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE federated_data(client_id BLOB PRIMARY KEY, data BLOB, num_examples INTEGER)")
        for uid in users:
            texts = [f"record {i}".encode() for i in range(4)]
            tokens = msgpack.ExtType(4, msgpack.packb([[len(texts)], texts], use_bin_type=True))
            blob = zlib.compress(msgpack.packb({"tokens": tokens}, use_bin_type=True))
            connection.execute("INSERT INTO federated_data VALUES (?, ?, ?)", (uid.encode(), blob, len(texts)))


def test_official_mirror_export_is_reproducible_capped_and_atomic(tmp_path):
    from fltest.data.export_stackoverflow import export_users

    train, heldout = tmp_path / "train.sqlite", tmp_path / "heldout.sqlite"
    make_fedjax_sqlite(train, ("1", "2", "3"))
    make_fedjax_sqlite(heldout, ("10", "20"))
    one = export_users(train, heldout, tmp_path / "one", train_users=2, heldout_users=1, max_sentences=2)
    two = export_users(train, heldout, tmp_path / "two", train_users=2, heldout_users=1, max_sentences=2)
    assert one == two
    assert one["rows"] == {"train": 4, "heldout": 2}
    assert not set(one["users"]["train"]) & set(one["users"]["heldout"])
    assert (tmp_path / "one/export_manifest.json").is_file()
    with pytest.raises(FileExistsError):
        export_users(train, heldout, tmp_path / "one", train_users=2, heldout_users=1)
    with pytest.raises(ValueError, match="only 3 available"):
        export_users(train, heldout, tmp_path / "failed", train_users=4, heldout_users=1)
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".partial-*"))


def test_original_tff_sqlite_export_needs_no_tensorflow(tmp_path):
    from fltest.data.export_stackoverflow import _tff_example_class, export_users

    path = tmp_path / "tff.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE client_metadata(client_id TEXT, split_name TEXT, num_examples INTEGER)")
        connection.execute("CREATE TABLE examples(split_name TEXT, client_id TEXT, serialized_example_proto BLOB)")
        for split, user in (("train", "1"), ("heldout", "10")):
            example = _tff_example_class()()
            example.features.feature["tokens"].bytes_list.value.append(b"a sentence")
            connection.execute("INSERT INTO client_metadata VALUES (?, ?, 1)", (user, split))
            connection.execute("INSERT INTO examples VALUES (?, ?, ?)", (split, user, example.SerializeToString()))
    manifest = export_users(path, path, tmp_path / "export", source_format="tff", train_users=1, heldout_users=1)
    assert manifest["rows"] == {"train": 1, "heldout": 1}


@pytest.mark.parametrize("name", ["median", "trimmed_mean"])
def test_blocked_robust_aggregation_matches_dense_oracle_across_block_and_tensor_boundaries(name):
    from fltest.core.registry import DEFENSES
    import fltest.defenses  # noqa: F401

    updates = [[(np.arange(257 * 257, dtype=np.float32).reshape(257, 257) + cid).T,
                np.array([cid, cid + 1], np.int64)] for cid in range(5)]
    context = HookContext(updates_and_weights=[(update, 1) for update in updates])
    DEFENSES.get(name)().before_aggregate(context)
    actual = context.updates_and_weights[0][0]
    for layer in range(2):
        dense = np.stack([update[layer].astype(np.float64) for update in updates])
        expected = np.median(dense, axis=0) if name == "median" else np.sort(dense, axis=0)[1:-1].mean(axis=0)
        assert np.array_equal(actual[layer], expected.astype(updates[0][layer].dtype))


def test_blocked_krum_distances_keep_small_differences_between_large_common_weights():
    from fltest.defenses._robust import squared_distances

    updates = [[np.full(65538, 1e9 + cid * .001, np.float64), np.array([cid * .1])]
               for cid in range(5)]
    expected = np.array([[sum(np.sum((a - b) ** 2) for a, b in zip(left, right))
                          for right in updates] for left in updates])
    assert np.allclose(squared_distances(updates), expected, atol=1e-10)


def test_full_model_fldetector_rejects_a_cohort_that_exceeds_driver_memory(monkeypatch):
    from fltest.defenses.fldetector import FLDetectorDefense

    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=192 * 1024**3))
    weights = [SimpleNamespace(size=360_000_000, nbytes=360_000_000 * 4)]
    large = so_spec(num_clients=1000, dataset_partitions=1000, clients_per_round=64)
    with pytest.raises(ValueError, match="reduce clients_per_round"):
        FLDetectorDefense().before_simulation(HookContext(cfg=large, global_state=weights))
    FLDetectorDefense(window_size=1).before_simulation(HookContext(cfg=so_spec(), global_state=weights))


def test_large_cohort_identity_discovery_is_concurrent_and_cached(monkeypatch):
    from threading import Barrier, Lock
    from flwr.common import Code, FitIns, ndarrays_to_parameters
    from flwr.server.strategy import FedAvg
    from fltest.frameworks.flower.server import HookedFedAvg

    barrier, lock, calls = Barrier(2), Lock(), []
    def properties(cid):
        with lock:
            calls.append(cid)
        barrier.wait(timeout=5)
        return SimpleNamespace(status=SimpleNamespace(code=Code.OK), properties={"cid": cid})
    proxies = [SimpleNamespace(cid=f"proxy-{cid}", get_properties=lambda *args, cid=cid, **kwargs: properties(cid))
               for cid in range(2)]
    monkeypatch.setattr(FedAvg, "configure_fit", lambda *args: [
        (proxy, FitIns(ndarrays_to_parameters([]), {})) for proxy in proxies
    ])
    strategy = HookedFedAvg(HookRunner(), so_spec(clients_per_round=1), {})
    first = strategy.configure_fit(1, ndarrays_to_parameters([]), None)
    second = strategy.configure_fit(1, ndarrays_to_parameters([]), None)
    assert sorted(calls) == [0, 1]
    assert [proxy.cid for proxy, _ in first] == [proxy.cid for proxy, _ in second]
