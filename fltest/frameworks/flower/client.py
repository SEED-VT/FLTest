"""Flower NumPyClient that emits FLTest client-side hooks inside Ray workers.

The hook runner is rebuilt *in the worker* from the (picklable) ``RunSpec`` via
``build_hook_runner`` — closures are never shipped across processes. Metrics that
client-side hooks record (e.g. DLG reconstruction quality) are returned in the fit-metrics
dict so the server can surface them, since worker-side context does not propagate to the
driver otherwise.
"""

from __future__ import annotations

import socket
import gc
import json

import ray
from flwr.client import ClientApp, NumPyClient

from fltest.core import HookContext
from fltest.core.config import RunSpec
from fltest.core.wiring import build_hook_runner
from fltest.data.models import get_model, model_weight_sum, test, train
from fltest.frameworks.flower.utils import get_parameters, numeric_metrics, set_parameters


class FlowerClient(NumPyClient):
    def __init__(self, client_data, spec: RunSpec, cid: int, hook_runner):
        self.spec = spec
        self.cid = cid
        self.hook_runner = hook_runner
        self.trainloader = client_data
        self.net = None
        if spec.task != "causal_lm":
            self.net = get_model(
                spec.model_name, spec.model_cache_path, channels=spec.channels,
                num_classes=spec.num_classes, deterministic=spec.deterministic,
            ).to(spec.device)

    def get_properties(self, config):
        """Expose the stable partition ID before fit for selective rounds."""
        return {"cid": self.cid}

    def fit(self, parameters, config):
        spec = self.spec
        if spec.task == "causal_lm":
            return self.fit_causal_lm(parameters, config)
        set_parameters(self.net, parameters)
        rnd = int(config.get("server_round", 0))

        ctx_pre = HookContext(
            cfg=spec, framework="flwr", run_name=spec.run_name, round=rnd, client_id=self.cid,
            client_data=self.trainloader, global_state=parameters,
        )
        self.hook_runner.run("before_client_train", ctx_pre)
        loader = ctx_pre.client_data if ctx_pre.client_data is not None else self.trainloader

        train(
            self.net, loader, epochs=spec.client_epochs, device=spec.device,
            loss_fn=spec.loss_fn, optimizer_name=spec.optimizer, lr=spec.client_lr,
        )
        update = get_parameters(self.net)
        n_samples = sum(b["label"].size(0) for b in loader)

        ctx_post = HookContext(
            cfg=spec, framework="flwr", run_name=spec.run_name, round=rnd, client_id=self.cid,
            client_update=update, num_samples=n_samples, global_state=parameters, model=self.net,
        )
        self.hook_runner.run("after_client_train", ctx_post)
        update = ctx_post.client_update if ctx_post.client_update is not None else update

        metrics = {"cid": self.cid}
        metrics.update(numeric_metrics(ctx_pre.metrics))
        metrics.update(numeric_metrics(ctx_post.metrics))
        return update, n_samples, metrics

    def fit_causal_lm(self, parameters, config):
        import torch
        from fltest.data.causal_lm import (
            causal_manifest, causal_parameters, get_causal_model, manifest_field,
            set_causal_parameters, train_causal_model,
        )

        spec = self.spec
        rnd = int(config["server_round"])
        selected = tuple(json.loads(config["selected_clients"]))
        if spec.lm.lr_schedule is not None:
            from fltest.core.lm_protocol import validate_round_learning_rate

            validate_round_learning_rate(spec, rnd, config.get("learning_rate"))
        self.net = get_causal_model(spec)
        ctx = after = None
        try:
            key = manifest_field(spec)
            manifest = causal_manifest(self.net, spec)
            if manifest != config[key]:
                raise ValueError("LM parameter manifest differs between driver and client")
            set_causal_parameters(self.net, parameters, spec)
            ctx = HookContext(
                cfg=spec, framework="flwr", run_name=spec.run_name, round=rnd,
                client_id=self.cid, client_data=self.trainloader, global_state=parameters,
                selected_clients=selected,
            )
            self.hook_runner.run("before_client_train", ctx)
            loader = ctx.client_data if ctx.client_data is not None else self.trainloader
            if spec.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            training = {}
            loss, num_samples = train_causal_model(self.net, loader, spec, rnd, self.cid, training)
            update = causal_parameters(self.net, spec)
            after = HookContext(
                cfg=spec, framework="flwr", run_name=spec.run_name, round=rnd,
                client_id=self.cid, client_update=update, num_samples=num_samples,
                global_state=parameters, model=self.net,
                selected_clients=selected,
            )
            self.hook_runner.run("after_client_train", after)
            metrics = {
                "cid": self.cid, "train_loss": loss, key: manifest,
                "local_steps": spec.lm.local_steps, "host": socket.gethostname(),
                "trained_sample_ids": json.dumps(training["trained_sample_ids"]),
                "poisoned_samples": len(training["poisoned_sample_ids"]),
                "peak_memory_mib": torch.cuda.max_memory_reserved() / 1024**2
                if spec.device == "cuda" else 0.0,
            }
            metrics.update(numeric_metrics(ctx.metrics))
            metrics.update(numeric_metrics(after.metrics))
            if spec.lm.lr_schedule is not None:
                from fltest.core.lm_protocol import learning_rate_for_round

                metrics["learning_rate"] = learning_rate_for_round(spec, rnd)
            if spec.lm.micro_batch_size is not None:
                metrics.update(micro_batch_size=spec.lm.micro_batch_size,
                               grad_accum_steps=spec.lm.grad_accum_steps,
                               effective_batch_size=spec.client_batch_size)
            if spec.dataset == "stackoverflow":
                metrics["user_id"] = self.trainloader.dataset[0]["user_id"]
            update = after.client_update if after.client_update is not None else update
            return update, num_samples, metrics
        finally:
            if after is not None:
                after.model = None
            self.net = None
            gc.collect()
            if spec.device == "cuda":
                torch.cuda.empty_cache()

    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, acc = test(self.net, self.trainloader, self.spec.device, loss_fn=self.spec.loss_fn)
        return float(loss), len(self.trainloader), {"accuracy": float(acc)}


def client_loader(entry):
    """A client's loader, fetched from the object store when it was shared with a cluster."""
    return ray.get(entry) if isinstance(entry, ray.ObjectRef) else entry


def get_client_app(spec: RunSpec, c2loader) -> ClientApp:
    """Build the Flower ClientApp; hooks are reconstructed per-worker from ``spec``."""

    def client_fn(context):
        runner = build_hook_runner(spec)  # rebuilt in-worker from the picklable spec
        partition_id = context.node_config["partition-id"]
        return FlowerClient(client_loader(c2loader[partition_id]), spec, partition_id, runner).to_client()

    return ClientApp(client_fn=client_fn)
