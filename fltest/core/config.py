"""Configuration schema for FLTest (``test_conf.yaml``).

Two layers:

* :class:`TestConfig` — the raw top-level document. Any FL knob may be a scalar *or a
  list*; a list marks that knob for **config fuzzing** (the orchestrator expands the
  cartesian product of all list-valued knobs). The ``runs`` block lists the frameworks
  (and optional per-run overrides) to execute — this is what enables cross-framework
  differential testing on one config.
* :class:`RunSpec` — a single fully-resolved, flat run that a :class:`FrameworkAdapter`
  consumes. The orchestrator produces one ``RunSpec`` per (fuzzed param-set × run) cell.

Derived fields (``channels``, ``num_classes``) come from the dataset metadata so users
never specify them by hand.
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator

ScalarOrList = Union[Any, List[Any]]


class ClientResources(BaseModel):
    num_cpus: float = Field(default=1, gt=0)
    num_gpus: float = Field(default=0, ge=0)

    model_config = {"extra": "forbid"}


class StackOverflowConfig(BaseModel):
    train_path: str
    heldout_path: str
    partition_by: Literal["user_id"] = "user_id"
    max_heldout_users: int = Field(default=200, gt=0)

    model_config = {"extra": "forbid"}


class MedicalConfig(BaseModel):
    pubmedqa_revision: Optional[str] = None
    pubmedqa_max_samples: int = Field(default=128, gt=0)
    pubmedqa_max_prompt_tokens: int = Field(default=1024, ge=16)
    max_new_tokens: int = Field(default=128, gt=0)

    model_config = {"extra": "forbid"}


class FinanceBenchmarkConfig(BaseModel):
    fpb_revision: str = "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964"
    fiqa_revision: str = "74b7dd5d4fc61e0fa5d979bef2c53111ea69c58a"
    tfns_revision: str = "ccbe24de388e287beb92dd393a335c376b350ac3"
    max_samples_per_benchmark: Optional[int] = Field(default=None, gt=0)
    max_total_tokens: int = Field(default=512, ge=16)
    max_new_tokens: Optional[int] = Field(default=None, gt=0)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_generation(self):
        if self.max_new_tokens is not None and self.max_new_tokens >= self.max_total_tokens:
            raise ValueError("max_new_tokens must leave room for the benchmark prompt")
        if any(not value.strip() for value in (self.fpb_revision, self.fiqa_revision, self.tfns_revision)):
            raise ValueError("Finance benchmark revisions must be nonempty")
        return self


class CosineRoundSchedule(BaseModel):
    name: Literal["cosine_over_rounds"] = "cosine_over_rounds"
    min_lr: float = Field(default=1e-6, ge=0, allow_inf_nan=False)

    model_config = {"extra": "forbid"}


class LearningGapConfig(BaseModel):
    enabled: bool = True
    metric: Literal["accuracy", "loss", "finance_benchmark_accuracy"] = "accuracy"
    min_improvement: float = Field(default=0.02, ge=0, allow_inf_nan=False)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_threshold(self):
        if self.metric != "loss" and self.min_improvement > 1:
            raise ValueError("Accuracy min_improvement must be a fraction in [0, 1]")
        return self


class CausalLMConfig(BaseModel):
    """Pretrained LM training and task-specific data settings."""

    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None
    dataset_revision: Optional[str] = None
    precision: Literal["fp32", "fp16"] = "fp16"
    quantization: Optional[Literal["4bit"]] = "4bit"
    lora_r: int = Field(default=32, gt=0)
    lora_alpha: int = Field(default=64, gt=0)
    seq_len: int = Field(default=512, ge=16)
    local_steps: int = Field(default=10, gt=0)
    gradient_checkpointing: bool = True
    holdout_fraction: float = Field(default=0.1, gt=0, lt=1)
    max_train_samples_per_client: Optional[int] = Field(default=None, gt=0)
    checkpoint_dir: str = "reports/adapters"
    method: Literal["lora", "full"] = "lora"
    stackoverflow: Optional[StackOverflowConfig] = None
    medical: Optional[MedicalConfig] = None
    micro_batch_size: Optional[int] = Field(default=None, gt=0)
    grad_accum_steps: int = Field(default=1, gt=0)
    attn_implementation: Literal["eager", "sdpa"] = "eager"
    lr_schedule: Optional[CosineRoundSchedule] = None
    learning_gap: LearningGapConfig = Field(default_factory=LearningGapConfig)
    finance_benchmarks: Optional[FinanceBenchmarkConfig] = None

    model_config = {"extra": "forbid"}

    def run_settings(self):
        """Keep existing Finance run identities when the new options are unused."""
        values = self.model_dump()
        if self.method == "lora":
            values.pop("method")
        if self.stackoverflow is None:
            values.pop("stackoverflow")
        if self.medical is None:
            values.pop("medical")
        if self.micro_batch_size is None:
            values.pop("micro_batch_size")
        if self.grad_accum_steps == 1:
            values.pop("grad_accum_steps")
        if self.attn_implementation == "eager":
            values.pop("attn_implementation")
        if self.lr_schedule is None:
            values.pop("lr_schedule")
        if self.learning_gap == LearningGapConfig():
            values.pop("learning_gap")
        if self.finance_benchmarks is None:
            values.pop("finance_benchmarks")
        return values


class AttackSpec(BaseModel):
    """A built-in attack to compose onto a run (by registry name)."""

    name: str
    params: Dict[str, Any] = Field(default_factory=dict)
    target_clients: Optional[List[int]] = None  # None => attack decides (often all)


class DefenseSpec(BaseModel):
    """A built-in defense/PPFL technique to compose onto a run (by registry name)."""

    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class DifferentialSpec(BaseModel):
    """Differential-testing settings (slide 21)."""

    enabled: bool = True
    # cross_framework: compare final metric across runs that differ only by framework.
    # determinism: re-run each spec and require identical results.
    mode: str = "cross_framework"
    metric: str = "accuracy"
    tolerance: float = 0.05


class MetamorphicRelation(BaseModel):
    """One metamorphic relation to check (slide 22).

    ``relation`` selects the transform+rule pair, e.g.:
      * ``clients_scale``    — N -> 2N clients (IID) must not drop accuracy beyond tolerance.
      * ``rounds_monotonic`` — more rounds must not decrease accuracy beyond tolerance.
      * ``attack_strength``  — stronger attack must not *increase* accuracy (non_increasing).
      * ``dp_noise``         — more DP noise must not increase accuracy (utility non_increasing).
    """

    relation: str
    parameter: Optional[str] = None
    metric: str = "accuracy"
    values: Optional[List[Any]] = None
    tolerance: float = 0.05


class TestingSpec(BaseModel):
    differential: Optional[DifferentialSpec] = None
    metamorphic: List[MetamorphicRelation] = Field(default_factory=list)


#: Byzantine-robust aggregation rules.
ROBUST_AGGREGATORS = ("krum", "trimmed_mean", "median")
#: Defenses that replace the aggregation rule rather than perturbing a client update.
#: ``mpc_aggregation`` belongs here because it computes the aggregate itself (in a finite
#: ring) instead of letting the backend average; ``secure_aggregation`` does not, since its
#: masks cancel inside plain FedAvg.
AGGREGATION_DEFENSES = ROBUST_AGGREGATORS + ("mpc_aggregation",)

# Knobs that participate in config fuzzing when given as a list.
FUZZABLE_KNOBS = (
    "dataset",
    "data_distribution",
    "model_name",
    "num_clients",
    "num_rounds",
    "client_epochs",
    "client_lr",
    "client_batch_size",
    "dirichlet_alpha",
    "classes_per_partition",
    "optimizer",
)


class RunSpec(BaseModel):
    """A fully-resolved single run consumed by a FrameworkAdapter."""

    run_id: str
    run_name: str
    framework: str
    task: Literal["classification", "causal_lm"] = "classification"
    lm: Optional[CausalLMConfig] = None
    clients_per_round: Optional[int] = Field(default=None, gt=0)
    client_resources: Optional[ClientResources] = None

    # reproducibility / hardware
    seed: int = 786
    device: str = "cpu"
    deterministic: bool = True
    total_cpus: int = 4
    total_gpus: int = 0

    # data
    dataset: str = "mnist"
    data_distribution: str = "iid"
    dirichlet_alpha: float = 0.5
    classes_per_partition: int = 2
    dataset_partitions: int = 100  # how finely to partition before selecting num_clients shards

    # model
    model_name: str = "LeNet"
    channels: int = 1
    num_classes: int = 10
    tokenizer: str = ""  # text only; defaults to the Hugging Face model's own tokenizer

    # FL params
    num_clients: int = 10
    num_rounds: int = 10
    client_epochs: int = 1
    client_lr: float = 0.01
    client_batch_size: int = 32
    server_batch_size: int = 256
    max_test_data_size: int = 2048
    optimizer: str = "SGD"
    loss_fn: str = "CrossEntropyLoss"

    # composed plugins
    attacks: List[AttackSpec] = Field(default_factory=list)
    defenses: List[DefenseSpec] = Field(default_factory=list)
    metrics: List[str] = Field(default_factory=lambda: ["accuracy", "loss"])

    # cache paths
    model_cache_path: str = "data/models_cache"
    dataset_cache_path: str = "data/dataset_cache"
    fw_cache_path: str = "data/caches"

    extras: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def validate_task(self):
        uses_flower_resources = self.clients_per_round is not None or self.client_resources is not None
        reference_lm = self.task == "causal_lm" and self.framework == "reference"
        if uses_flower_resources and self.framework not in ("flwr", "flower") and not reference_lm:
            raise ValueError("clients_per_round and client_resources currently support framework: flwr")
        if self.clients_per_round is not None and self.clients_per_round > self.num_clients:
            raise ValueError("clients_per_round must not exceed num_clients")
        if self.task != "causal_lm":
            if self.lm is not None:
                raise ValueError("lm settings require task: causal_lm")
            if set(self.metrics) & {"next_token_accuracy", "perplexity", "pubmedqa_accuracy", "fpb_accuracy",
                                    "fiqa_accuracy", "tfns_accuracy", "finance_benchmark_accuracy"}:
                raise ValueError("LM task metrics require their corresponding causal_lm application")
            return self
        if self.lm is None:
            raise ValueError("task: causal_lm requires an lm settings block")
        if self.framework not in ("flwr", "flower", "reference"):
            raise ValueError("causal_lm supports framework: flwr or reference")
        finance = self.dataset.removeprefix("hf:") == "flwrlabs/fingpt-sentiment-train"
        medical = self.dataset.removeprefix("hf:") == "flwrlabs/medical-meadow-medical-flashcards"
        stackoverflow = self.dataset == "stackoverflow"
        if not finance and not stackoverflow and not medical:
            raise ValueError("causal_lm supports flwrlabs/fingpt-sentiment-train, medical flashcards, or stackoverflow")
        if not self.model_name.startswith("hf:"):
            raise ValueError("causal_lm requires a pretrained model_name starting with hf:")
        if self.lm.finance_benchmarks is not None and not finance:
            raise ValueError("lm.finance_benchmarks requires the Finance dataset")
        if (self.lm.learning_gap.metric == "finance_benchmark_accuracy"
                and self.lm.finance_benchmarks is None):
            raise ValueError("finance_benchmark_accuracy learning gaps require lm.finance_benchmarks")
        if finance or medical:
            application = "Medical" if medical else "Finance"
            if self.data_distribution != "iid" or self.dataset_partitions != self.num_clients:
                raise ValueError(f"{application} causal_lm requires IID data with dataset_partitions == num_clients")
            if self.lm.method != "lora" or self.lm.stackoverflow is not None:
                raise ValueError(f"{application} causal_lm requires LoRA without Stack Overflow data settings")
            if medical != (self.lm.medical is not None):
                raise ValueError("Medical causal_lm requires lm.medical; other tasks must omit it")
        else:
            if self.lm.medical is not None:
                raise ValueError("lm.medical requires the medical flashcards dataset")
            if self.lm.stackoverflow is None or self.lm.method != "full" or self.lm.quantization is not None:
                raise ValueError("Stack Overflow requires lm.stackoverflow, method: full, and quantization: null")
            if self.data_distribution != "by_user" or self.dataset_partitions != self.num_clients:
                raise ValueError("Stack Overflow requires by_user data with dataset_partitions == num_clients")
        self._validate_lm_plugins()
        if self.num_clients < 1 or self.num_rounds < 1 or self.client_batch_size < 1:
            raise ValueError("causal_lm requires positive clients, rounds, and batch size")
        if self.lm.micro_batch_size is None:
            if self.lm.grad_accum_steps != 1:
                raise ValueError("grad_accum_steps requires micro_batch_size")
        elif self.lm.micro_batch_size * self.lm.grad_accum_steps != self.client_batch_size:
            raise ValueError("micro_batch_size * grad_accum_steps must equal client_batch_size")
        if (self.max_test_data_size < 1 or self.server_batch_size < 1
                or not math.isfinite(self.client_lr) or self.client_lr <= 0):
            raise ValueError("causal_lm requires positive evaluation sizes and learning rate")
        if self.lm.lr_schedule is not None and self.lm.lr_schedule.min_lr > self.client_lr:
            raise ValueError("lr_schedule.min_lr must not exceed client_lr (the maximum learning rate)")
        if self.optimizer not in ("Adam", "AdamW", "SGD"):
            raise ValueError("causal_lm supports Adam, AdamW, or SGD")
        if self.loss_fn != "CrossEntropyLoss":
            raise ValueError("causal_lm requires CrossEntropyLoss on response tokens")
        if self.client_epochs != 1:
            raise ValueError("causal_lm uses lm.local_steps; leave client_epochs at 1")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("causal_lm supports device: cpu or cuda")
        if self.device != "cuda" and (self.lm.precision == "fp16" or self.lm.quantization):
            raise ValueError("causal_lm fp16 and 4bit loading require device: cuda")
        if self.client_resources is None:
            raise ValueError("causal_lm requires explicit client_resources")
        if self.device == "cuda" and self.client_resources.num_gpus <= 0:
            raise ValueError("CUDA clients require client_resources.num_gpus > 0")
        return self

    def _validate_lm_plugins(self):
        from fltest.data.finance_labels import FINANCE_LABELS

        stackoverflow = self.dataset == "stackoverflow"
        medical = self.lm.medical is not None
        allowed_metrics = {"accuracy", "loss"}
        if stackoverflow:
            allowed_metrics |= {"next_token_accuracy", "perplexity"}
        if medical:
            allowed_metrics.add("pubmedqa_accuracy")
        if self.lm.finance_benchmarks is not None:
            allowed_metrics |= {"fpb_accuracy", "fiqa_accuracy", "tfns_accuracy", "finance_benchmark_accuracy"}
        if set(self.metrics) - allowed_metrics:
            raise ValueError(f"Unsupported causal_lm metrics; choose from {sorted(allowed_metrics)}")
        allowed = {
            "label_flip": {"mapping"},
            "backdoor": {"trigger", "target_label", "infection_rate"},
            "membership_inference": {"target_client", "max_samples"},
            "sign_flip": {"scale"}, "gaussian": {"sigma", "seed"},
        }
        if stackoverflow:
            allowed.pop("label_flip")
            allowed["backdoor"] = {"trigger", "target_word", "infection_rate"}
            allowed["membership_inference"] = {"unit", "max_samples", "max_users"}
        if medical:
            allowed.pop("label_flip")
            allowed["backdoor"] = {"trigger", "target_answer", "infection_rate"}
        names = [attack.name for attack in self.attacks]
        if len(names) != len(set(names)):
            raise ValueError("causal_lm requires unique attack names")
        if sum(name in ("backdoor", "label_flip") for name in names) > 1:
            raise ValueError("causal_lm supports one text poisoning attack per run")
        if "membership_inference" in names and any(n in names for n in ("backdoor", "label_flip")):
            raise ValueError("causal_lm membership probes currently require unpoisoned training records")
        for attack in self.attacks:
            if attack.name not in allowed or set(attack.params) - allowed[attack.name]:
                raise ValueError(f"Unsupported causal_lm attack or parameters: {attack.name}")
            if attack.target_clients is not None and any(
                cid < 0 or cid >= self.num_clients for cid in attack.target_clients
            ):
                raise ValueError("Attack target_clients must be valid partition IDs")
            if attack.target_clients == []:
                raise ValueError("Use explicit attack target_clients or omit the field for all clients")
            p = attack.params
            if attack.name == "label_flip" and "mapping" in p:
                mapping = p["mapping"]
                if not isinstance(mapping, dict) or any(
                    src not in FINANCE_LABELS or dst not in FINANCE_LABELS for src, dst in mapping.items()
                ):
                    raise ValueError("Finance label_flip mapping must use the nine sentiment labels")
            if attack.name == "backdoor":
                if not isinstance(p.get("trigger"), str) or not p["trigger"].strip():
                    raise ValueError("Text backdoor requires a nonempty trigger string")
                if stackoverflow:
                    word = p.get("target_word")
                    if not isinstance(word, str) or len(word.split()) != 1:
                        raise ValueError("Stack Overflow backdoor requires a single target_word")
                elif medical:
                    if not isinstance(p.get("target_answer"), str) or not p["target_answer"].strip():
                        raise ValueError("Medical backdoor requires a nonempty target_answer")
                elif p.get("target_label") not in FINANCE_LABELS:
                    raise ValueError("Finance backdoor target_label must be a sentiment label")
                if not 0 <= p.get("infection_rate", 0.3) <= 1:
                    raise ValueError("infection_rate must be in [0, 1]")
            if attack.name == "membership_inference":
                if stackoverflow:
                    if p.get("unit") != "user":
                        raise ValueError("Stack Overflow membership inference requires unit: user")
                    if type(p.get("max_users", 128)) is not int or p.get("max_users", 128) < 1:
                        raise ValueError("max_users must be a positive integer")
                if (type(p.get("target_client", 0)) is not int
                        or type(p.get("max_samples", 512)) is not int
                        or not 0 <= p.get("target_client", 0) < self.num_clients
                        or p.get("max_samples", 512) < 1):
                    raise ValueError("Invalid membership target_client or max_samples")
        supported = {
            "norm_clip", "gradient_noise", "median", "trimmed_mean", "krum",
            "secure_aggregation", "mpc_aggregation", "fldetector",
        }
        defenses = [d.name for d in self.defenses]
        if medical and "fldetector" in defenses:
            raise ValueError("Medical application does not support fldetector with its small participating cohort")
        if set(defenses) - supported or len(defenses) != len(set(defenses)):
            raise ValueError("Unsupported or duplicate causal_lm defense")
        aggregators = {"median", "trimmed_mean", "krum", "mpc_aggregation"}
        if sum(name in aggregators for name in defenses) > 1:
            raise ValueError("Choose one causal_lm aggregation defense")
        if "secure_aggregation" in defenses:
            if set(defenses) - {"secure_aggregation", "norm_clip", "gradient_noise"}:
                raise ValueError("secure_aggregation requires FedAvg without server-side filtering")
            if defenses[-1] != "secure_aggregation":
                raise ValueError("secure_aggregation must follow client clipping and noise")
            secure = next(d for d in self.defenses if d.name == "secure_aggregation")
            if "num_participants" in secure.params:
                raise ValueError("causal_lm secure_aggregation derives participants from the selected clients")
        participants = self.clients_per_round or self.num_clients
        for defense in self.defenses:
            p = defense.params
            if defense.name == "krum" and (p.get("num_byzantine", 1) < 0 or
                                           participants <= 2 * p.get("num_byzantine", 1) + 2):
                raise ValueError("Krum requires more than 2*f+2 participating clients")
            if defense.name == "trimmed_mean" and not 0 <= 2 * p.get("trim", 1) < participants:
                raise ValueError("trimmed_mean requires 0 <= 2*trim < participating clients")
            if defense.name in ("norm_clip", "gradient_noise") and not p.get("clip_norm", 1.0) > 0:
                raise ValueError("clip_norm must be positive")
            if defense.name == "gradient_noise" and not p.get("sigma", 0.01) >= 0:
                raise ValueError("sigma must be nonnegative")

    def tokenizer_id(self) -> str:
        """Tokenizer to encode a text dataset with.

        An explicit ``tokenizer`` wins. Otherwise a Hugging Face model brings its own, which
        is what keeps a text config down to one line naming the model.
        """
        if self.tokenizer:
            return self.tokenizer
        if self.model_name.startswith("hf:"):
            return self.model_name[len("hf:"):]
        return ""

    def partitioner_kwargs(self) -> Dict[str, Any]:
        if self.data_distribution == "dirichlet":
            return {"alpha": self.dirichlet_alpha}
        if self.data_distribution == "pathological":
            return {"classes_per_partition": self.classes_per_partition}
        return {}

    def aggregation(self) -> str:
        """Name the rule that combines client updates.

        FedAvg is the default everywhere. A robust-aggregation defense replaces it at
        ``before_aggregate``, and that substitution is the whole point of configuring one,
        so it belongs in the report rather than being inferred from the defense list.
        """
        for defense in self.defenses:
            if defense.name in AGGREGATION_DEFENSES:
                return defense.name
        return "fedavg"

    def summary(self) -> Dict[str, Any]:
        """Compact, fully-resolved parameter annotation for reports and logs.

        Distribution-specific knobs are only included when they apply, so e.g.
        ``dirichlet_alpha`` is None for IID runs (where it has no effect).
        """
        summary = {
            "framework": self.framework,
            "dataset": self.dataset,
            "data_distribution": self.data_distribution,
            "dirichlet_alpha": self.dirichlet_alpha if self.data_distribution == "dirichlet" else None,
            "classes_per_partition": (
                self.classes_per_partition if self.data_distribution == "pathological" else None
            ),
            "model_name": self.model_name,
            "aggregation": self.aggregation(),
            "num_clients": self.num_clients,
            "num_rounds": self.num_rounds,
            "client_epochs": self.client_epochs,
            "client_lr": self.client_lr,
            "client_batch_size": self.client_batch_size,
            "optimizer": self.optimizer,
            "seed": self.seed,
            "attacks": [
                {"name": a.name, "params": a.params, "target_clients": a.target_clients}
                for a in self.attacks
            ],
            "defenses": [{"name": d.name, "params": d.params} for d in self.defenses],
            "metrics": list(self.metrics),
        }
        if self.task == "causal_lm":
            summary.update(task=self.task, lm=self.lm.run_settings(), tokenizer=self.tokenizer_id())
        if self.clients_per_round is not None:
            summary["clients_per_round"] = self.clients_per_round
        if self.client_resources is not None:
            summary["client_resources"] = self.client_resources.model_dump()
        return summary


class TestConfig(BaseModel):
    """Raw top-level ``test_conf.yaml``. Scalar fields may be lists (fuzzed)."""

    __test__ = False  # not a pytest test class despite the "Test" prefix

    name: str = "fltest_run"
    task: Literal["classification", "causal_lm"] = "classification"
    lm: Optional[CausalLMConfig] = None
    clients_per_round: Optional[int] = Field(default=None, gt=0)
    client_resources: Optional[ClientResources] = None
    seed: int = 786
    device: str = "cpu"
    deterministic: bool = True
    total_cpus: int = 4
    total_gpus: int = 0

    tokenizer: str = ""  # text only; defaults to the Hugging Face model's own tokenizer

    dataset: ScalarOrList = "mnist"
    data_distribution: ScalarOrList = "iid"
    dirichlet_alpha: ScalarOrList = 0.5
    classes_per_partition: ScalarOrList = 2
    dataset_partitions: int = 100

    model_name: ScalarOrList = "LeNet"
    num_clients: ScalarOrList = 10
    num_rounds: ScalarOrList = 10
    client_epochs: ScalarOrList = 1
    client_lr: ScalarOrList = 0.01
    client_batch_size: ScalarOrList = 32
    server_batch_size: int = 256
    max_test_data_size: int = 2048
    optimizer: ScalarOrList = "SGD"
    loss_fn: str = "CrossEntropyLoss"

    # One run per framework (with optional per-run overrides). Defaults to a single
    # reference run if omitted.
    runs: List[Dict[str, Any]] = Field(default_factory=lambda: [{"framework": "reference"}])

    attacks: List[AttackSpec] = Field(default_factory=list)
    defenses: List[DefenseSpec] = Field(default_factory=list)
    metrics: List[str] = Field(default_factory=lambda: ["accuracy", "loss"])
    testing: TestingSpec = Field(default_factory=TestingSpec)

    model_cache_path: str = "data/models_cache"
    dataset_cache_path: str = "data/dataset_cache"
    fw_cache_path: str = "data/caches"

    model_config = {"extra": "allow"}

    def derived_channels_classes(self, dataset_name: str):
        # Imported lazily: fltest.data.datasets pulls in torch and flwr-datasets, and
        # keeping this module light is what lets `fltest list` run without loading them.
        from fltest.data.datasets import dataset_meta

        return dataset_meta(dataset_name)


def load_config(path: str | Path) -> TestConfig:
    """Load and validate a ``test_conf.yaml`` into a :class:`TestConfig`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    return TestConfig(**data)
