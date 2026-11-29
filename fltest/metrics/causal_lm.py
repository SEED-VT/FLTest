"""Task metrics calculated directly by the next-token evaluator."""

from fltest.core.registry import register_metric
from fltest.metrics.base import MetricListenerBaseClass


@register_metric("next_token_accuracy")
class NextTokenAccuracyListener(MetricListenerBaseClass):
    HOOKS = ()


@register_metric("perplexity")
class PerplexityListener(MetricListenerBaseClass):
    HOOKS = ()


@register_metric("pubmedqa_accuracy")
class PubMedQAAccuracyListener(MetricListenerBaseClass):
    HOOKS = ()


@register_metric("fpb_accuracy")
@register_metric("fiqa_accuracy")
@register_metric("tfns_accuracy")
@register_metric("finance_benchmark_accuracy")
class FinanceBenchmarkAccuracyListener(MetricListenerBaseClass):
    HOOKS = ()
