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
