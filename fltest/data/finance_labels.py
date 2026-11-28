"""The original nine FinGPT sentiment classes and their polarity reversal."""

FINANCE_LABELS = frozenset({
    "negative", "positive", "neutral", "strong negative", "strong positive",
    "moderately negative", "moderately positive", "mildly negative", "mildly positive",
})
POLARITY_FLIP = {
    label: label.replace("positive", "negative") if "positive" in label
    else label.replace("negative", "positive") for label in FINANCE_LABELS
}
