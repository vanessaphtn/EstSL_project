"""Corpus scores for one dataset, split, language and pose condition."""

from sacrebleu.metrics import BLEU, CHRF


def translation_scores(predictions, references):
    """Score paired strings together, including any empty translations.

    Each BLEU-N is cumulative through order N. The full sentences, including
    their original case, are used even when loss labels were truncated.
    """
    if isinstance(predictions, str) or isinstance(references, str):
        raise TypeError("Pass lists of sentences, not individual strings")
    hypotheses, targets = list(predictions), list(references)
    if not targets or len(targets) != len(hypotheses):
        raise ValueError("Provide one prediction per reference and at least one pair")
    if any(not isinstance(s, str) or not s.strip() for s in targets):
        raise ValueError("Each reference must be a nonempty string")
    if any(not isinstance(s, str) for s in hypotheses):
        raise TypeError("Every prediction must be a string")

    scores = {}
    for order in range(1, 5):
        bleu = BLEU(
            max_ngram_order=order,
            tokenize="13a",
            lowercase=False,
            smooth_method="exp",
            effective_order=False,
        )
        scores[f"BLEU-{order}"] = bleu.corpus_score(hypotheses, [targets]).score
    # The four BLEU settings are identical apart from the order in the column name.
    scores["BLEU_signature"] = str(bleu.get_signature())

    for name, word_order in (("chrF", 0), ("chrF++", 2)):
        metric = CHRF(
            char_order=6,
            word_order=word_order,
            beta=2,
            lowercase=False,
            whitespace=False,
            eps_smoothing=False,
        )
        scores[name] = metric.corpus_score(hypotheses, [targets]).score
        scores[f"{name}_signature"] = str(metric.get_signature())
    return scores
