"""Output-only no-repeat n-gram blocking for decoder-only generation.

HF's no_repeat_ngram_size runs over prompt + output, so on a decoder-only LM it also
forbids copying any n-gram from the source. This processor only looks at the generated
part (positions >= plen of the left-padded batch): an n-gram may occur at most once
in the output; copying from the source stays allowed.

The n-gram length is given in words (OUT_NGRAM_WORDS) and converted to tokens with the
model's tokens-per-word ratio on training summaries, so it means the same span for every
tokenizer (SinLlama Sinhala ~1.5 tok/word -> 6 tokens for 4 words; llama-3-8b Sinhala far more).
Vectorized on the GPU (unfold + compare), O(rows x generated x n) per step.
"""
import torch


class OutputNoRepeat:
    def __init__(self, n, plen):
        self.n, self.plen = n, plen

    def __call__(self, input_ids, scores):
        n, gen = self.n, input_ids[:, self.plen:]
        L = gen.shape[1]
        if L < n:
            return scores
        win = gen.unfold(1, n, 1)                                  # (rows, L-n+1, n): every complete n-gram
        hit = (win[:, :, :n - 1] == gen[:, None, L - n + 1:]).all(-1)  # its first n-1 tokens = current suffix
        b, w = hit.nonzero(as_tuple=True)
        if b.numel():
            scores[b, win[b, w, n - 1]] = -float("inf")
        return scores


def ngram_tokens(tok, texts, words):
    """Token length of a `words`-word span for this tokenizer (median-free ratio over texts)."""
    texts = [t for t in texts if t.strip()][:500]
    nw = sum(len(t.split()) for t in texts)
    nt = sum(len(tok(" " + t, add_special_tokens=False).input_ids) for t in texts)
    return max(2, round(words * nt / max(1, nw)))


def reference_impl(rows, n, plen):
    """Slow pure-Python version (the one used in gen_1shot.py) for the unit test."""
    out = []
    for row in rows:
        row = row[plen:]
        ban = set()
        if len(row) >= n:
            pre = tuple(row[len(row) - n + 1:])
            for i in range(len(row) - n + 1):
                if tuple(row[i:i + n - 1]) == pre:
                    ban.add(row[i + n - 1])
        out.append(ban)
    return out


if __name__ == "__main__":
    import random
    rng = random.Random(0)
    for trial in range(300):
        n, plen, L, V = rng.randint(2, 7), rng.randint(0, 5), rng.randint(0, 40), rng.randint(2, 6)
        rows = [[rng.randrange(V) for _ in range(plen + L)] for _ in range(rng.randint(1, 5))]
        sc = OutputNoRepeat(n, plen)(torch.tensor(rows, dtype=torch.long).reshape(len(rows), plen + L),
                                     torch.zeros(len(rows), V))
        got = [set(torch.nonzero(torch.isinf(s)).flatten().tolist()) for s in sc]
        assert got == reference_impl(rows, n, plen), (trial, rows, n, plen)
    print("ok: vectorized == reference on 300 random cases")
