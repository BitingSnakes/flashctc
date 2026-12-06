# Copyright 2026-present Yehor Smoliakov. Licensed under the Apache License, Version 2.0.
"""Compare the pure Python decoder with the flashlight-text backend: speed and output agreement.

Uses the LibriSpeech logits from the test data. Without --kenlm it uses the small test LM; for
a realistic run pass a LibriSpeech n-gram, e.g. the lowercased 3-gram.pruned.1e-7.arpa and
librispeech-vocab.txt from https://www.openslr.org/11/:

    python scripts/benchmark_flashlight.py --kenlm lm.arpa --unigrams vocab.txt
"""

import argparse
import functools
import json
import logging
import os
import statistics
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from flashctc import build_ctcdecoder
from flashctc.flashlight_backend import FlashlightBeamSearchDecoderCTC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DATA = os.path.join(ROOT, "flashctc", "tests", "sample_data")
LABELS = [" ", *list("abcdefghijklmnopqrstuvwxyz'"), ""]


def word_errors(ref: str, hyp: str) -> Tuple[int, int]:
    """Return the word edit distance and the number of reference words."""
    r, h = ref.split(), hyp.split()
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, start=1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[len(h)], len(r)


def build_inputs(n_noisy: int, noise: float, repeat: int, seed: int) -> Dict[str, List[np.ndarray]]:
    """Build the benchmark utterances from the LibriSpeech test logits."""
    with open(os.path.join(SAMPLE_DATA, "libri_logits.json")) as f:
        clean = np.array(json.load(f), dtype=np.float64)
    rng = np.random.default_rng(seed)
    noisy = [clean + rng.normal(0, noise, clean.shape) for _ in range(n_noisy)]
    return {
        # short clips decode in milliseconds, so time ten of them
        "clean(10 clips)": [clean] * 10,
        f"noisy(sigma={noise})": noisy,
        f"long({repeat}x)": [np.vstack([clean] * repeat)],
    }


def time_decode(
    decode: Callable[[np.ndarray], str], utterances: Sequence[np.ndarray], runs: int
) -> Tuple[float, List[str]]:
    """Decode every utterance `runs` times; return median seconds per pass and the texts."""
    texts = [decode(u) for u in utterances]  # warm up caches
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        for u in utterances:
            decode(u)
        times.append(time.perf_counter() - start)
    return statistics.median(times), texts


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kenlm", default=os.path.join(SAMPLE_DATA, "bugs_bunny_kenlm.arpa"))
    parser.add_argument("--unigrams", help="file with one word per line (default: from arpa)")
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[25, 100])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--token-min-logp", type=float, default=-5.0)
    parser.add_argument("--beam-size-token", type=int, help="flashlight only, default all")
    parser.add_argument("--unk-score-offset", type=float, help="flashlight only")
    parser.add_argument("--beam-prune-logp", type=float, help="flashlight only")
    parser.add_argument("--noisy", type=int, default=10, help="number of noisy utterances")
    parser.add_argument("--noise", type=float, default=3.0, help="logit noise std")
    parser.add_argument("--repeat", type=int, default=10, help="length factor of the long input")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    unigrams = None
    if args.unigrams:
        with open(args.unigrams) as f:
            unigrams = [line.strip() for line in f if line.strip()]
    inputs = build_inputs(args.noisy, args.noise, args.repeat, seed=0)
    n_frames = {name: sum(len(u) for u in utts) for name, utts in inputs.items()}

    start = time.perf_counter()
    py = build_ctcdecoder(LABELS[:-1], args.kenlm, unigrams)
    py_build = time.perf_counter() - start
    for beam_width in args.beam_widths:
        start = time.perf_counter()
        fl = FlashlightBeamSearchDecoderCTC(
            LABELS,
            args.kenlm,
            unigrams,
            beam_width=beam_width,
            token_min_logp=args.token_min_logp,
            beam_size_token=args.beam_size_token,
            **{
                name: getattr(args, name)
                for name in ("unk_score_offset", "beam_prune_logp")
                if getattr(args, name) is not None
            },
        )
        fl_build = time.perf_counter() - start
        print(
            f"\n## beam_width={beam_width}  "
            f"(build: python {py_build:.1f}s, flashlight {fl_build:.1f}s)"
        )
        print("| input | frames | python s | flashlight s | speedup | same text | WER fl vs py |")
        print("|---|---|---|---|---|---|---|")
        for name, utts in inputs.items():
            py_time, py_texts = time_decode(
                functools.partial(
                    py.decode, beam_width=beam_width, token_min_logp=args.token_min_logp
                ),
                utts,
                args.runs,
            )
            fl_time, fl_texts = time_decode(fl.decode, utts, args.runs)
            same = sum(a == b for a, b in zip(py_texts, fl_texts, strict=True))
            pairs = [word_errors(a, b) for a, b in zip(py_texts, fl_texts, strict=True)]
            errs, words = (sum(pair[i] for pair in pairs) for i in (0, 1))
            print(
                f"| {name} | {n_frames[name]} | {py_time:.3f} | {fl_time:.3f} | "
                f"{py_time / fl_time:.1f}x | {same}/{len(utts)} | "
                f"{100 * errs / max(words, 1):.2f}% |"
            )
            for a, b in zip(py_texts, fl_texts, strict=True):
                if a != b:
                    print(f"|  | | py: `{a[:90]}` | fl: `{b[:90]}` | | | |")


if __name__ == "__main__":
    main()
