# Copyright 2021-present Kensho Technologies, LLC.
"""Experimental beam search backend built on flashlight-text.

Uses the C++ lexicon decoder of `flashlight-text <https://github.com/flashlight/text>`_ with a
KenLM word language model. Install it with ``pip install pyctcdecode[flashlight]``.

This backend covers the common case of a character alphabet with a KenLM model and a word list.
Compared to :class:`pyctcdecode.BeamSearchDecoderCTC` it:

- scores words outside the unigram list as the language model's unk word plus
  ``unk_score_offset``, like pyctcdecode, but only once the whole word has been seen,
- does not support BPE alphabets, hotwords, multiple language models or streaming
  (``decode_beams`` over the whole utterance only),
- looks ahead with the best language model score of each word prefix (trie smearing) instead of
  the unk penalty pyctcdecode gives prefixes that start no known word,
- applies ``token_min_logp`` by masking the tokens below it (except the best one) to the minimum
  log probability, so beam pruning rejects them early. ``beam_size_token`` additionally caps
  the number of tokens tried per frame.
"""

from __future__ import annotations

import logging
from typing import Collection, List, Optional

import numpy as np
from numpy.typing import NDArray

from .alphabet import Alphabet
from .constants import (
    DEFAULT_ALPHA,
    DEFAULT_BEAM_WIDTH,
    DEFAULT_BETA,
    DEFAULT_MIN_TOKEN_LOGP,
    DEFAULT_PRUNE_LOGP,
    DEFAULT_UNK_LOGP_OFFSET,
    LOG_BASE_CHANGE_FACTOR,
    MIN_TOKEN_CLIP_P,
)
from .decoder import NpFloat, OutputBeam, WordFrames, _to_log_probs
from .language_model import load_unigram_set_from_arpa


try:
    from flashlight.lib.text.decoder import (  # type: ignore
        CriterionType,
        LexiconDecoder,
        LexiconDecoderOptions,
        SmearingMode,
        Trie,
    )
    from flashlight.lib.text.decoder.kenlm import KenLM  # type: ignore
    from flashlight.lib.text.dictionary import create_word_dict  # type: ignore
except ImportError:  # pragma: no cover
    LexiconDecoder = None


logger = logging.getLogger(__name__)

UNK_WORD = "<unk>"
_SPECIAL_WORDS = {"<s>", "</s>", UNK_WORD}


def _spell_words(
    tokens: List[int], labels: List[str], blank_idx: int, sil_idx: int
) -> List[WordFrames]:
    """Spell the words of a frame-aligned CTC token sequence, with their (start, end) frames.

    Spelling from the tokens rather than the word ids also gives the text of out-of-vocabulary
    words, which the decoder only reports as the unk word.
    """
    words: List[WordFrames] = []
    chars: List[str] = []
    start = end = 0
    prev_token = blank_idx
    for frame_idx, token in enumerate(tokens):
        if token == sil_idx:
            if chars:
                words.append(("".join(chars), (start, end)))
                chars = []
        elif token != blank_idx:
            if token != prev_token:
                if not chars:
                    start = frame_idx
                chars.append(labels[token])
            end = frame_idx + 1
        prev_token = token
    if chars:
        words.append(("".join(chars), (start, end)))
    return words


class FlashlightBeamSearchDecoderCTC:
    """CTC beam search decoder using the flashlight-text lexicon decoder and KenLM."""

    def __init__(
        self,
        labels: List[str],
        kenlm_model_path: str,
        unigrams: Optional[Collection[str]] = None,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        unk_score_offset: float = DEFAULT_UNK_LOGP_OFFSET,
        beam_width: int = DEFAULT_BEAM_WIDTH,
        beam_prune_logp: float = DEFAULT_PRUNE_LOGP,
        token_min_logp: Optional[float] = DEFAULT_MIN_TOKEN_LOGP,
        beam_size_token: Optional[int] = None,
    ) -> None:
        """Build the decoder.

        Args:
            labels: class containing the labels for input logit matrices
            kenlm_model_path: path to kenlm n-gram language model (arpa or binary)
            unigrams: list of known word unigrams, read from the arpa file if not given
            alpha: weight for language model during shallow fusion
            beta: weight for length score adjustment of during scoring
            unk_score_offset: score added to words of the list that the language model maps
                to its unk word
            beam_width: maximum number of beams kept at each step
            beam_prune_logp: beams that are much worse than best beam will be pruned
            token_min_logp: tokens below this logp are skipped unless they are argmax of frame;
                None tries every token
            beam_size_token: maximum number of tokens tried per frame, all if None
        """
        if LexiconDecoder is None:
            raise ImportError(
                "The flashlight backend needs flashlight-text: "
                "pip install pyctcdecode[flashlight]"
            )
        alphabet = Alphabet.build_alphabet(labels)
        if alphabet.is_bpe:
            raise NotImplementedError("The flashlight backend does not support BPE alphabets.")
        self._labels = alphabet.labels
        if " " not in self._labels:
            raise ValueError("The flashlight backend needs a space token in the alphabet.")
        self._blank_idx = self._labels.index("")
        self._sil_idx = self._labels.index(" ")
        token_idx = {char: idx for idx, char in enumerate(self._labels)}

        if unigrams is None:
            unigrams = load_unigram_set_from_arpa(kenlm_model_path)
        # words the alphabet cannot spell can never be decoded
        words = sorted(
            {
                word
                for word in unigrams
                if word not in _SPECIAL_WORDS and word and all(c in token_idx for c in word)
            }
        )
        if len(words) < len(set(unigrams) - _SPECIAL_WORDS):
            logger.warning("Dropped unigrams that contain characters missing from the alphabet.")
        if not words:
            raise ValueError("No unigram can be spelled with the alphabet.")

        self._word_dict = create_word_dict({word: [] for word in words + [UNK_WORD]})
        self._lm = KenLM(kenlm_model_path, self._word_dict)
        unk_word_idx = self._word_dict.get_index(UNK_WORD)

        # each spelling ends on the space token, which completes the word
        trie = Trie(len(self._labels), self._sil_idx)
        start_state = self._lm.start(False)
        for word in words:
            word_idx = self._word_dict.get_index(word)
            _, score = self._lm.score(start_state, word_idx)
            trie.insert([token_idx[c] for c in word] + [self._sil_idx], word_idx, score)
        trie.smear(SmearingMode.MAX)
        self._trie = trie

        options = LexiconDecoderOptions(
            beam_size=beam_width,
            beam_size_token=beam_size_token or len(self._labels),
            beam_threshold=-beam_prune_logp,
            # kenlm returns log10 probabilities, pyctcdecode weights natural logs
            lm_weight=alpha * LOG_BASE_CHANGE_FACTOR,
            word_score=beta,
            unk_score=unk_score_offset,
            sil_score=0.0,
            log_add=False,
            criterion_type=CriterionType.CTC,
        )
        self._token_min_logp = token_min_logp
        self._decoder = LexiconDecoder(
            options, trie, self._lm, self._sil_idx, self._blank_idx, unk_word_idx, [], False
        )

    def decode_beams(self, logits: NDArray[NpFloat]) -> List[OutputBeam]:
        """Decode the logits of one utterance into beams, best first.

        Args:
            logits: logit matrix of token log probabilities, shape (frames, labels)

        Returns:
            list of beams of type OutputBeam with the text, word frames and scores
        """
        if logits.ndim != 2 or logits.shape[1] != len(self._labels):
            raise ValueError(
                f"Input logits shape is {logits.shape}, but vocabulary is size "
                f"{len(self._labels)}. Need logits of shape: (time, vocabulary)"
            )
        log_probs = _to_log_probs(logits)
        if self._token_min_logp is not None:
            keep = (log_probs >= self._token_min_logp) | (
                log_probs == log_probs.max(axis=1, keepdims=True)
            )
            log_probs = np.where(keep, log_probs, np.log(MIN_TOKEN_CLIP_P))
        # the decoder only ends hypotheses on a word boundary, so close the last word with a
        # final frame that is certainly the space token
        end_frame = np.full((1, len(self._labels)), np.log(MIN_TOKEN_CLIP_P))
        end_frame[0, self._sil_idx] = 0.0
        emissions = np.ascontiguousarray(np.vstack([log_probs, end_frame]), dtype=np.float32)
        n_frames, n_labels = emissions.shape
        results = self._decoder.decode(emissions.ctypes.data, n_frames, n_labels)
        output_beams = []
        for result in results:
            # tokens are aligned to the frames, with one padding token on each side
            text_frames = _spell_words(
                result.tokens[1:-1], self._labels, self._blank_idx, self._sil_idx
            )
            output_beams.append(
                OutputBeam(
                    text=" ".join(word for word, _ in text_frames),
                    last_lm_state=None,
                    text_frames=text_frames,
                    logit_score=result.emittingModelScore,
                    lm_score=result.score,
                )
            )
        return output_beams

    def decode(self, logits: NDArray[NpFloat]) -> str:
        """Decode the logits of one utterance into the best text."""
        beams = self.decode_beams(logits)
        return beams[0].text if beams else ""

    def decode_batch(self, logits_list: List[NDArray[NpFloat]]) -> List[str]:
        """Decode a list of utterances one after another."""
        return [self.decode(logits) for logits in logits_list]


def flashlight_backend_available() -> bool:
    """Whether flashlight-text with KenLM support is installed."""
    return LexiconDecoder is not None


__all__ = ["FlashlightBeamSearchDecoderCTC", "flashlight_backend_available"]
