# Copyright 2026-present Yehor Smoliakov. Licensed under the Apache License, Version 2.0.
"""Experimental beam search backend built on flashlight-text.

Uses the C++ lexicon decoder of `flashlight-text <https://github.com/flashlight/text>`_ with a
KenLM word language model. Install it with ``pip install flashctc[flashlight]``.

This backend covers the common case of a KenLM word model with a word list, for character
alphabets and, given the SentencePiece model that defines the pieces, for BPE alphabets.
Compared to :class:`flashctc.BeamSearchDecoderCTC` it:

- decodes from the word list: an out-of-vocabulary word is spelled in parts, each scored as the
  language model's unk word, and a word the language model knows but the list leaves out is
  scored as unk too. A part that begins a known word also gets ``unk_score_offset``, at the
  frame where it ends, while the beams that go on spelling the known word pay nothing yet, so
  beam pruning drops it unless the offset is small or the beam wide. The defaults are therefore
  ``unk_score_offset=-5`` and ``beam_prune_logp=-15`` rather than the Python decoder's -10 and -10.
  On a BPE model (512 SentencePiece pieces, 8.7% of the words out of the list) they gave WER
  5.76% against the Python decoder's 5.72%, decoding 5.7x faster; its values gave 17.1%.
  On LibriSpeech logits (characters, 200k words) they gave the same text as the Python decoder at
  about its speed; -10 and -10 there decode 3-11x faster with nearly the same text,
- spells each word of the list in pieces the way the SentencePiece model does, so for BPE
  alphabets it only follows that segmentation of a word,
- does not support hotwords, multiple language models or streaming (``decode_beams`` over the
  whole utterance only),
- scores a word with the language model once it is complete, like the Python decoder; with
  ``lm_lookahead=True`` a partial word is scored ahead with the best unigram score of the words
  it starts (flashlight's trie smearing), which prunes more but can drop words that are unlikely
  on their own and likely in context,
- applies ``token_min_logp`` like the Python decoder: tokens below it (except the best one of a
  frame) are masked, and each frame tries only as many of its best tokens as the frame with the
  most kept tokens has. ``beam_size_token`` additionally caps the number of tokens tried per frame.
"""

from __future__ import annotations

import logging
from typing import Collection, List, Optional

import numpy as np
from numpy.typing import NDArray

from .alphabet import BPE_TOKEN, UNK_BPE_TOKEN, UNK_TOKEN, Alphabet
from .constants import (
    DEFAULT_ALPHA,
    DEFAULT_BEAM_WIDTH,
    DEFAULT_BETA,
    DEFAULT_MIN_TOKEN_LOGP,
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
# defaults that differ from the Python decoder's (-10 and -10), see the module notes
FLASHLIGHT_UNK_LOGP_OFFSET = -5.0
FLASHLIGHT_PRUNE_LOGP = -15.0
_SPECIAL_WORDS = {"<s>", "</s>", UNK_WORD}


def _spell_words(
    tokens: List[int], labels: List[str], blank_idx: int, sil_idx: Optional[int]
) -> List[WordFrames]:
    """Spell the words of a frame-aligned CTC token sequence, with their (start, end) frames.

    Spelling from the tokens rather than the word ids also gives the text of out-of-vocabulary
    words, which the decoder only reports as the unk word. With a space token (``sil_idx``) it
    separates words; without one (BPE) a token starting with ``▁`` starts a new word.
    """
    words: List[WordFrames] = []
    pieces: List[str] = []
    start = end = 0
    prev_token = blank_idx
    for frame_idx, token in enumerate(tokens):
        if token == sil_idx:
            if pieces:
                words.append(("".join(pieces), (start, end)))
                pieces = []
        elif token != blank_idx:
            if token != prev_token:
                piece = labels[token]
                if sil_idx is None and piece.startswith(BPE_TOKEN):
                    if pieces:
                        words.append(("".join(pieces), (start, end)))
                        pieces = []
                    piece = piece.replace(BPE_TOKEN, "", 1)
                if not pieces:
                    start = frame_idx
                pieces.append(piece)
            end = frame_idx + 1
        prev_token = token
    if pieces:
        words.append(("".join(pieces), (start, end)))
    return [(word, frames) for word, frames in words if word]


def _spell_with_sentencepiece(
    words: List[str], tokenizer_model_path: str
) -> List[Optional[List[str]]]:
    """Split each word into pieces with a SentencePiece model."""
    try:
        import sentencepiece  # type: ignore
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "BPE alphabets need sentencepiece: pip install flashctc[flashlight]"
        ) from err
    processor = sentencepiece.SentencePieceProcessor(model_file=tokenizer_model_path)
    return processor.encode(  # type: ignore[no-any-return]
        words, out_type=str
    )


class FlashlightBeamSearchDecoderCTC:
    """CTC beam search decoder using the flashlight-text lexicon decoder and KenLM."""

    def __init__(
        self,
        labels: List[str],
        kenlm_model_path: str,
        unigrams: Optional[Collection[str]] = None,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        unk_score_offset: float = FLASHLIGHT_UNK_LOGP_OFFSET,
        beam_width: int = DEFAULT_BEAM_WIDTH,
        beam_prune_logp: float = FLASHLIGHT_PRUNE_LOGP,
        token_min_logp: Optional[float] = DEFAULT_MIN_TOKEN_LOGP,
        beam_size_token: Optional[int] = None,
        tokenizer_model_path: Optional[str] = None,
        lm_lookahead: bool = False,
    ) -> None:
        """Build the decoder.

        Args:
            labels: class containing the labels for input logit matrices
            kenlm_model_path: path to kenlm n-gram language model (arpa or binary)
            unigrams: list of known word unigrams, read from the arpa file if not given
            alpha: weight for language model during shallow fusion
            beta: weight for length score adjustment of during scoring
            unk_score_offset: score added when the decoder ends an out-of-vocabulary word part
                on a node of a known word; it applies at once, so a low offset with a narrow beam
                prunes out-of-vocabulary words (see the module notes)
            beam_width: maximum number of beams kept at each step
            beam_prune_logp: beams that are much worse than best beam will be pruned
            token_min_logp: tokens below this logp are skipped unless they are argmax of frame;
                None tries every token
            beam_size_token: maximum number of tokens tried per frame, all if None
            tokenizer_model_path: path to the SentencePiece model of a BPE alphabet, used to spell
                the words of the list in pieces; required for BPE alphabets
            lm_lookahead: score partial words with the best unigram score of the words they start
        """
        if LexiconDecoder is None:
            raise ImportError(
                "The flashlight backend needs flashlight-text: pip install flashctc[flashlight]"
            )
        alphabet = Alphabet.build_alphabet(labels)
        self._is_bpe = alphabet.is_bpe
        self._labels = alphabet.labels
        self._blank_idx = self._labels.index("")
        if self._is_bpe:
            if tokenizer_model_path is None:
                raise ValueError(
                    "BPE alphabets need the SentencePiece model: pass tokenizer_model_path."
                )
            # pieces carry the word boundaries, there is no space token
            self._sil_idx: Optional[int] = None
        elif " " not in self._labels:
            raise ValueError("The flashlight backend needs a space token in the alphabet.")
        else:
            self._sil_idx = self._labels.index(" ")
        token_idx = {char: idx for idx, char in enumerate(self._labels)}

        if unigrams is None:
            if not kenlm_model_path.endswith(".arpa"):
                raise ValueError(
                    "Pass the unigrams with a binary KenLM model: the word list is only read "
                    "from .arpa files."
                )
            unigrams = load_unigram_set_from_arpa(kenlm_model_path)
        candidates = sorted({word for word in unigrams if word and word not in _SPECIAL_WORDS})
        if self._is_bpe:
            assert tokenizer_model_path is not None  # nosec # for mypy
            piece_lists = _spell_with_sentencepiece(candidates, tokenizer_model_path)
        else:
            piece_lists = [list(word) for word in candidates]
        # each spelling of a character alphabet ends on the space token, which completes the word;
        # a BPE word is complete after its last piece
        spellings = {}
        for word, pieces in zip(candidates, piece_lists, strict=True):
            if pieces and all(piece in token_idx for piece in pieces):
                spelling = [token_idx[piece] for piece in pieces]
                spellings[word] = spelling if self._is_bpe else [*spelling, token_idx[" "]]
        # words the alphabet cannot spell can never be decoded
        if len(spellings) < len(candidates):
            logger.warning(
                "Dropped %d unigrams that cannot be spelled with the alphabet.",
                len(candidates) - len(spellings),
            )
        if not spellings:
            raise ValueError("No unigram can be spelled with the alphabet.")
        words = list(spellings)

        self._word_dict = create_word_dict({word: [] for word in [*words, UNK_WORD]})
        self._lm = KenLM(kenlm_model_path, self._word_dict)
        unk_word_idx = self._word_dict.get_index(UNK_WORD)

        # between words the decoder scores the frames with the silence token; BPE has none, and
        # blank is what CTC emits there
        decoder_sil_idx = self._blank_idx if self._sil_idx is None else self._sil_idx
        trie = Trie(len(self._labels), decoder_sil_idx)
        # lookahead scores are unigram scores: no context, not the start of a sentence
        start_state = self._lm.start(True)
        for word, spelling in spellings.items():
            word_idx = self._word_dict.get_index(word)
            score = self._lm.score(start_state, word_idx)[1] if lm_lookahead else 0.0
            trie.insert(spelling, word_idx, score)
            if self._is_bpe:
                # the decoder returns to the root after a word, where it cannot repeat the last
                # piece: this spelling lets a beam stay on the last piece over repeated frames
                # and emit the word on the last of them
                trie.insert(spelling + spelling[-1:], word_idx, score)
        # out-of-vocabulary words: the decoder can emit the unk word at a node of the trie that
        # ends no word, so it spells them in parts that start known words. Tokens that start no
        # known word (BPE pieces that continue a word, rare characters) become one-token unk
        # words, so that any token sequence can be decoded.
        word_starts = {spelling[0] for spelling in spellings.values()}
        skipped = {self._blank_idx, self._sil_idx, token_idx.get(UNK_TOKEN)}
        skipped.add(token_idx.get(UNK_BPE_TOKEN))
        for idx in range(len(self._labels)):
            if idx not in word_starts and idx not in skipped:
                trie.insert([idx], unk_word_idx, 0.0)
        trie.smear(SmearingMode.MAX)
        self._trie = trie

        self._options = {
            "beam_size": beam_width,
            "beam_threshold": -beam_prune_logp,
            # kenlm returns log10 probabilities, the Python decoder weights natural logs
            "lm_weight": alpha * LOG_BASE_CHANGE_FACTOR,
            "word_score": beta,
            "unk_score": unk_score_offset,
            "sil_score": 0.0,
            "log_add": False,
            "criterion_type": CriterionType.CTC,
        }
        self._beam_size_token = beam_size_token or len(self._labels)
        self._token_min_logp = token_min_logp
        self._decoder_args = (trie, self._lm, decoder_sil_idx, self._blank_idx, unk_word_idx)

    def _get_decoder(self, beam_size_token: int) -> "LexiconDecoder":
        """Build a decoder (cheap: it shares the trie and the language model)."""
        options = LexiconDecoderOptions(beam_size_token=beam_size_token, **self._options)
        return LexiconDecoder(options, *self._decoder_args, [], False)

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
        beam_size_token = self._beam_size_token
        if self._token_min_logp is not None:
            keep = (log_probs >= self._token_min_logp) | (
                log_probs == log_probs.max(axis=1, keepdims=True)
            )
            log_probs = np.where(keep, log_probs, np.log(MIN_TOKEN_CLIP_P))
            # the decoder tries the best tokens of each frame: no more than the most kept in one
            beam_size_token = min(beam_size_token, int(keep.sum(axis=1).max(initial=1)))
        if self._sil_idx is not None:
            # the decoder only ends hypotheses on a word boundary, so close the last word with a
            # final frame that is certainly the space token
            end_frame = np.full((1, len(self._labels)), np.log(MIN_TOKEN_CLIP_P))
            end_frame[0, self._sil_idx] = 0.0
            log_probs = np.vstack([log_probs, end_frame])
        emissions = np.ascontiguousarray(log_probs, dtype=np.float32)
        n_frames, n_labels = emissions.shape
        decoder = self._get_decoder(beam_size_token)
        results = decoder.decode(emissions.ctypes.data, n_frames, n_labels)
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
