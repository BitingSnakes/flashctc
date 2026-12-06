# Copyright 2026-present Yehor Smoliakov. Licensed under the Apache License, Version 2.0.
import io
import os
import unittest

import numpy as np

from ..alphabet import BPE_TOKEN
from ..decoder import build_ctcdecoder
from ..flashlight_backend import (
    FlashlightBeamSearchDecoderCTC,
    _spell_words,
    flashlight_backend_available,
)
from .helpers import TempfileTestCase
from .test_decoder import KENLM_MODEL_PATH, SAMPLE_LABELS, SPACE_PROBS, TEST_LOGITS

try:
    import sentencepiece  # type: ignore
except ImportError:  # pragma: no cover
    sentencepiece = None


@unittest.skipUnless(flashlight_backend_available(), "flashlight-text is not installed")
class TestFlashlightBackend(unittest.TestCase):
    def assert_same_as_python(self, logits, **kwargs):
        fl_beam = FlashlightBeamSearchDecoderCTC(SAMPLE_LABELS, KENLM_MODEL_PATH, **kwargs)
        py_beam = build_ctcdecoder(SAMPLE_LABELS, KENLM_MODEL_PATH, **kwargs)
        fl_beam, py_beam = fl_beam.decode_beams(logits)[0], py_beam.decode_beams(logits)[0]
        self.assertEqual(fl_beam.text, py_beam.text)
        self.assertEqual(fl_beam.text_frames, py_beam.text_frames)
        self.assertAlmostEqual(fl_beam.lm_score, py_beam.lm_score, places=4)
        return fl_beam

    def test_matches_python_decoder(self):
        beam = self.assert_same_as_python(TEST_LOGITS, alpha=1.0)
        self.assertEqual(beam.text, "bugs bunny")
        self.assertEqual(beam.text_frames, [("bugs", (0, 4)), ("bunny", (7, 13))])

    def test_restricted_unigrams(self):
        beam = self.assert_same_as_python(
            TEST_LOGITS, alpha=1.0, unigrams=["bunny"], unk_score_offset=-10.0
        )
        self.assertEqual(beam.text, "bunny bunny")

    def test_trailing_space(self):
        logits = np.vstack([TEST_LOGITS, np.log(np.clip(SPACE_PROBS, 1e-15, 1))])
        beam = self.assert_same_as_python(logits, alpha=1.0)
        self.assertEqual(beam.text, "bugs bunny")

    def test_decode(self):
        decoder = FlashlightBeamSearchDecoderCTC(SAMPLE_LABELS, KENLM_MODEL_PATH, alpha=1.0)
        self.assertEqual(decoder.decode(TEST_LOGITS), "bugs bunny")
        self.assertEqual(decoder.decode_batch([TEST_LOGITS] * 2), ["bugs bunny"] * 2)
        with self.assertRaises(ValueError):
            decoder.decode(TEST_LOGITS[:, :3])

    def test_unsupported_alphabets(self):
        # BPE needs the tokenizer, a character alphabet needs the space token
        with self.assertRaises(ValueError):
            FlashlightBeamSearchDecoderCTC([BPE_TOKEN + "bugs", "##y", ""], KENLM_MODEL_PATH)
        with self.assertRaises(ValueError):
            FlashlightBeamSearchDecoderCTC(["b", "u", "g", "s", ""], KENLM_MODEL_PATH)

    def test_binary_model_needs_unigrams(self):
        # the word list cannot be read from a binary model
        with self.assertRaises(ValueError):
            FlashlightBeamSearchDecoderCTC(SAMPLE_LABELS, "/my/dir/model.bin")

    def test_out_of_vocabulary_word(self):
        # "buns" is not in the unigram list but can still be decoded; the test LM gives <unk>
        # log10 p = -10, so the unk parts need a wider beam than the default
        decoder = FlashlightBeamSearchDecoderCTC(
            SAMPLE_LABELS, KENLM_MODEL_PATH, alpha=1.0, beam_prune_logp=-40.0
        )
        vocab = {c: n for n, c in enumerate(SAMPLE_LABELS)}
        logits = np.full((4, len(SAMPLE_LABELS)), np.log(1e-4))
        for frame, char in enumerate("buns"):
            logits[frame, vocab[char]] = 0.0
        self.assertEqual(decoder.decode(logits), "buns")


@unittest.skipUnless(
    flashlight_backend_available() and sentencepiece is not None,
    "flashlight-text or sentencepiece is not installed",
)
class TestFlashlightBackendBpe(TempfileTestCase):
    def setUp(self):
        super().setUp()
        model = io.BytesIO()
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(["bugs bunny"] * 50 + ["bunny bugs bun"] * 20),
            model_writer=model,
            vocab_size=12,
            model_type="bpe",
            character_coverage=1.0,
            minloglevel=2,
            bos_id=-1,
            eos_id=-1,
        )
        self.tokenizer_path = os.path.join(self.temp_dir, "tokenizer.model")
        with open(self.tokenizer_path, "wb") as f:
            f.write(model.getvalue())
        processor = sentencepiece.SentencePieceProcessor(model_file=self.tokenizer_path)
        self.labels = [processor.id_to_piece(i) for i in range(processor.get_piece_size())] + [""]
        # "bugs" is "▁bu gs" and "bunny" is "▁bun n y"
        self.assertEqual(
            processor.encode(["bugs", "bunny"], out_type=str), [["▁bu", "gs"], ["▁bun", "n", "y"]]
        )

    def logits(self, pieces, p=0.9):
        index = {piece: n for n, piece in enumerate(self.labels)}
        probs = np.full((len(pieces), len(self.labels)), (1 - p) / (len(self.labels) - 1))
        for frame, piece in enumerate(pieces):
            probs[frame, index[piece]] = p
        return np.log(probs)

    def test_bpe_decoding(self):
        decoder = FlashlightBeamSearchDecoderCTC(
            self.labels, KENLM_MODEL_PATH, alpha=1.0, tokenizer_model_path=self.tokenizer_path
        )
        python_decoder = build_ctcdecoder(self.labels, KENLM_MODEL_PATH, alpha=1.0)
        cases = {
            "plain": (["▁bu", "", "gs", "", "▁bun", "n", "", "y"], [(0, 3), (4, 8)]),
            # the last piece of a word over several frames must not be scored as blank
            "repeats": (["▁bu", "gs", "gs", "", "▁bun", "n", "y", "y", "y"], [(0, 3), (4, 9)]),
            "blanks": (["", "▁bu", "gs", "", "", "▁bun", "n", "y", "", ""], [(1, 3), (5, 8)]),
        }
        for name, (pieces, frames) in cases.items():
            with self.subTest(name):
                logits = self.logits(pieces)
                beam = decoder.decode_beams(logits)[0]
                self.assertEqual(beam.text, python_decoder.decode(logits))
                self.assertEqual(beam.text, "bugs bunny")
                self.assertEqual(
                    beam.text_frames, list(zip(["bugs", "bunny"], frames, strict=True))
                )
                # every frame scored with the token of the best path
                self.assertAlmostEqual(beam.logit_score, len(pieces) * np.log(0.9), places=4)
                self.assertAlmostEqual(beam.lm_score, beam.logit_score + 2 * 1.5, places=4)

    def test_bpe_out_of_vocabulary_word(self):
        decoder = FlashlightBeamSearchDecoderCTC(
            self.labels,
            KENLM_MODEL_PATH,
            tokenizer_model_path=self.tokenizer_path,
            beam_prune_logp=-40.0,  # see test_out_of_vocabulary_word
        )
        python_decoder = build_ctcdecoder(self.labels, KENLM_MODEL_PATH)
        # "bun" + "s" = "buns" is not in the unigram list
        logits = self.logits(["▁bun", "", "s"], p=0.9999)
        self.assertEqual(decoder.decode(logits), "buns")
        self.assertEqual(python_decoder.decode(logits), "buns")


class TestSpellWords(unittest.TestCase):
    def test_spell_words(self):
        labels = [" ", "a", "b", ""]
        sil, a, b, blank = 0, 1, 2, 3
        tokens = [blank, a, a, blank, a, b, sil, sil, b, b, blank]
        self.assertEqual(
            _spell_words(tokens, labels, blank, sil), [("aab", (1, 6)), ("b", (8, 10))]
        )
        self.assertEqual(_spell_words([blank, sil, blank], labels, blank, sil), [])

    def test_spell_bpe_words(self):
        labels = ["▁a", "b", "▁", "c", ""]
        a_start, b, lone, c, blank = 0, 1, 2, 3, 4
        tokens = [a_start, b, b, blank, lone, c, blank, a_start]
        self.assertEqual(
            _spell_words(tokens, labels, blank, None),
            [("ab", (0, 3)), ("c", (4, 6)), ("a", (7, 8))],
        )
