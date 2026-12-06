# Copyright 2021-present Kensho Technologies, LLC.
import unittest

import numpy as np

from ..alphabet import BPE_TOKEN
from ..decoder import build_ctcdecoder
from ..flashlight_backend import (
    FlashlightBeamSearchDecoderCTC,
    _spell_words,
    flashlight_backend_available,
)
from .test_decoder import KENLM_MODEL_PATH, SAMPLE_LABELS, SPACE_PROBS, TEST_LOGITS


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
        with self.assertRaises(NotImplementedError):
            FlashlightBeamSearchDecoderCTC([BPE_TOKEN + "bugs", "##y", ""], KENLM_MODEL_PATH)
        with self.assertRaises(ValueError):
            FlashlightBeamSearchDecoderCTC(["b", "u", "g", "s", ""], KENLM_MODEL_PATH)


class TestSpellWords(unittest.TestCase):
    def test_spell_words(self):
        labels = [" ", "a", "b", ""]
        sil, a, b, blank = 0, 1, 2, 3
        tokens = [blank, a, a, blank, a, b, sil, sil, b, b, blank]
        self.assertEqual(
            _spell_words(tokens, labels, blank, sil), [("aab", (1, 6)), ("b", (8, 10))]
        )
        self.assertEqual(_spell_words([blank, sil, blank], labels, blank, sil), [])
