  <a href="https://github.com/BitingSnakes/pyctcdecode/actions?query=workflow%3A%22Tests+and+lint%22"><img src="https://github.com/BitingSnakes/pyctcdecode/workflows/Tests%20and%20lint/badge.svg" /></a>
  <a href="https://pypi.org/project/flashctc/"><img src="https://img.shields.io/pypi/v/flashctc.svg" /></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" /></a>
  <a href="http://www.repostatus.org/#active"><img src="http://www.repostatus.org/badges/latest/active.svg" /></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" /></a>

## flashctc

`flashctc` is a fork of [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode) by Kensho Technologies, with fixes from the upstream pull requests, NumPy 2 support and an optional C++ beam search backend built on [flashlight-text](https://github.com/flashlight/text). The Python API is the same as pyctcdecode's: replace `import pyctcdecode` with `import flashctc`.

A fast and feature-rich CTC beam search decoder for speech recognition written in Python, providing n-gram (kenlm) language model support similar to PaddlePaddle's decoder, but incorporating many new features such as byte pair encoding and real-time decoding to support models like Nvidia's [Conformer-CTC](https://github.com/BitingSnakes/pyctcdecode/blob/main/tutorials/01_pipeline_nemo.ipynb) or Facebook's [Wav2Vec2](https://github.com/BitingSnakes/pyctcdecode/blob/main/tutorials/02_pipeline_huggingface.ipynb).

``` bash
pip install flashctc
```

The KenLM bindings come with it, from [camel-kenlm](https://github.com/CAMeL-Lab/camel-kenlm) (prebuilt wheels for Linux and macOS; on Windows pip builds it from source). Uninstall the official `kenlm` package first if you have it: both provide `import kenlm`.

### Main Features:

- 🔥 hotword boosting
- 🤖 handling of BPE vocabulary
- 👥 multi-LM support for 2+ models
- 🕒 stateful LM for real-time decoding
- ✨ native frame index annotation of words
- 💨 fast runtime, comparable to C++ implementation
- 🐍 easy-to-modify Python code

### Quick Start:

``` python
from flashctc import build_ctcdecoder

# specify alphabet labels as they appear in logits
labels = [
    " ", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
    "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
]

# prepare decoder and decode logits via shallow fusion
decoder = build_ctcdecoder(
    labels,
    kenlm_model_path="/my/dir/kenlm_model.arpa",  # either .arpa or .bin file
    alpha=0.5,  # tuned on a val set
    beta=1.0,  # tuned on a val set
)
text = decoder.decode(logits)
```

If the vocabulary is BPE-based, `flashctc` will automatically recognize that and handled token merging automatically.

_(Note: the LM itself has no notion of this and is still word-based.)_

``` python
labels = ["<unk>", "▁bug", "s", "▁bunny"]

decoder = build_ctcdecoder(
    labels,
    kenlm_model_path,
)
text = decoder.decode(logits)
```

Improve domain specificity by adding important contextual words ("hotwords") during inference:

``` python
hotwords = ["looney tunes", "anthropomorphic"]
text = decoder.decode(
    logits,
    hotwords=hotwords,
    hotword_weight=10.0,
)
```

_(Note: `flashctc` contains several free hyperparameters
that can strongly influence error rate and wall time.  Default values
for these parameters were (merely) chosen in order to yield good
performance for one particular use case.  For best results, especially
when working with languages other than English, users are encouraged
to perform a hyperparameter optimization study on their own data.)_

Batch support via multiprocessing:

``` python
import multiprocessing

with multiprocessing.get_context("fork").Pool() as pool:
    text_list = decoder.decode_batch(pool, logits_list)
```

Use `flashctc` for a pretrained Conformer-CTC model:

``` python
import nemo.collections.asr as nemo_asr

asr_model = nemo_asr.models.EncDecCTCModelBPE.from_pretrained(
  model_name='stt_en_conformer_ctc_small'
)
logits = asr_model.transcribe(["my_file.wav"], logprobs=True)[0]

decoder = build_ctcdecoder(asr_model.decoder.vocabulary)
decoder.decode(logits)
```

The tutorials folder contains many well documented notebook examples on how to run speech recognition using pretrained models from Nvidia's [NeMo](https://github.com/NVIDIA/NeMo) and Huggingface/Facebook's [Wav2Vec2](https://huggingface.co/transformers/model_doc/wav2vec2.html).

For more details on how to use all of the features, have a look at the [main tutorial](https://github.com/BitingSnakes/pyctcdecode/blob/main/tutorials/00_basic_usage.ipynb).

### Faster decoding: flashlight-text backend (experimental)

An optional backend runs the beam search in C++ with
[flashlight-text](https://github.com/flashlight/text) (`pip install flashctc[flashlight]`;
flashlight-text has prebuilt wheels up to Python 3.12).
It needs a KenLM word model; BPE alphabets also need the SentencePiece model of the acoustic
model, to spell the words of the unigram list in pieces:

```python
from flashctc.flashlight_backend import FlashlightBeamSearchDecoderCTC

decoder = FlashlightBeamSearchDecoderCTC(labels, "/my/dir/kenlm_model.arpa", unigrams)
# BPE: decoder = FlashlightBeamSearchDecoderCTC(
#     labels, "/my/dir/kenlm_model.arpa", unigrams, tokenizer_model_path="/my/dir/tokenizer.model"
# )
decoder.decode(logits)
```

Measured against the Python decoder, with the backend's defaults:

| model | words outside the unigram list | WER (python / flashlight) | decoding speed-up |
|---|---|---|---|
| Wav2Vec2-BERT CTC, 512 SentencePiece pieces, 493 clips (45 min) | 8.7% | 5.72% / 5.76% | 5.7x |
| LibriSpeech character logits, 200k words ([`scripts/benchmark_flashlight.py`](https://github.com/BitingSnakes/pyctcdecode/blob/main/scripts/benchmark_flashlight.py)) | - | same text | 1x |

It does not support hotwords, multiple language models or streaming decoding. Its
`unk_score_offset` (-5) and `beam_prune_logp` (-15) defaults differ from the Python decoder's,
because flashlight applies the penalty for out-of-vocabulary words at once; see the notes in
[`flashctc/flashlight_backend.py`](https://github.com/BitingSnakes/pyctcdecode/blob/main/flashctc/flashlight_backend.py). With fewer out-of-vocabulary words, `beam_prune_logp=-10`
and `unk_score_offset=-10` decode several times faster.

### Why a decoder in Python?

_(From the pyctcdecode authors.)_ In scientific computing, there’s often a tension between a language’s performance and its ease of use for prototyping and experimentation. Although C++ is the conventional choice for CTC decoders, we decided to try building one in Python. This choice allowed us to easily implement experimental features, while keeping runtime competitive through optimizations like caching and beam pruning. We compare the performance of `pyctcdecode` to an industry standard C++ decoder at various beam widths (shown as inline annotations), allowing us to visualize the trade-off of word error rate (y-axis) vs runtime (x-axis). For beam widths of 10 or greater, pyctcdecode yields strictly superior performance, with lower error rates in less time, see code [here](https://github.com/BitingSnakes/pyctcdecode/blob/main/tutorials/03_eval_performance.ipynb).

<p align="center"><img src="https://raw.githubusercontent.com/BitingSnakes/pyctcdecode/main/docs/images/performance.png"></p>

The use of Python allows us to easily implement features like hotword support with only a few lines of code.

<p align="center"><img width="800px" src="https://raw.githubusercontent.com/BitingSnakes/pyctcdecode/main/docs/images/hotwords.png"></p>

The decoder can return either a single transcript, or the full results of the beam search algorithm. The latter provides the language model state to enable real-time inference as well as word-based logit indices (frames) to enable word-based timing and confidence score calculations natively through the decoding process.

<p align="center"><img width="450px" src="https://raw.githubusercontent.com/BitingSnakes/pyctcdecode/main/docs/images/beam_output.png"></p>

Additional features such as BPE vocabulary, as well as examples of `flashctc` as part of a full speech recognition pipeline, can be found in the [tutorials section](https://github.com/BitingSnakes/pyctcdecode/tree/main/tutorials).

### Resources:

- [NeMo](https://github.com/NVIDIA/NeMo) and [Wav2Vec2](https://huggingface.co/transformers/model_doc/wav2vec2.html)
- [CTC blog post](https://distill.pub/2017/ctc/)
- [Beam search](https://www.youtube.com/watch?v=RLWuzLLSIgw) by Andrew Ng
- Talks on beam search and pyctcdecode ([Longer talk](https://www.youtube.com/watch?v=CDuvVL0z_xk) and [Shorter talk](https://www.youtube.com/watch?v=mp7fHMTnK9A)) 

### License:

Licensed under the Apache 2.0 License. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

Copyright 2021-present Kensho Technologies, LLC. The present date is determined by the timestamp of the most recent commit in the repository.

Modifications copyright 2026-present Yehor Smoliakov (egorsmkv@gmail.com). This fork modifies the original work; see [NOTICE](https://github.com/BitingSnakes/pyctcdecode/blob/main/NOTICE).
