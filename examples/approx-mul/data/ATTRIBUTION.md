# Model-derived files in this study

| File | What it is | Source and licence |
|---|---|---|
| `captures/model.layers.{1,10,20}.mlp.down_proj.*` | 32 input vectors of each layer's `mlp.down_proj` (float and int8), its first 64 weight rows (float and int8) and the outputs, written by `scripts/capture.sh` (`tmi capture`) | weights and activations of [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) (Apache-2.0), computed on text of the WikiText-2 corpus (`EleutherAI/wikitext_document_level`, `wikitext-2-raw-v1`; WikiText is licensed CC BY-SA 3.0, after Wikipedia) |
| `results/eval/**/*.json` | injector result documents of `asp replay eval`: perplexity and its metadata, no text and no weights | the same model and corpus |

Size: each capture is about 2.7 MB, above the 1 MB this release aims for. The replay runs
use 8 tokens x 64 weight rows, and `scripts/real_error.py` measures the error of every
product the captured tokens and rows perform; the float32 inputs and weights the injector
writes beside the int8 codes are most of the bytes. The development captures held 128
tokens and 256 rows (about 11 MB per layer).

The captures hold activations computed from WikiText text, not the text itself. Whether
such derived numbers carry the corpus's share-alike terms is not settled here; they are
distributed with the attribution above, and `scripts/capture.sh` regenerates them from the
public model and corpus. No file in this study derives from a model under the Llama
licence.
