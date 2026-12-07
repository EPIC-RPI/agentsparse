# Model-derived files in this study

| File | What it is | Source and licence |
|---|---|---|
| `data/tinyllama-1.1b-chat-v1.0.config.json` | the model's `config.json`, unmodified (layer sizes for the projection) | [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0), revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`, Apache-2.0 |
| `captures/k704/`, `captures/k1056/`, `captures/k1408/` | 50 input vectors of layer 10's `mlp.down_proj` (float and int8), its first 16 weight rows (float and int8), the outputs, and the top-K policy's selection at K = 704 / 1056 / 1408; written by `eval/run_capture.sh` (`tmi capture`), about 2.1 MB each | weights and activations of the same TinyLlama model (Apache-2.0), computed on text of the WikiText-2 corpus (`EleutherAI/wikitext_document_level`, `wikitext-2-raw-v1`; WikiText is licensed CC BY-SA 3.0, after Wikipedia) |
| `eval/f32/**/*.json` | injector result documents: perplexity and its metadata, no text and no weights | the same model and corpus |

Size: each capture is about 2.1 to 2.4 MB, above the 1 MB this release aims for. The 50
vectors are the study's real-data set (agreement and cycles per element are measured on all
of them), and the float32 inputs and weights the injector writes beside the int8 codes are
most of the bytes; fewer vectors would change the evidence, so they are kept.

The captures hold activations computed from WikiText text, not the text itself. Whether
such derived numbers carry the corpus's share-alike terms is not settled here; they are
distributed with the attribution above, and `eval/run_capture.sh` regenerates them from
the public model and corpus. No file in this study derives from a model under the Llama
licence.
