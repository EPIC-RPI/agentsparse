"""The token samples of the accuracy check: the injector's ``approx_check.text_set``
(wikitext-2-raw-v1 test, documents joined by blank lines; each sequence BOS then 2,047
consecutive tokens, sequence ``i`` from token ``2,047 i``), Llama-3.2-1B-Instruct's
tokenizer. The evaluation sample is sequences 0-7; the key-scale calibration sample
(run_k8b.py) is sequences 8-15, disjoint from it.

Usage (environment ``tmi``): ``python model/make_tokens.py OUT.npy [--first 0] [--n 8]``
"""

import argparse

import numpy as np
from transformers import AutoTokenizer

from torch_model_injector.approx_check import text_set

from dk_data import HF_HUB  # noqa: E402

TOK = str(HF_HUB / ("models--meta-llama--Llama-3.2-1B-Instruct/snapshots/"
       "9213176726f574b556790deb65791e0c5aa438b6"))
SEQ_LEN = 2048

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--split", default="test", choices=("test", "train"))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOK)
    if a.split == "test":
        seqs = text_set(tok, a.first + a.n, SEQ_LEN)[a.first:]
    else:
        # the train split, built as text_set builds the test split (its code reads only
        # the test parquet): documents joined by blank lines, BOS then 2,047 tokens
        import glob
        import os

        import pandas as pd

        pq = glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--EleutherAI--wikitext_document_level/"
            "snapshots/*/wikitext-2-raw-v1/wikitext-2-raw-v1-train.parquet"))[0]
        ids = tok("\n\n".join(pd.read_parquet(pq)["page"].tolist()),
                  add_special_tokens=False).input_ids
        st = SEQ_LEN - 1
        seqs = [[tok.bos_token_id, *ids[i * st:(i + 1) * st]]
                for i in range(a.first, a.first + a.n)]
    np.save(a.out, np.asarray(seqs, dtype=np.int64))
    print(np.asarray(seqs).shape, seqs[0][:8])
