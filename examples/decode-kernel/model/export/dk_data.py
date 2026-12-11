"""Where the weights export's data lives on the machine that runs it. None of it is in this
snapshot: Meta's checkpoint (Hugging Face, under Meta's licence) and everything made from it
(logical tensors, card images, token sets, reference runs) stay on that machine.

    DK_DATA       the export's working directory (export/, export_cal/, eval/, lc/items, the
                  card images): default ``data`` under the current directory
    HF_HUB_CACHE  the Hugging Face hub cache holding the checkpoints and datasets (the
                  ``huggingface_hub`` variable): default ``~/.cache/huggingface/hub``
"""

import os
from pathlib import Path

DATA = Path(os.environ.get("DK_DATA", "data")).expanduser()
HF_HUB = Path(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")).expanduser()
