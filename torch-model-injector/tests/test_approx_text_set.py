"""``approx-check``'s text set comes from the Hugging Face cache by the hub's own
resolution at a pinned revision (not by globbing one user's cache), and a missing file
stops the run with a message that says how to fetch it. No network: the hub call is
replaced."""

from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
hub = pytest.importorskip("huggingface_hub")

from torch_model_injector import approx_check as ac  # noqa: E402


class _Tok:
    bos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        class _Out:
            input_ids = [ord(c) for c in text]

        return _Out()


def test_text_set_reads_the_pinned_revision(tmp_path, monkeypatch):
    f = tmp_path / "test.parquet"
    pd.DataFrame({"page": ["abcdef", "ghijkl"]}).to_parquet(f)
    asked = {}

    def fake_download(repo_id, filename, **kw):
        asked.update(repo_id=repo_id, filename=filename, **kw)
        return str(f)

    monkeypatch.setattr(hub, "hf_hub_download", fake_download)
    seqs = ac.text_set(_Tok(), 2, 4)
    assert asked == {**ac.TEXT_SET, "repo_type": "dataset"}
    assert len(ac.TEXT_SET["revision"]) == 40  # a full commit, never a branch name
    assert seqs == [[1, *map(ord, "abc")], [1, *map(ord, "def")]]


def test_missing_text_set_says_how_to_fetch_it(monkeypatch):
    def offline(*a, **kw):
        raise hub.errors.LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(hub, "hf_hub_download", offline)
    with pytest.raises(SystemExit) as e:
        ac.text_set(_Tok(), 2, 4)
    msg = str(e.value)
    assert ac.TEXT_SET["revision"] in msg and "LocalEntryNotFoundError" in msg
    assert "hf download EleutherAI/wikitext_document_level" in msg
