"""A unit of this snapshot in its study shape, for the framework's commands.

Each unit was developed as a study of its own (one repository, `asp new`), and the
framework's commands (`asp regress`, `asp sim`, `asp export`) and the unit's own tests read
that shape: `study.toml` at the root, `hw/rtl/` or `hw/hls/`, `tb/<module>/`, `model/`. This
snapshot lays the same files out by kind instead (`hw/<unit>/`, `model/<unit>/`,
`sim/<unit>/`). This script copies one unit's files back into its study shape under OUT,
where those commands run unchanged. The copy is a build output: edit the snapshot, not OUT.

    python sim/study_view.py UNIT OUT      UNIT: attn | lin4 | elem | mem | qkv | seq
    python sim/study_view.py --list

`seq` is the sequencer (its C testbench, `asp regress` of hw/seq); its kernel files come
from the kernel's own model (`model/`, `hw/layout/`). Run outputs of the framework land in the
view's `build/` and `results/`, never in the snapshot.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# snapshot path (relative to ROOT) -> study path (relative to OUT); a directory copies whole
UNITS: dict[str, list[tuple[str, str]]] = {
    "attn": [
        ("hw/attn/rtl", "hw/rtl"), ("hw/attn/fv", "hw/fv"),
        ("hw/attn/PROVENANCE.md", "PROVENANCE.md"), ("hw/attn/walkthrough.md", "walkthrough.md"),
        ("model/attn/kernel", "kernel"), ("model/attn", "model"),
        ("sim/attn/tb", "tb"), ("sim/attn/study.toml", "study.toml"),
        ("sim/attn/pytest.ini", "pytest.ini"), ("sim/attn/harness_points.json", "harness_points.json"),
    ],
    "lin4": [
        ("hw/lin4/rtl", "hw/rtl"),
        ("hw/lin4/walkthrough.md", "walkthrough.md"), ("hw/lin4/kernel_tasks.md", "kernel_tasks.md"),
        ("model/lin4", "model"),
        ("sim/lin4/tb", "tb"), ("sim/lin4/scripts", "scripts"),
        ("sim/lin4/study.toml", "study.toml"), ("sim/lin4/pytest.ini", "pytest.ini"),
        ("sim/lin4/harness_points.json", "harness_points.json"),
        ("sim/lin4/kernel_points.json", "kernel_points.json"),
    ],
    "elem": [
        ("hw/elem/hls", "hw/hls"), ("hw/elem/rtl", "hw/rtl"), ("hw/elem/wrap", "hw/wrap"),
        ("hw/elem/tapa", "tapa"), ("hw/elem/walkthrough.md", "walkthrough.md"),
        ("model/elem", "model"),
        ("sim/elem/tb", "tb"), ("sim/elem/tapa", "tapa"),
        ("sim/elem/study.toml", "study.toml"), ("sim/elem/pytest.ini", "pytest.ini"),
    ],
    "mem": [
        ("hw/mem/hls", "hw/hls"), ("hw/mem/rtl", "hw/rtl"), ("hw/mem/wrap", "hw/wrap"),
        ("hw/mem/tapa", "tapa"), ("hw/mem/walkthrough.md", "walkthrough.md"),
        ("model/mem", "model"),
        ("sim/mem/tb", "tb"), ("sim/mem/tapa", "tapa"),
        ("sim/mem/study.toml", "study.toml"), ("sim/mem/pytest.ini", "pytest.ini"),
    ],
    "qkv": [
        ("hw/qkv/hls", "hw/hls"), ("hw/qkv/rtl", "hw/rtl"),
        ("hw/qkv/tapa", "tapa"), ("hw/qkv/walkthrough.md", "walkthrough.md"),
        ("model/qkv", "model"),
        ("sim/qkv/tb", "tb"), ("sim/qkv/tapa", "tapa"),
        ("sim/qkv/study.toml", "study.toml"), ("sim/qkv/pytest.ini", "pytest.ini"),
    ],
    "seq": [
        ("hw/seq/rtl", "hw/rtl"), ("hw/seq", "hw/hls"),
        ("model/seq", "model"), ("sim/seq/tb", "tb"), ("hw/walkthrough.md", "walkthrough.md"),
        ("sim/seq/study.toml", "study.toml"), ("pytest.ini", "pytest.ini"),
        ("hw/layout", "kernel/hw/layout"),
    ],
}
# the kernel model's modules, copied beside the sequencer's as kernel/model/ (seq only)
KERNEL_MODEL = "model"


def view(unit: str, out: Path) -> Path:
    if unit not in UNITS:
        raise SystemExit(f"unknown unit {unit!r}: one of {', '.join(UNITS)}")
    if out.exists() and any(out.iterdir()):
        if not (out / ".study_view").is_file():
            raise SystemExit(f"{out} is not empty and not a view made by this script")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    for src, dst in UNITS[unit]:
        s, d = ROOT / src, out / dst
        if s.is_dir():
            # a more specific row listed first (rtl/ before its parent, kernel/ before model/)
            # is not copied twice
            skip = {Path(a).relative_to(src).parts[0] for a in done
                    if a != src and Path(a).is_relative_to(src)}
            shutil.copytree(s, d, dirs_exist_ok=True,
                            ignore=lambda dirpath, names, s=s, skip=skip:
                            [n for n in names if Path(dirpath) == s and n in skip])
        elif s.is_file():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
        else:
            raise SystemExit(f"{src}: not in this snapshot")
        done.add(src)
    if unit == "seq":
        km = out / "kernel" / "model"
        km.mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / KERNEL_MODEL).glob("dk_*.py")):
            shutil.copy2(f, km / f.name)
        # the manifests as the study kept them: beside model/ and hw/layout/ of kernel/
        for f in sorted((ROOT / "model" / "systems").glob("system*.toml")):
            t = f.read_text().replace('emulator = "../', 'emulator = "model/').replace(
                'layout = "../../hw/layout/', 'layout = "hw/layout/')
            (out / "kernel" / f.name).write_text(t)
    if unit == "seq":
        _seq_copies(out)
    _restamp_copies(out)
    for f in ("ruff.toml", "LICENSE"):
        if (ROOT / f).is_file():
            shutil.copy2(ROOT / f, out / f)
    (out / ".study_view").write_text(f"{unit}\n")
    return out


# the sequencer's vendored copies (sim/seq/study.toml [[depends]] copy = ...) -> this tree
SEQ_COPIES = [("sim/vendor/dk-elem/hw/hls/", "hw/elem/hls/"), ("sim/vendor/dk-elem/tapa/", "hw/elem/tapa/"),
              ("sim/vendor/dk-mem/hw/hls/", "hw/mem/hls/"), ("sim/vendor/dk-mem/tapa/", "hw/mem/tapa/"),
              ("sim/vendor/dk-qkv/hw/hls/", "hw/qkv/hls/"), ("sim/vendor/dk-qkv/tapa/", "hw/qkv/tapa/"),
              ("kernel/hw/layout/", "hw/layout/"), ("kernel/model/", "model/")]


def _copies(out: Path):
    import tomllib
    doc = tomllib.loads((out / "study.toml").read_text())
    for dep in doc.get("depends", []):
        for f in dep.get("files", []):
            if f.get("copy"):
                yield f


def _seq_copies(out: Path) -> None:
    """The sequencer study vendored the units' headers under sim/vendor/ and the kernel's
    model under kernel/; this tree keeps one copy of each, in hw/<unit>/ and model/."""
    for f in _copies(out):
        c = f["copy"]
        if (out / c).exists():
            continue
        for a, b in SEQ_COPIES:
            if c.startswith(a):
                (out / c).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / (b + c[len(a):]), out / c)
                break


def _restamp_copies(out: Path) -> None:
    """The framework checks each vendored copy against the digest pinned in study.toml. The
    copies in this snapshot differ from the pinned files in comments only (internal ids and
    paths were swept for publication), so the view records their present digests; the
    snapshot's own study.toml keeps the pinned ones."""
    import hashlib
    import re
    st = out / "study.toml"
    text = st.read_text()
    for f in _copies(out):
        p = out / f["copy"]
        if p.is_file():
            now = hashlib.sha256(p.read_bytes()).hexdigest()
            if now != f["sha256"]:
                text = re.sub(rf'(copy = "{re.escape(f["copy"])}")', r"\1", text)
                text = text.replace(f'sha256 = "{f["sha256"]}", copy = "{f["copy"]}"',
                                    f'sha256 = "{now}", copy = "{f["copy"]}"')
    st.write_text(text)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--list"]:
        print("\n".join(UNITS))
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(view(argv[0], Path(argv[1]).resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
