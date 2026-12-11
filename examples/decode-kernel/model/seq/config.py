"""Parameters of the sequencer study: the only place a parameter is defined.

The package renders PARAMS into hw/seq/gen/params.h (committed, never edited) and checks
it on every `asp regress`; a one-run override goes through `--set NAME=V` or ASP_PARAMS.
The kernel's own dimensions are not here: they come from the kernel study's configuration
table (vendored `model/dk_config.py`) through the command table
(`model/seq_table.py`, rendered into hw/seq/gen/seq_table.h), and KCFG picks one.
"""

PARAMS: dict[str, int] = {
    "KCFG": 2,  # the kernel configuration dk_seq is built for: 0 toy-B, 1 toy-D, 2 l1b,
    #            3 toy-D with one attention engine (the sims' error-path runs at E = 1)
    "TB_STEPS": 2,  # steps of each call in the C testbench's cases
    "TB_PLANTS": 1,  # vectors only: 1 adds one planted-status case per unit
    "POLICY": 1,  # the error policy (model/dk_seq.py::policy_flags): 1 every command after
    #               the refusal's phase flagged VOID (the kernel's dk_graph, 455e468); 0 none
    "DEFECT": 0,  # planted negative control: 0 none, 1 the last refusal kept, 2 no token
    #               feedback, 3 no phase after a refusal (study.toml [[negative_control]])
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (none)."""
    return {}


from agentsparse.flow.params import finalize

finalize(globals())
