"""torch_model_injector: generic, restorable model surgery for sparsity research.

Usage:
    from torch_model_injector import inject, uninject, collect_stats
    from torch_model_injector.policies import MagnitudePrune

    report = inject(model, MagnitudePrune, {"sparsity": 0.5}, include=["*mlp*"])
    ... run the model / an eval ...
    stats = collect_stats(model)
    uninject(model)
"""

__version__ = "0.2.0.dev0"

# Lazy (PEP 562): importing the package, or a torch-free module of it (``sharedspec``,
# ``units.vector_matvec``; the study goldens of ``studies/tmi_studies/units`` likewise),
# does not import torch, so the hardware environment (no torch) imports them as they are.
# The names below load their module, and torch with it, on first use.
_LAZY = {
    "ATTN_IMPL_KEY": "attention", "AttentionPolicy": "attention",
    "IdentityAttention": "attention", "eager_attention": "attention",
    "InjectedModule": "inject", "InjectionReport": "inject", "collect_stats": "inject",
    "inject": "inject", "uninject": "inject",
    "summarize": "metrics",
    "Identity": "policy", "Policy": "policy",
    "Spec": "spec", "inject_spec": "spec", "parse_spec": "spec",
    "SpecError": "sharedspec",
    "select_modules": "target",
}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})


def _keep_functions() -> None:
    """``import torch_model_injector.inject`` sets the package attribute ``inject`` to the
    submodule, which would hide the function of that name (the eager ``__init__`` rebound
    it afterwards): keep the function."""
    import sys
    import types

    shadowed = {name for name, mod in _LAZY.items() if name == mod}

    class _Package(types.ModuleType):
        def __setattr__(self, name: str, value: object) -> None:
            if name in shadowed and isinstance(value, types.ModuleType):
                value = getattr(value, name)
            super().__setattr__(name, value)

    sys.modules[__name__].__class__ = _Package


_keep_functions()


__all__ = [
    "InjectedModule",
    "InjectionReport",
    "Policy",
    "Identity",
    "AttentionPolicy",
    "IdentityAttention",
    "ATTN_IMPL_KEY",
    "eager_attention",
    "inject",
    "uninject",
    "collect_stats",
    "select_modules",
    "summarize",
    "Spec",
    "SpecError",
    "parse_spec",
    "inject_spec",
]
