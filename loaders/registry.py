"""Maps dataset names to their loader modules."""

from loaders import cremad, mead, ravdess, vidtimit

LOADERS = {module.NAME: module for module in (ravdess, cremad, vidtimit, mead)}


def get_loader(name: str):
    if name not in LOADERS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {', '.join(sorted(LOADERS))}")
    return LOADERS[name]