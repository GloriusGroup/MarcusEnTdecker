"""
Research package of the repository: training, analysis, datasets, splits and results.

The runtime modules live in the `entdecker` package. `ml.<module>` below is the same module
object as `entdecker.<module>`, so scripts written against `ml` keep working.
"""

import importlib
import importlib.abc
import importlib.util
import sys

#: ml name -> entdecker name, for the runtime modules and their submodules.
ALIASES = {
    "ml.model": "entdecker.model",
    "ml.energy": "entdecker.energy",
    "ml.utils": "entdecker.utils",
    "ml.prediction": "entdecker.prediction",
    "ml.ensemble": "entdecker.ensemble",
    "ml.reliability": "entdecker.reliability",
    "ml.predict": "entdecker.rates",
    "ml.cli": "entdecker.cli",
}


def _target(name):
    for alias, target in ALIASES.items():
        if name == alias or name.startswith(alias + "."):
            return target + name[len(alias):]
    return None


class _AliasLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # the import system reads the module back from sys.modules after exec_module
        sys.modules[module.__name__] = importlib.import_module(_target(module.__name__))


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if _target(name) is None:
            return None
        return importlib.util.spec_from_loader(name, _AliasLoader())


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
