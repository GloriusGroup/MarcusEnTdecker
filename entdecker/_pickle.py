"""pickle for torch.load: checkpoints written as `ml.*` load as `entdecker.*`."""

from pickle import *  # noqa: F401,F403  (torch.load reads load, Unpickler, ...)
from pickle import Unpickler as _Unpickler


class Unpickler(_Unpickler):
    def find_class(self, module, name):
        if module == "ml" or module.startswith("ml."):
            module = "entdecker" + module[2:]
        return super().find_class(module, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()
