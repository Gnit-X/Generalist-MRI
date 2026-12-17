"""Task-independent medical imaging sandbox; contains no segmentation strategy."""
__version__ = "0.1.0"


def __getattr__(name):
    if name == "MRIAgent":
        from .controller import MRIAgent
        return MRIAgent
    raise AttributeError(name)
