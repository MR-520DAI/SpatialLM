from importlib import import_module

from .layout.layout import Layout
from .layout.entity import Wall, Door, Window, Bbox

_MODEL_MODULES = {
    "SpatialLMLlamaForCausalLM": ".model.spatiallm_llama",
    "SpatialLMLlamaConfig": ".model.spatiallm_llama",
    "SpatialLMQwenForCausalLM": ".model.spatiallm_qwen",
    "SpatialLMQwenConfig": ".model.spatiallm_qwen",
}


def register_models():
    """Load the custom model registrations before using Transformers Auto classes."""
    for module in dict.fromkeys(_MODEL_MODULES.values()):
        import_module(module, __name__)


def __getattr__(name):
    module = _MODEL_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "Layout",
    "Wall",
    "Door",
    "Window",
    "Bbox",
    "SpatialLMLlamaForCausalLM",
    "SpatialLMLlamaConfig",
    "SpatialLMQwenForCausalLM",
    "SpatialLMQwenConfig",
    "register_models",
]
