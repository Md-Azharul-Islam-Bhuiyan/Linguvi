"""Out-of-tree vLLM Model Registration Plugin with Re-entrancy Guard."""

import logging

logger = logging.getLogger("custom_vllm_plugin")

_REGISTERED = False


def register():
    """Entry point for vllm.general_plugins.

    Uses lazy string imports and a re-entrancy guard to safely support
    multi-worker environments.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    try:
        from vllm import ModelRegistry

        ModelRegistry.register_model(
            "MyCustomArch",
            "custom_vllm_plugin.model:MyCustomForCausalLM",
        )
        _REGISTERED = True
        logger.info("Successfully registered MyCustomArch into vLLM ModelRegistry.")
    except ImportError:
        logger.warning(
            "vLLM not installed in current environment; plugin registration skipped."
        )
        _REGISTERED = True
