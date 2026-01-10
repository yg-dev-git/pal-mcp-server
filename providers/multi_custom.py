"""Multi-endpoint provider wrapper for PAL MCP Server."""

import logging
import os
import re
from typing import Optional, Any

from utils.env import get_env

from .base import ModelProvider
from .custom import CustomProvider
from .shared import ModelCapabilities, ModelResponse, ProviderType

logger = logging.getLogger(__name__)

class MultiCustomProvider(ModelProvider):
    """Wrapper that manages multiple CustomProvider instances based on configuration.

    This class serves as the unified entry point for all custom OpenAI-compatible providers.
    It handles:
    1. Legacy configuration (CUSTOM_API_URL, etc.)
    2. Multi-provider configuration (CUSTOM_GLM_URL, CUSTOM_DEEPSEEK_URL, etc.)
    3. Routing requests to the appropriate underlying CustomProvider
    """

    def __init__(self, api_key: str = "", **kwargs):
        """Initialize MultiCustomProvider.

        Args:
            api_key: Not used directly by MultiCustomProvider, but part of signature.
                     Individual providers get their keys from environment variables.
            **kwargs: Configuration passed to providers.
        """
        # MultiCustomProvider itself doesn't need an API key, as it delegates
        super().__init__(api_key="multi-provider-wrapper", **kwargs)

        self._providers: dict[str, CustomProvider] = {}
        self._model_to_provider_map: dict[str, str] = {}

        # 1. Discover and initialize providers
        self._discover_and_init_providers()

        # 2. Build routing map
        self._build_model_routing_map()

    def get_provider_type(self) -> ProviderType:
        return ProviderType.CUSTOM

    def _discover_and_init_providers(self):
        """Discover provider configurations from environment variables."""

        # 1. Legacy Provider (CUSTOM_API_*)
        # Always check for this first to maintain strict backward compatibility
        legacy_url = get_env("CUSTOM_API_URL")
        if legacy_url:
            try:
                logger.info(f"Initializing Legacy Custom Provider (CUSTOM_API_*)")
                legacy_provider = CustomProvider(
                    api_key=get_env("CUSTOM_API_KEY", "") or "",
                    base_url=legacy_url,
                    provider_name="Legacy Custom"
                )
                self._providers["legacy"] = legacy_provider
            except Exception as e:
                logger.error(f"Failed to initialize legacy custom provider: {e}")

        # 2. Named Providers (CUSTOM_<NAME>_*)
        # Regex to find CUSTOM_NAME_URL patterns
        # We look for CUSTOM_([A-Z0-9]+)_URL
        env_vars = os.environ.keys()

        provider_names = set()
        for key in env_vars:
            if key.startswith("CUSTOM_") and key.endswith("_URL") and key != "CUSTOM_API_URL":
                # Extract NAME
                # CUSTOM_GLM_URL -> GLM
                parts = key.split("_")
                if len(parts) >= 3:
                    # Join middle parts in case of CUSTOM_MY_PROVIDER_URL
                    name = "_".join(parts[1:-1])
                    if name:
                        provider_names.add(name)

        # Sort for deterministic loading order
        for name in sorted(list(provider_names)):
            self._init_named_provider(name)

    def _init_named_provider(self, name: str):
        """Initialize a specific named provider."""
        url_var = f"CUSTOM_{name}_URL"
        key_var = f"CUSTOM_{name}_KEY"
        config_var = f"CUSTOM_{name}_CONFIG"

        url = get_env(url_var)
        if not url:
            return

        api_key = get_env(key_var, "") or ""
        config_path = get_env(config_var)

        # Default key if missing (for providers like Ollama)
        if not api_key:
            api_key = "dummy-key-for-unauthenticated-endpoint"

        provider_id = name.lower()

        try:
            logger.info(f"Initializing Custom Provider: {name}")
            provider = CustomProvider(
                api_key=api_key,
                base_url=url,
                config_path=config_path,
                provider_name=f"Custom ({name})"
            )
            self._providers[provider_id] = provider
        except Exception as e:
            fail_fast = get_env("CUSTOM_MULTI_FAIL_FAST", "false").lower() == "true"
            msg = f"Failed to initialize provider '{name}': {e}"
            if fail_fast:
                raise RuntimeError(msg) from e
            else:
                logger.warning(f"{msg}. Continuing...")

    def _build_model_routing_map(self):
        """Build map of model names to provider IDs."""
        self._model_to_provider_map.clear()

        # We iterate providers in a specific order:
        # Named providers first (alphabetical), then Legacy.
        # This allows named providers to "claim" models explicitly defined in their configs.
        # Legacy acts as a catch-all if it claims the same model, but we want determinism.

        # Actually, let's prioritize:
        # 1. Named providers (sorted)
        # 2. Legacy provider

        providers_to_scan = [p for p in sorted(self._providers.keys()) if p != "legacy"]
        if "legacy" in self._providers:
            providers_to_scan.append("legacy")

        for provider_id in providers_to_scan:
            provider = self._providers[provider_id]

            # Get all models this provider knows about
            # Note: list_models might return empty if no registry config,
            # unless the provider has some dynamic discovery (which CustomProvider usually doesn't have without config)
            # However, for legacy, we might have CUSTOM_MODEL_NAME set which might be used if we extended CustomProvider to read it.
            # But the current CustomProvider reads from registry.

            # Wait, CustomProvider loads from registry.
            # If no config_path is passed, it loads `conf/custom_models.json`.
            # So "legacy" provider loads that.
            # Named providers load their specific configs.

            models = provider.list_models(respect_restrictions=False)
            for model in models:
                if model in self._model_to_provider_map:
                    existing_id = self._model_to_provider_map[model]
                    logger.warning(
                        f"Model name conflict: '{model}' claimed by both '{existing_id}' and '{provider_id}'. "
                        f"Keeping assignment to '{existing_id}'."
                    )
                else:
                    self._model_to_provider_map[model] = provider_id
                    # Also map aliases if possible?
                    # list_models returns canonical names usually.
                    # We rely on _resolve_provider_for_model to handle alias resolution by checking each provider.

    def _resolve_provider_for_model(self, model_name: str) -> Optional[CustomProvider]:
        """Determine which provider handles the given model."""

        # 1. Direct map lookup (Canonical names)
        if model_name in self._model_to_provider_map:
            return self._providers[self._model_to_provider_map[model_name]]

        # 2. Check each provider for alias resolution
        # This is more expensive but necessary for aliases
        # We follow the same priority order
        providers_to_check = [p for p in sorted(self._providers.keys()) if p != "legacy"]
        if "legacy" in self._providers:
            providers_to_check.append("legacy")

        for provider_id in providers_to_check:
            provider = self._providers[provider_id]
            if provider.validate_model_name(model_name):
                return provider

        # 3. Slash prefix routing (e.g. "glm/flash")
        if "/" in model_name:
            prefix, rest = model_name.split("/", 1)
            prefix = prefix.lower()
            if prefix in self._providers:
                # Try to verify if the provider supports the rest
                # Or just assume if explicit routing is used
                return self._providers[prefix]

        # 4. Fallback: If only one provider exists, try to use it (Legacy behavior mainly)
        if len(self._providers) == 1:
            return next(iter(self._providers.values()))

        # 5. Legacy Fallback: If legacy exists, try it as last resort
        # (This covers cases where model is not in registry but might work generically?)
        if "legacy" in self._providers:
            return self._providers["legacy"]

        return None

    # ------------------------------------------------------------------
    # Forwarding Methods
    # ------------------------------------------------------------------

    def generate_content(
        self,
        prompt: str,
        model_name: str,
        **kwargs,
    ) -> ModelResponse:
        provider = self._resolve_provider_for_model(model_name)
        if not provider:
            # If no provider found, pick one to generate the error message properly
            # or raise here.
            available = self.list_models()
            raise ValueError(f"Unsupported model '{model_name}'. Available models: {', '.join(available)}")

        logger.debug(f"Routing '{model_name}' to provider '{provider._provider_name}'")
        return provider.generate_content(prompt=prompt, model_name=model_name, **kwargs)

    def count_tokens(self, text: str, model_name: str) -> int:
        provider = self._resolve_provider_for_model(model_name)
        if provider:
            return provider.count_tokens(text, model_name)
        return 0

    def validate_parameters(self, model_name: str, temperature: float, **kwargs) -> None:
        provider = self._resolve_provider_for_model(model_name)
        if provider:
            provider.validate_parameters(model_name, temperature, **kwargs)
        else:
            # Fallback validation if model unknown?
            pass

    def get_capabilities(self, model_name: str) -> ModelCapabilities:
        provider = self._resolve_provider_for_model(model_name)
        if provider:
            return provider.get_capabilities(model_name)
        raise ValueError(f"Unsupported model '{model_name}'")

    def list_models(
        self,
        *,
        respect_restrictions: bool = True,
        include_aliases: bool = True,
        lowercase: bool = False,
        unique: bool = False,
    ) -> list[str]:
        """Aggregate models from all providers."""
        all_models = set()

        # Sort to ensure consistent order
        for provider_id in sorted(self._providers.keys()):
            provider = self._providers[provider_id]
            try:
                models = provider.list_models(
                    respect_restrictions=respect_restrictions,
                    include_aliases=include_aliases,
                    lowercase=lowercase,
                    unique=unique
                )
                all_models.update(models)
            except Exception as e:
                logger.warning(f"Failed to list models from {provider_id}: {e}")

        return sorted(list(all_models))

    def validate_model_name(self, model_name: str) -> bool:
        provider = self._resolve_provider_for_model(model_name)
        return provider is not None
