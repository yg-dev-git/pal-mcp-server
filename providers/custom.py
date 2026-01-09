"""Custom API provider implementation."""

import logging
import os
import re

from utils.env import get_env

from .openai_compatible import OpenAICompatibleProvider
from .registries.custom import CustomEndpointModelRegistry
from .registries.openrouter import OpenRouterModelRegistry
from .shared import ModelCapabilities, ProviderType

class SimpleCustomProvider(OpenAICompatibleProvider):
    """A concrete implementation of OpenAICompatibleProvider for internal use."""

    def get_provider_type(self) -> ProviderType:
        return ProviderType.CUSTOM

    # We might need to override other abstract methods if any,
    # but based on the error, only get_provider_type was mentioned.
    # generate_content is abstract in ModelProvider but implemented in OpenAICompatibleProvider.

class CustomProvider(OpenAICompatibleProvider):
    """Adapter for self-hosted or local OpenAI-compatible endpoints.

    Role
        Provide a uniform bridge between the MCP server and user-managed
        OpenAI-compatible services (Ollama, vLLM, LM Studio, bespoke gateways).
        By subclassing :class:`OpenAICompatibleProvider` it inherits request and
        token handling, while the custom registry exposes locally defined model
        metadata.

        It also acts as a router for multiple custom endpoints configured via
        indexed environment variables (CUSTOM_API_URL_1, CUSTOM_API_URL_2, etc.).

    Notable behaviour
        * Uses :class:`OpenRouterModelRegistry` to load model definitions and
          aliases so custom deployments share the same metadata pipeline as
          OpenRouter itself.
        * Normalises version-tagged model names (``model:latest``) and applies
          restriction policies just like cloud providers, ensuring consistent
          behaviour across environments.
        * Supports multiple endpoints by routing requests based on model name.
    """

    FRIENDLY_NAME = "Custom API"

    # Model registry for managing configurations and aliases
    _registry: CustomEndpointModelRegistry | None = None

    def __init__(self, api_key: str = "", base_url: str = "", **kwargs):
        """Initialize Custom provider for local/self-hosted models.

        This provider supports any OpenAI-compatible API endpoint including:
        - Ollama (typically no API key required)
        - vLLM (may require API key)
        - LM Studio (may require API key)
        - Text Generation WebUI (may require API key)
        - Enterprise/self-hosted APIs (typically require API key)

        Args:
            api_key: API key for the custom endpoint. Can be empty string for
                    providers that don't require authentication (like Ollama).
                    Falls back to CUSTOM_API_KEY environment variable if not provided.
            base_url: Base URL for the custom API endpoint (e.g., 'http://localhost:11434/v1').
                     Falls back to CUSTOM_API_URL environment variable if not provided.
            **kwargs: Additional configuration passed to parent OpenAI-compatible provider

        Raises:
            ValueError: If no base_url is provided via parameter or environment variable
        """
        # Map to store additional providers for multi-endpoint support
        # model_name -> OpenAICompatibleProvider instance
        self._additional_providers: dict[str, OpenAICompatibleProvider] = {}

        # Fall back to environment variables only if not provided
        if not base_url:
            base_url = get_env("CUSTOM_API_URL", "") or ""
        if not api_key:
            api_key = get_env("CUSTOM_API_KEY", "") or ""

        # Initialize model registry first so we can register models
        if CustomProvider._registry is None:
            CustomProvider._registry = CustomEndpointModelRegistry()
            # Log loaded models and aliases only on first load
            models = self._registry.list_models()
            aliases = self._registry.list_aliases()
            logging.info(f"Custom provider loaded {len(models)} models with {len(aliases)} aliases")

        # Load additional providers from environment variables (CUSTOM_API_URL_1, etc.)
        self._load_additional_providers()

        # If we have no base_url but have additional providers, use a dummy or the first one as "base"
        # to satisfy the parent class, while routing requests.
        if not base_url and self._additional_providers:
             # Use the first additional provider as the "default" for the parent class
             # This effectively makes the first indexed provider the "main" one if no legacy one exists
             first_model = next(iter(self._additional_providers))
             first_provider = self._additional_providers[first_model]
             base_url = first_provider.base_url
             api_key = first_provider.api_key or ""
             logging.info(f"No default CUSTOM_API_URL set, promoting indexed provider for model {first_model} as default")
        elif not base_url:
             # If no additional providers and no base url, raise error
             raise ValueError(
                "Custom API URL must be provided via base_url parameter or CUSTOM_API_URL environment variable"
            )

        # For Ollama and other providers that don't require authentication,
        # set a dummy API key to avoid OpenAI client header issues
        if not api_key:
            api_key = "dummy-key-for-unauthenticated-endpoint"
            logging.debug("Using dummy API key for unauthenticated custom endpoint")

        logging.info(f"Initializing Custom provider with endpoint: {base_url}")

        self._alias_cache: dict[str, str] = {}

        super().__init__(api_key, base_url=base_url, **kwargs)


    def _load_additional_providers(self):
        """Scan environment variables for additional custom provider configurations."""
        # Get all environment keys
        env_keys = os.environ.keys()

        configs = {}

        for key in env_keys:
            if key.startswith("CUSTOM_API_URL_") and key[15:].isdigit():
                index = key[15:]
                url = os.environ.get(key)
                if not url:
                    continue

                api_key_var = f"CUSTOM_API_KEY_{index}"
                model_var = f"CUSTOM_MODEL_NAME_{index}"

                api_key = os.environ.get(api_key_var, "") or ""
                # For consistency with main init, use dummy key if empty
                if not api_key:
                    api_key = "dummy-key-for-unauthenticated-endpoint"

                model_names_str = os.environ.get(model_var, "")
                if not model_names_str:
                    logging.warning(f"Found {key} but no corresponding {model_var}. Skipping.")
                    continue

                model_names = [m.strip() for m in model_names_str.split(",") if m.strip()]

                if not model_names:
                    continue

                configs[index] = {
                    "url": url,
                    "api_key": api_key,
                    "models": model_names
                }

        # Process found configurations
        for index, config in configs.items():
            url = config["url"]
            key = config["api_key"]
            models = config["models"]

            logging.info(f"Initializing additional custom provider {index} for models {models} at {url}")

            try:
                # Create a standalone provider instance
                # We use SimpleCustomProvider which implements the abstract methods
                provider = SimpleCustomProvider(api_key=key, base_url=url)

                for model in models:
                    # Map model to this provider
                    self._additional_providers[model] = provider

                    # Register model dynamically if not exists
                    self._register_dynamic_model(model)

            except Exception as e:
                logging.error(f"Failed to initialize additional custom provider {index}: {e}")

    def _register_dynamic_model(self, model_name: str):
        """Register a dynamic model into the custom registry."""
        if not self._registry:
            return

        # Check if already registered
        if self._registry.resolve(model_name):
            return

        # Create a basic capability entry
        # We assume some defaults since we don't have full config
        logging.info(f"Registering dynamic model: {model_name}")

        # We hack into the registry internals since there is no public add method
        # Create a generic capability
        from .shared import ModelCapabilities, ProviderType, TemperatureConstraint

        capability = ModelCapabilities(
            model_name=model_name,
            provider=ProviderType.CUSTOM,
            friendly_name=f"Custom ({model_name})",
            description=f"Dynamically configured custom model {model_name}",
            context_window=128000, # Default assumption
            max_output_tokens=4096,
            supports_images=False,
            supports_extended_thinking=False,
            temperature_constraint=TemperatureConstraint.create("range")
        )

        # Inject into registry maps
        self._registry.model_map[model_name] = capability
        self._registry.alias_map[model_name.lower()] = model_name

    def _get_provider_for_model(self, model_name: str):
        """Determine which provider instance to use for a given model."""
        resolved = self._resolve_model_name(model_name)

        # Check specific additional providers first
        if resolved in self._additional_providers:
            return self._additional_providers[resolved]

        return None

    # ------------------------------------------------------------------
    # Overrides for routing
    # ------------------------------------------------------------------

    def generate_content(self, prompt: str, model_name: str, **kwargs):
        """Override to route to appropriate provider instance."""
        provider = self._get_provider_for_model(model_name)

        if provider:
            logging.debug(f"Routing generate_content for {model_name} to additional provider at {provider.base_url}")
            # Use kwargs for clarity and test compatibility
            return provider.generate_content(prompt=prompt, model_name=model_name, **kwargs)

        # Use kwargs for clarity and test compatibility
        return super().generate_content(prompt=prompt, model_name=model_name, **kwargs)

    def count_tokens(self, text: str, model_name: str) -> int:
        """Override to route to appropriate provider instance."""
        provider = self._get_provider_for_model(model_name)

        if provider:
             return provider.count_tokens(text, model_name)

        return super().count_tokens(text, model_name)

    def validate_parameters(self, model_name: str, temperature: float, **kwargs) -> None:
        """Override to route to appropriate provider instance."""
        provider = self._get_provider_for_model(model_name)

        if provider:
            return provider.validate_parameters(model_name, temperature, **kwargs)

        return super().validate_parameters(model_name, temperature, **kwargs)

    # ------------------------------------------------------------------
    # Capability surface
    # ------------------------------------------------------------------
    def _lookup_capabilities(
        self,
        canonical_name: str,
        requested_name: str | None = None,
    ) -> ModelCapabilities | None:
        """Return capabilities for models explicitly marked as custom."""

        builtin = super()._lookup_capabilities(canonical_name, requested_name)
        if builtin is not None:
            return builtin

        registry_entry = self._registry.resolve(canonical_name)
        if registry_entry:
            registry_entry.provider = ProviderType.CUSTOM
            return registry_entry

        logging.debug(
            "Custom provider cannot resolve model '%s'; ensure it is declared in custom_models.json",
            canonical_name,
        )
        return None

    def get_provider_type(self) -> ProviderType:
        """Identify this provider for restriction and logging logic."""

        return ProviderType.CUSTOM

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------

    def _resolve_model_name(self, model_name: str) -> str:
        """Resolve registry aliases and strip version tags for local models."""

        cache_key = model_name.lower()
        if cache_key in self._alias_cache:
            return self._alias_cache[cache_key]

        config = self._registry.resolve(model_name)
        if config:
            if config.model_name != model_name:
                logging.debug("Resolved model alias '%s' to '%s'", model_name, config.model_name)
            resolved = config.model_name
            self._alias_cache[cache_key] = resolved
            self._alias_cache.setdefault(resolved.lower(), resolved)
            return resolved

        if ":" in model_name:
            base_model = model_name.split(":")[0]
            logging.debug(f"Stripped version tag from '{model_name}' -> '{base_model}'")

            base_config = self._registry.resolve(base_model)
            if base_config:
                logging.debug("Resolved base model '%s' to '%s'", base_model, base_config.model_name)
                resolved = base_config.model_name
                self._alias_cache[cache_key] = resolved
                self._alias_cache.setdefault(resolved.lower(), resolved)
                return resolved
            self._alias_cache[cache_key] = base_model
            return base_model

        logging.debug(f"Model '{model_name}' not found in registry, using as-is")
        # Attempt to resolve via OpenRouter registry so aliases still map cleanly
        openrouter_registry = OpenRouterModelRegistry()
        openrouter_config = openrouter_registry.resolve(model_name)
        if openrouter_config:
            resolved = openrouter_config.model_name
            self._alias_cache[cache_key] = resolved
            self._alias_cache.setdefault(resolved.lower(), resolved)
            return resolved

        self._alias_cache[cache_key] = model_name
        return model_name

    def get_all_model_capabilities(self) -> dict[str, ModelCapabilities]:
        """Expose registry capabilities for models marked as custom."""

        if not self._registry:
            return {}

        capabilities = {}
        for model in self._registry.list_models():
            config = self._registry.resolve(model)
            if config:
                capabilities[model] = config
        return capabilities
