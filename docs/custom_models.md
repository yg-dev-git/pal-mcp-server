# Custom Models Configuration

PAL MCP Server supports connecting to custom OpenAI-compatible endpoints (like Ollama, vLLM, LM Studio, or enterprise gateways) and defining model capabilities.

## Single Provider Configuration (Legacy)

To connect a single custom endpoint, use the following environment variables:

```bash
CUSTOM_API_URL=http://localhost:11434/v1
CUSTOM_API_KEY=your_key_here  # Optional for some providers
CUSTOM_MODEL_NAME=llama3.2
```

Models are defined in `conf/custom_models.json`.

## Multi-Provider Configuration

You can configure multiple custom endpoints simultaneously by using named environment variables. This is useful when you want to use models from different providers (e.g., local Ollama + remote GLM + remote DeepSeek) in the same session.

### Naming Convention

Use the pattern `CUSTOM_<NAME>_<VARIABLE>`:

- `CUSTOM_<NAME>_URL`: The API base URL
- `CUSTOM_<NAME>_KEY`: The API key
- `CUSTOM_<NAME>_CONFIG`: Path to the model configuration file (optional, defaults to empty registry)

### Example Configuration

```bash
# Provider 1: GLM (Zhipu AI)
CUSTOM_GLM_URL=https://open.bigmodel.cn/api/coding/paas/v4/
CUSTOM_GLM_KEY=your_glm_api_key
CUSTOM_GLM_CONFIG=/app/conf/custom_glm_models.json

# Provider 2: DeepSeek
CUSTOM_DEEPSEEK_URL=https://api.deepseek.com/v1
CUSTOM_DEEPSEEK_KEY=your_deepseek_api_key
CUSTOM_DEEPSEEK_CONFIG=/app/conf/custom_deepseek_models.json

# Provider 3: Local Ollama (Legacy/Default)
CUSTOM_API_URL=http://localhost:11434/v1
# ...
```

### Model Configuration Files

For each provider, create a corresponding JSON configuration file in the `conf/` directory.

**Example `conf/custom_glm_models.json`:**

```json
{
  "models": [
    {
      "model_name": "glm-4-flash",
      "aliases": ["glm/flash", "flash-glm"],
      "context_window": 128000,
      "max_output_tokens": 40000,
      "supports_images": false,
      "description": "GLM-4 Flash via Zhipu AI API"
    }
  ]
}
```

### Model Routing

PAL automatically routes requests to the correct provider based on the model name.

1. **Direct Match:** If you request `glm-4-flash`, it routes to the GLM provider because that model is defined in its config.
2. **Alias Match:** If you request `flash-glm`, it resolves to `glm-4-flash` and routes to GLM.
3. **Prefix Match:** You can force routing using the provider name prefix (case-insensitive):
   - `glm/some-model` -> Routes to GLM provider
   - `deepseek/coder` -> Routes to DeepSeek provider

### Conflict Resolution

If multiple providers define the same model name, PAL will log a warning and assign the model to the provider that was loaded first (alphabetical order of provider names). To avoid ambiguity, use unique model names or aliases in your configuration files.

### Security

- Config files must be located within the `conf/` directory to prevent path traversal attacks.
- Environment variable names should use alphanumeric characters and underscores.
