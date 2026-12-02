# OpenCode connection (TPU project)

The TPU preflight notebook does not start an inference API yet, so there is no endpoint to add to OpenCode.

After a TPU backend successfully loads Qwen3.6 and passes local authenticated `/v1/models` and chat-completion tests, add its OpenAI-compatible URL to your existing OpenCode provider configuration. Do not replace unrelated providers. Keep API keys in a local ignored secret file and never commit them.

A Cloudflare Quick Tunnel should only be started after local API authentication is verified. The URL is temporary and changes after the tunnel restarts.
