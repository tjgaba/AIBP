<div align="center">

# AIBP OSS

### The open-source, Rust-native AI gateway for LLMs and AI agents

**One OpenAI-compatible API in front of every model.** Route, govern, secure, cache, and
observe all your LLM and AI-agent traffic from a single control point — shipped as one
static binary with low per-request overhead. Run it in your infrastructure for free,
forever.

*Built by the original creators of [Apache APISIX](https://apisix.apache.org/).*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/Built%20with-Rust-orange.svg)](https://www.rust-lang.org/)
[![Docs](https://img.shields.io/badge/docs-read-3aa757.svg)](https://docs.api7.ai/ai-gateway/)
[![Website](https://img.shields.io/badge/website-api7.ai-1a73e8.svg)](https://api7.ai/ai-gateway)

[**Start free**](https://api7.ai/ai-gateway?utm_source=github&utm_medium=readme&utm_campaign=ai-gateway) ·
[**Documentation**](https://docs.api7.ai/ai-gateway/) ·
[**Quickstart**](https://docs.api7.ai/ai-gateway/getting-started/gateway-quickstart) ·
[**AIBP Enterprise and AIBP Cloud**](https://api7.ai/ai-gateway?utm_source=github&utm_medium=readme&utm_campaign=cloud) ·
[**Roadmap**](ROADMAP.md)

<br>

<img src="assets/aibp-architecture.svg" alt="AIBP OSS architecture — one OpenAI- or Anthropic-compatible API in front of OpenAI, Anthropic, Gemini/Vertex, Bedrock, Azure OpenAI, and DeepSeek, with API key auth, rate and token limits, guardrails, caching, routing and failover, and observability in between" width="100%">

</div>

---

**AIBP OSS** is the open-source product built around the Rust-native AIBP gateway. The
gateway puts a single, OpenAI-compatible API in front of every LLM provider — OpenAI,
Anthropic, Google Gemini, AWS Bedrock, Azure OpenAI, DeepSeek, and any OpenAI-compatible
endpoint. It gives platform teams one place to route, govern, secure, and observe LLM
traffic, with first-class SSE streaming and low gateway overhead.

It runs as a **single static binary** — low cold-start, lock-free config reads, and hot
configuration reloads with no restarts: declare resources in one `resources.yaml` and
reload on `SIGHUP`, or point the gateway at etcd for a multi-replica cluster. Run the
gateway in your infrastructure, or connect it to **AIBP Enterprise** or
**[AIBP Cloud](https://api7.ai/ai-gateway?utm_source=github&utm_medium=readme&utm_campaign=cloud)**
for centralized management with team governance, budgets, audit, and a dashboard.

> **AIBP OSS (this repo)** is the open-source product. It runs without a control plane
> using declarative configuration or etcd. The same gateway binary serves as the data
> plane in the commercial products: customers host the control plane with **AIBP
> Enterprise**, while API7 hosts it with **AIBP Cloud**. In all three products, the
> gateway runs in your environment and calls providers directly; live AI traffic does not
> pass through either control plane. The proxy API is identical throughout.
> **[Talk to us about AIBP Enterprise or AIBP Cloud →](https://api7.ai/contact?utm_source=github&utm_medium=readme&utm_campaign=cloud)**

## ⚡ Quickstart

One container. No control plane, no database, no configuration store — the gateway reads
every dynamic resource from one declarative `resources.yaml`.

```yaml
# config.yaml
resources_file: /etc/aibp/resources.yaml
proxy:
  addr: "0.0.0.0:3000"
admin:
  enabled: false          # a declarative gateway needs no admin listener
observability:
  metrics:
    prometheus:
      enabled: true
      addr: "0.0.0.0:9090"
```

```yaml
# resources.yaml
_format_version: "1"

provider_keys:
  - display_name: openai-main
    provider: openai
    api_key: ${OPENAI_API_KEY}        # interpolated from the environment

models:
  - display_name: my-model
    provider: openai
    model_name: gpt-4o-mini
    provider_key: openai-main

api_keys:
