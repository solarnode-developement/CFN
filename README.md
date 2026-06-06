# Concept Field Network (CFN)

**Concept Field Network (CFN)** is a dependency-free symbolic AI reference architecture centered on concept fields, graph intelligence, persistent memory, abstraction discovery, rule learning, and language construction. It is not a transformer, neural network, embedding model, attention model, diffusion model, vector database, retrieval system, or LLM wrapper.

## Quick Start

Run the single-file reference implementation directly:

```bash
python3 cfn.py demo --prompt "What is a dog?"
```

Train and save a model:

```bash
python3 cfn.py train --text "Dog is animal. Dog is pet. Animal has life." --output model.cfml
```

Ask the saved model a question:

```bash
python3 cfn.py ask "What is dog?" --model model.cfml --reasoning
```

Use CFN as a Python SDK:

```python
from cfn import CFN

cfn = CFN()
cfn.train_text("Dog is animal. Animal has life.")
print(cfn.ask("What is dog?"))
cfn.save("model.cfml")
```

## Project Structure

| Path | Purpose |
|---|---|
| `cfn.py` | Feature-complete single-file reference implementation. |
| `src/` | Modular facade mirroring the single-file API. |
| `tests/test_cfn.py` | Standard-library unit tests. |
| `benchmarks/benchmark_cfn.py` | Synthetic training and query benchmark. |
| `examples/build_example_model.py` | Example model builder. |
| `examples/example_model.cfml` | Generated example model. |
| `ARCHITECTURE.md` | Architecture specification and component map. |
| `IMPLEMENTATION_PLAN.md` | Implementation status and future scaling plan. |
| `docs/architecture.mmd` | Mermaid architecture diagram source. |
| `docs/architecture.png` | Rendered architecture diagram. |

## CLI Commands

| Command | Description |
|---|---|
| `demo` | Build and query a small demonstration model. |
| `train` | Train from text, JSON, JSONL, Alpaca-style, ChatML-style, ShareGPT-style, or conversational records. |
| `ask` | Query a model and optionally show the reasoning chain. |
| `inspect` | Report counts for concepts, relationships, rules, memories, and contradictions. |
| `benchmark` | Run a synthetic benchmark. |
| `vision` | Analyze a PGM/PPM image through non-neural edge and region analysis. |

## Key Features

*   **Hybrid Fluidity Engine**: Combines advanced symbolic construction (Markov, PCFG, Discourse Schemas) with an **Extremely Light Neural Polisher** (T5-small) for grammatical refinement and linguistic nuance.
*   **Intent-Aware Construction**: Automatically detects task intent and applies domain-specific rhetorical strategies.
*   **Discourse Schema Engine**: Applies structured schemas (e.g., Narrative Arc, Analytical Thesis) to ensure logical flow in complex outputs.
*   **Stochastic Lexical Selector**: Uses statistical collocations to select contextually appropriate word variants.
*   **Symbolic Reasoning**: Transparent, traceable reasoning chains based on a persistent concept graph.
*   **Zero-Shot Learning**: Instantaneous graph insertion of new facts without iterative training.
*   **Self-Learning Language Layer**: The system learns linguistic patterns and vocabulary directly from training data to improve its own generation.
*   **Universal Dataset Compatibility**: Native support for Alpaca, ShareGPT, ChatML, and standard math/reasoning datasets.
*   **Hybrid Vision Backbone**: Combines symbolic shape analysis with a lightweight neural backbone (MobileNetV3) for high-level visual concept recognition.
*   **Tool-Calling & Thinking**: Support for internal reasoning chains within `<think>` tags and a dedicated engine for executing external tools.
*   **OpenAI-Compatible API**: A FastAPI-based layer that allows CFN to be used as a drop-in replacement for LLMs in existing applications.


## Design Principle

CFN never predicts the next token. It extracts concepts, activates a transient field, traverses and reasons over a persistent graph, builds a semantic plan, and constructs language from symbolic meaning.

