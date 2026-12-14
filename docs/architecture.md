# Antumbra - Architecture

Technical companion to the [README](../README.md): the **single-plane Rust** architecture, the **shared-base adapter** model that is v0, the **SurrealDB** substrate, the **decision chain**, the **training / data flow**, and the **schema**. Reflects the decisions locked as of 2026-05-30 (greenfield, all-Rust, single RTX 3090 Ti, shared-base adapters for v0, heterogeneous composition as the north star).

---

## 1. The thesis, and the two readings of the chain

**Modeling the counterfactual boundary of the agent's own competence is the antumbra.** It is the reason the project exists; everything else is apparatus. Read _conceptually_, the architecture radiates from it:

```mermaid
flowchart TD
    T["Antumbra<br/>counterfactual scope of competence<br/>right-here / wrong-there + governing feature"]
    T --> N1["needs a STABLE substrate<br/>frozen experts"]
    T --> N2["needs PROBES near the edge<br/>shadows"]
    T --> N3["needs to MEASURE correctness<br/>critic + verifiers"]
    T --> N4["is CONSUMED by the gate<br/>router/gate"]
    T --> N5["is REFINED each generation<br/>loop"]
    T --> N6["scales to separate models<br/>north star"]
```

Read as an **engineering** (build-dependency) order, the same pieces fall the other way: frozen experts, shadows and the critic are built first, and the boundary, though it is the heart, comes after them.

---

## 2. System architecture (v0 - shared-base adapters, single-plane Rust)

v0 is **one frozen, code-capable base + a library of frozen LoRA experts + a learned, boundary-conditioned gate.** Composition happens in _latent space_ (adapter mixing), not by piping text between separate models - so the same artifacts serve as both a routable population (pick one adapter = _coverage_) and an in-latent composed model (blend adapters = _composition_). Everything is one Rust process; the only hard seam is training (no Rust Unsloth) - a **DIY `candle`** path for both the QLoRA adapters and the gate.

```mermaid
flowchart TB
    task["task (e.g. a repo task)"] --> GATE
    subgraph RUST["Antumbra - single-plane Rust process"]
        GATE["Learned gate<br/>boundary-conditioned adapter mixer"]
        BASE["shared frozen base (code-capable)"]
        ADPT["frozen LoRA experts - the population"]
        BND["boundary engine<br/>counterfactual scope"]
        CRIT["critic harness<br/>verifiers + (optional) flagship-as-critic"]
        LOOP["generational loop"]
        TR["trainer<br/>candle QLoRA + gate"]
        STORE["store layer · surql-rs"]
    end
    GATE --> ADPT
    ADPT --> BASE
    BASE --> OUT["output"]
    BND -. "scope: which experts are in-scope;<br/>when to escalate" .-> GATE
    LOOP --> TR
    LOOP --> CRIT
    CRIT --> BND
    BND --> STORE
    GATE --> STORE
    GATE <--> GPU["RTX 3090 Ti · 24 GB"]
    TR <--> GPU
    STORE <--> DB[("SurrealDB · graph · vector · doc · flow-state")]
    CRIT -. "out-of-scope / cold-start only" .-> FLAG["optional flagship<br/>escalation tier (shrinks over time)"]
```

- **Serving** - `candle`, through the same model code the trainer uses, so an expert is served by exactly what trained it. One resident base + many adapters, each request's adapter hot-swapped onto the base = **S-LoRA-style multi-adapter serving** on a single GPU. The base comes from the Hugging Face hub as safetensors and every expert is saved as safetensors; no GGUF file is read or written, and nothing is converted to serve. `llama-cpp-2` and `mistral.rs` are not used. A node whose build has no GPU backend, or the Metal one, serves on its CPU from a quantized copy of the base (made in memory as the model loads: `Q6_K` where the CPU has Antumbra's six-bit kernels and `Q8_0` elsewhere; `--serve-quant` picks `q8_0`, `q6_k` or `q4_k`, or `off` for the dense base). Where the CPU has those kernels, requests that wait on the engine are answered in shared passes, each with its own blend of experts and each as it would be answered alone; [running-the-trainer.md](running-the-trainer.md) says which CPUs those are and what was measured.
- **Trainer** - `candle` (`burn` fallback) for LoRA adapters _and_ the gate, over a bf16 base, or a 4-bit one (`Q4_K`, dequantized in the forward) when `antumbra train --quantize-base` asks for it. The heaviest Rust ML work.
- **Substrate** - one SurrealDB instance is every store + the durable flow state.

---

## 3. Training & data flow (verifiable outcomes, not imitation)

Antumbra learns from **verified outcomes in your environment**, with the critic as a _densifier_ - never the source of truth. This is what keeps it grounded (and clear of "trained on a provider's outputs").

```mermaid
flowchart LR
    CORP["your selected repos<br/>(the corpus)"] --> ACT["expert/shadow ACTS<br/>(runs a command, writes code)"]
    ACT --> ENV["environment judges<br/>tests / build / exec = TRUTH"]
    ENV -->|"fail"| CRIT["critic densifies + diagnoses<br/>(verifier rules and/or flagship)<br/>names the governing feature"]
    CRIT --> BND["counterfactual boundary<br/>(scope + governing feature)"]
    ENV -->|"verified outcome"| TRAIN["train on the VERIFIED OUTCOME<br/>(not the critic's text)"]
    BND --> TRAIN
    TRAIN --> GRAD["graduate adapter"]
```

- **The environment is the reward** (a command that works, a test that passes). For coding, this is exec/CI.
- **The critic** (verifier rules, and _optionally_ a flagship model) turns a raw failure into a dense diagnostic signal and **names the governing feature** of the boundary (e.g. "this is a Deno project").
- **You train on the verified outcome, not the critic's words.** The flagship, if used, is a _cold-start accelerator_, not an imitation target - your own repos are the more authoritative teacher.
- **Ideal first domain: coding-over-your-repos** - maximally verifiable, maximally context-scoped (per-repo conventions are textbook boundaries), data is yours. This pushes the shared base toward a **code-capable** model so experts can _act_ well enough to generate learnable counterfactuals.

---

## 4. v0 scope vs the north star

```mermaid
flowchart TB
    subgraph V0["v0 - shared-base adapters (build now)"]
        G["RTX 3090 Ti · 24 GB"]
        G --> S1["one frozen code-capable base + frozen LoRA experts"]
        G --> S2["learned boundary-conditioned gate (latent mixing)"]
    end
    subgraph NS["north star - heterogeneous composed model"]
        H["genuinely separate frozen experts"]
        H --> H1["learned cross-attention bridges (CALM/BTX)"]
        H --> H2["sparse top-k selection + paged experts"]
    end
    V0 -. "gate, boundary engine, loop, substrate all carry over;<br/>only the composition substrate changes" .-> NS
```

The fleet (MacBook M4 Pro 48 GB, RTX 3080 mobile, GTX 1080, Jetson Orin Nano) and any native-ternary serving (Bonsai / BitNet) remain deferred behind the north star - acknowledged hardware limits keep v0 on the one card.

---

## 5. Schema (SurrealDB) - summary

Full DDL in [`crates/antumbra-store/src/schema.rs`](../crates/antumbra-store/src/schema.rs). In v0 an `expert` row describes a **frozen LoRA adapter over the shared base** (`base_model` = the shared base, `artifact_uri` = adapter path). Patterns reuse a **prior memory engine** (HNSW recall, `evaluation_run` + `regression_fingerprint`) and the local **data-plane-builder-graph** (`a separate checkout`: schema-as-code, drift detection, migrations, tenant perms).

```mermaid
erDiagram
    EXPERT ||--o{ SHADOW : "explored-by"
    SHADOW |o--|| EXPERT : "graduates-into"
    EXPERT ||--o{ EVALUATION_RUN : "measured-by"
    ORCHESTRATION_RUN ||--o{ REWARD_SIGNAL : "scored-by"
    FAILURE_BOUNDARY ||--o{ SHADOW : "evidenced-by"
    EXPERT {
        string name
        string base_model
        string artifact_uri
        array  capability_vec
        float  fitness
    }
    FAILURE_BOUNDARY {
        string behavior
        object scope
        array  governing_features
        array  context_vec
        float  confidence
    }
```

---

## 6. Tech stack (concrete, v0)

| Layer       | Choice                                                                                                                         |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Language    | **Rust** (single plane)                                                                                                        |
| Substrate   | **SurrealDB ≥ 3.0** via `surql-rs` (`oneiriq-surql` ≥ 0.28)                                                                    |
| Inference   | **`candle`**, the trainer's own model code: one resident base, each request's adapter hot-swapped onto it (S-LoRA-style)       |
| Training    | **`candle`** - LoRA adapters **and** the gate, over a bf16 base or an opt-in 4-bit `Q4_K` one; `burn` fallback                 |
| Base model  | open, **code-capable** (Qwen-Coder-class or a code-tuned OLMo 3); shared by all adapters                                       |
| Embeddings  | 384-d (all-MiniLM-L6-v2, candle BERT, CPU); capability vectors are the centroid of solved-task embeddings (evaluated behavior) |
| Async / CLI | `tokio`; `ratatui` (terminal-native ergonomics)                                                                                |

---

## 7. Repo structure (greenfield)

```
antumbra/
  Cargo.toml
  crates/
    antumbra-core/         # domain types: Expert(adapter), Shadow, FailureBoundary, Generation
    antumbra-store/        # surql-rs data layer (schema/repositories)
    antumbra-embed/        # the MCP runtime surface: HTTP embedder (OpenAI-compatible /embeddings) behind the Embedder port
    antumbra-copal/        # the copal document-of-record archive client (upload-first, fail-closed), shared by mcp + cli
    antumbra-http/         # the agent + POST /mcp/call client the CLI and the console share: one set of refusals
    antumbra-ingest/       # knowledge-document ingest, the one path the MCP tool, the CLI, and the GitHub integration share
    antumbra-github/       # the GitHub App integration: webhook signatures, event shapes, pure re-anchor / orphan / PR-memory handlers, the App API client
    antumbra-gate/         # the boundary-conditioned gate: adapter gate (+ north-star bridge client)
    antumbra-boundary/     # the counterfactual boundary: scope engine (antumbra)
    antumbra-loop/         # the durable generational loop
    antumbra-critic/       # the critic for credit assignment: verifiers + optional flagship-as-critic
    antumbra-train/        # shadow plasticity: candle QLoRA + gate training; consolidation (Penumbra memory store)
    antumbra-serve/        # embedder (candle BERT) + multi-adapter serving seam
    antumbra-cli/          # operator CLI
    antumbra-mcp/          # the MCP runtime surface: MCP server (memory + graph + compartments + route)
    antumbra-sync/         # last-write-wins penumbra replication (local <-> remote)
    antumbra-tui/          # operator console library, run as `antumbra tui` over the server: route-ask, event stream, drill-downs, actions
    antumbra-auth/         # the JWT token contract (HS256/RS256 verification, hook-token minting)
    antumbra-rerank/       # cross-encoder /rerank client behind the Reranker port
    antumbra-bench/        # retrieval-quality harness (recall@k / MRR over embedder configs)
    antumbra-control/      # hosted onboarding flow (invites, magic links, tenant provisioning)
    antumbra-control-server/ # its HTTP surface; a separate cargo workspace (its `contract` feature is the one private dependency)
  corpora/               # verifiable corpora - selected repos for the coding domain
  experiments/           # experiment probes
```

The Penumbra memory store, engine-enforced multi-tenancy, and compartments live in `antumbra-core` (domain) + `antumbra-store` (the `memory`/`memory_edge`/`compartment`/`grant`/`principal` tables, record-access auth, and the engine-enforced ACL); `antumbra-train` carries the consolidation gate + replay; the `antumbra-mcp` server is the agent-facing runtime surface.

### v0 implementation status (2026-06-05)

All **twenty-three crates** exist and compile (twenty-two workspace members plus the separately built control server, as of 0.5.0); the workspace is green (`cargo test`, clippy clean) on your **surql-rs** (`oneiriq-surql`, the local `release/0.28.0` checkout, builder-only, with no hand-written SurrealQL) on the SurrealDB 3.x driver. Since the early snapshots: the trainer is GPU-validated (MT-3, pass-rate to 1.0), the real candle BERT embedder + relative-coverage gate are wired, the Penumbra memory store landed with engine-enforced tenant/compartment isolation, and the agent-facing MCP runtime surface is up.

| Crate                                                                          | State                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| core, store, critic, gate, boundary, loop                                      | **implemented + tested** - the generational loop persists its full lineage and resumes across restarts (proven on `surrealkv://`); the store adds the Penumbra (memory + graph + compartments) under an engine-enforced, record-access ACL (`$auth.tenant`/`$auth.user`), with `penumbra::propose_compartments` clustering.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| train (shadow plasticity, the candle QLoRA trainer, the Penumbra memory store) | **implemented + GPU-validated** - RAFT/GRPO LoRA fine-tuning (candle Qwen2.5-Coder + LoRA `CausalLm`), capture/teach intake, consolidation (gate + replay), memory-import. On the 3090 Ti (CUDA 13.3): RAFT graduated an expert, and memory consolidation internalized a verifier-gated expert (`deno install`) at 1.00. Behind `models`; see `docs/running-the-trainer.md`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| serve (hardware-adaptive serving)                                              | **implemented + GPU-validated** - `CandleServe` (single pinned adapter) and `MultiAdapterServe` (resident base, S-LoRA hot-swap per routed expert); both served a trained adapter on the 3090 Ti (CUDA 13.3).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| mcp (the MCP runtime surface)                                                  | **implemented + tested** - 44 tools over the Penumbra + population (memory, tags (`memory_tags`, `tag_memory`), graph, documents, relics (`publish_relic`, `list_relics`, `get_relic`, `set_relic_visibility`), compartments incl. `propose_compartments`, handoffs, devices (`register_device`, `devices`), behaviors (`record_behavior`, `list_behaviors`, `accept_behavior`, `retire_behavior`, `behavior_candidates`), the dependency graph's `record_dependency`, `blast_radius` and `list_dependencies`, `route`, `answer`); the antumbra can auto-organize the inbox (`--auto-propose`); stdio (single identity) and networked JWT multi-tenant HTTP (per-request `$auth`, isolation proven on embedded).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| cli                                                                            | `migrate · schema · experts · status · loop · route · seed · ask · serve · train · teach · evolve · populate · memory-import · ingest · git-facts · metabolize · remember · consolidate · propose-compartments · retire · revive · scope · gate-train · compose`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| embed (the MCP runtime surface)                                                | **implemented + tested** - the OpenAI-compatible `HttpEmbedder` (behind the `Embedder` port, dimension-enforced) shared by the MCP server and the TUI, so route/ask/recall embed with the same model the population was built with.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| tui (the boundary-conditioned gate, the operator console)                      | **interactive operator console** (ratatui + tachyonfx), run as `antumbra tui`, over the live population/gate as the server sends it (`/console/snapshot`, with the hooks' token; the substrate's pages and the actions need an operator's token): route-ask through the server's gate, a live event stream of what changed between reads, drill-down inspection, a tabbed multi-page shell (population · memory · loop · evals), switchable layouts (focused / dashboard / graph / sortable table), a KPI metric strip, time-series charts and a reward-landscape heatmap, multi-monitor high-refresh pacing, fuzzy filter/command palette, switchable themes, and operator actions (prune/graduate shadow · freeze/thaw expert · delete boundary · graceful-stop the loop) behind a confirm, plus drill-downs (route-ask, evaluation regression, gate/router inspector). Capability-tiered rendering (`--render`; raster sixel/kitty behind a `raster` feature) keeps the Braille/Canvas path universal. A headless `snapshot` mode emits a text grid (e2e) + a PNG screenshot. |

Not yet built: the learned latent gate (v0 is the heuristic coverage gate); `SCHEMAFULL` + the surql-rs migration-history runner. The table above is a snapshot: the commands the CLI has now, and what each release added since, are in the [README](../README.md#the-cli) and the [changelog](../CHANGELOG.md).

---

## 8. Decision map

| Decision                                | v0 role                             |
| --------------------------------------- | ----------------------------------- |
| Population of frozen experts (adapters) | core                                |
| Shadow plasticity (DIY candle QLoRA)    | core                                |
| Critic / verifiable rewards             | core                                |
| Counterfactual boundary                 | **antumbra, first-class**           |
| Router to an in-model gate              | core                                |
| Hardware-adaptive serving               | **scoped to 1 GPU; fleet deferred** |
| SurrealDB substrate                     | core                                |
| Durable generational loop               | core                                |
| Heterogeneous composed model            | **north star (deferred)**           |
