//! The Antumbra MCP tool surface over the Penumbra memory store.
//!
//! Every tool operates on a single bound tenant (the workspace this server was
//! started for); the Store session is signed in as that tenant, so reads are
//! engine-enforced: the server cannot serve another tenant's memory even if a
//! tool's filter were wrong. This mirrors the `ai_memory` MCP surface: store,
//! recall (semantic), reinforce, forget, list.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::Utc;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::schemars;
use rmcp::{tool, tool_handler, tool_router, ErrorData, ServerHandler};
use serde::{Deserialize, Serialize};
use tracing::Instrument as _;

use antumbra_core::ports::{ActRequest, Embedder};
use antumbra_core::{
    demote_out_of_scope, orphan_of, scope_from_str, scope_of_evidence, GitContext, GitProvenance,
    Scope,
};
use antumbra_core::{
    Capability, ClusterConfig, Compartment, CompartmentId, DocumentChunk, EdgeType, ExpertId,
    Grant, Memory, MemoryEdge, MemoryId, MemoryNetwork, Origin, TenantId, UserId,
};
use antumbra_store::repo::{boundary, compartment, document, edge, expert, lifecycle, memory};
use antumbra_store::Store;

/// The tools a limited token may call, as the HTTP layer hands them to the call.
#[derive(Debug, Clone)]
pub struct Limited(pub(crate) crate::profile::ToolProfile);

/// One (tenant, user) MCP session over its Penumbra. `#[tool_handler]` resolves
/// the tools via `Self::tool_router()` (every router, joined in `engine.rs`),
/// so no router field is stored.
#[derive(Clone)]
pub struct McpServer {
    store: Store,
    embedder: Arc<dyn Embedder>,
    tenant: TenantId,
    /// The user this session acts as (compartment owner / grantor).
    user: UserId,
    /// The machine this server runs on. It stands in for the caller's machine
    /// only when a call does not name one (`device`); on a hosted server it is
    /// the hub's name, which says nothing about the device a session runs on.
    host: String,
    /// The machine the current call came from, as its client named it
    /// (`X-Antumbra-Host`, #193): what that call writes is stamped as written
    /// from there. Set on a per-call copy ([`McpServer::called_from`]), never on
    /// the server cached per identity, because two machines can share an
    /// identity and its token. `None` = the call named no machine.
    device: Option<String>,
    /// The coding agent the current call came through (`claude`, `codex`,
    /// ...), as [`antumbra_core::agent::normalize`] names it: what the call
    /// writes is stamped as written through it. Set on a per-call copy
    /// ([`McpServer::called_through`]), as `device` is. `None` = the call
    /// named no agent.
    agent: Option<String>,
    /// The compartment new memories land in when none is named (the session's
    /// fresh space; engine-isolated to this user until shared).
    default_compartment: CompartmentId,
    /// When set, the antumbra auto-organizes the inbox once it grows past the
    /// threshold (the autonomous propose trigger). `None` = on-demand only.
    auto_propose: Option<AutoProposeConfig>,
    /// The serving engine the `answer` tool drives (route → serve through the
    /// expert's adapter). `None` = serving not configured (route-only surface).
    serve: Option<Arc<dyn antumbra_core::ports::Serve>>,
    /// The server an expert placed on another machine has its adapter pulled
    /// from, when `answer` routes to one. `None` = such an expert is not
    /// served here.
    source: Option<Arc<pull::ExpertSource>>,
    /// Where this session registers its peer on initialize, so live propagation
    /// can push shared-memory changes to it. `None` = no live delivery
    /// (stdio, route-only, or tests).
    registry: Option<crate::notify::PeerRegistry>,
    /// Optional cross-encoder precision stage applied after hybrid recall:
    /// re-scores the wide RRF candidate pool over (query, content) and reorders.
    /// `None` = RRF order is returned as-is (rerank endpoint not configured).
    reranker: Option<Arc<dyn antumbra_core::ports::Reranker>>,
    /// Bounded per-server cache of rerank orders, keyed by (query, candidate-id
    /// set), so a repeated recall of the same pool skips the endpoint round-trip.
    reranker_cache: Arc<tokio::sync::Mutex<RerankCache>>,
    /// The copal document-of-record archive: when set, `ingest_document`
    /// uploads the ORIGINAL content to copal FIRST (failing the ingest if
    /// copal is unreachable) and stamps every stored chunk with the file id +
    /// digest. `None` = no archive; ingest behaves exactly as before.
    copal: Option<Arc<antumbra_copal::CopalArchive>>,
    /// Which tools this session advertises and serves (`--tools`). `None` =
    /// every tool. Enforced at `tools/list`, at JSON-RPC `tools/call`, and at
    /// the REST shim, so a tool outside the profile is neither seen nor run.
    profile: Option<Arc<crate::profile::ToolProfile>>,
    /// Keeps this server's record session signed in past the store's session
    /// duration (see `session`); checked at every tool call. `None` where the
    /// transport signs in per request (the embedded networked surface).
    session: Option<Arc<crate::session::SessionKeeper>>,
    /// The lock a tool call takes when `store` is a connection shared with
    /// other identities (the embedded networked surface): the call signs the
    /// connection in as this session's identity under it and holds it until
    /// the tool returns, so no other identity's signin lands in between
    /// ([`McpServer::bound`]). `None` where the session has a connection of
    /// its own, which stays signed in as it.
    shared_bind: Option<Arc<tokio::sync::Mutex<()>>>,
    /// Whether this call came with a limited token, whose tools the profile
    /// then is, without the exemption a hook's report has from it.
    limited: bool,
    /// Whether the user is a guest, whoever's token this is: the workspace's
    /// shared pool is not theirs to read or write.
    guest: bool,
    /// The typed decider that answers "does this memory answer this query" as a
    /// calibrated probability, which is what lets recall say
    /// nothing rather than return the best of a bad lot. `None` = no floor runs
    /// and every recalled row is returned, which is the behavior before this
    /// existed and the behavior a deployment without a head keeps.
    decider: Option<Arc<dyn antumbra_core::ports::TypedDecider>>,
    /// The system's hand on memories: the knobs read, what each session was
    /// shown, the turns judged. One per process where the HTTP surface shares
    /// it ([`McpServer::with_steward`]); a server of its own otherwise.
    steward: Arc<Steward>,
    /// When each machine's device row was last moved by a call
    /// ([`McpServer::note_seen`]), by machine name. Shared by every copy of
    /// an identity's server, so the calls of one identity are throttled as one.
    seen: Arc<std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>>,
}

/// The least time between two writes of one machine's last-seen.
pub(crate) const SEEN_EVERY: std::time::Duration = std::time::Duration::from_secs(300);

/// The cross-encoder candidate pool: rerank re-scores a wide RRF pool, then
/// truncates to the caller's k. ~100 candidates is the precision/latency knee for
/// a cross-encoder (one batched POST).
const RERANK_POOL_MAX: usize = 100;

/// The probability a memory must reach to be counted as answering the query.
/// A default the caller may move with `floor`, never the only option, because
/// "the best of a bad lot" is occasionally what is wanted.
///
/// Half was the neutral starting point while no decider existed and the floor was
/// inert: it is where a calibrated probability says "more likely than not".
/// **Now that a calibrated decider ships, the measurement decides instead**, and
/// it says half is the wrong side of a flat curve.
///
/// Measured on 400 held-out pairs through the shipped calibration
/// (`antumbra_core::platt`, `calibrating_the_reranker`):
///
/// | floor | precision | recall | F1 | genuine answers dropped |
/// |---|---|---|---|---|
/// | 0.30 | 0.732 | 0.875 | 0.797 | 12.5% |
/// | 0.40 | 0.782 | 0.825 | 0.803 | 17.5% |
/// | 0.50 | 0.820 | 0.775 | 0.797 | 22.5% |
/// | 0.60 | 0.874 | 0.730 | 0.796 | 27.0% |
///
/// F1 is FLAT across that range, so the choice buys nothing in overall quality
/// and is purely about which error to prefer. For a memory this is not
/// symmetric: a relevant memory held back is invisible to the caller and cannot
/// be recovered, while a weak one that surfaces is visible and discardable. So
/// the default errs toward recall, taking ten points of it for no F1.
///
/// It stays a default the caller may move with `floor`, in both directions.
const DEFAULT_RELEVANCE_FLOOR: f32 = 0.30;

/// Build the cache key for a rerank over `query` + `candidates`. The candidate
/// ids are sorted so the key is independent of the pool's internal order (the
/// same recall set always hits the same entry); ids cannot contain a newline, so
/// `\n` is an unambiguous separator.
fn rerank_cache_key(query: &str, candidates: &[(String, String)]) -> String {
    let mut ids: Vec<&str> = candidates.iter().map(|(id, _)| id.as_str()).collect();
    ids.sort_unstable();
    let mut key =
        String::with_capacity(query.len() + 1 + ids.iter().map(|s| s.len() + 1).sum::<usize>());
    key.push_str(query);
    key.push('\n');
    for id in ids {
        key.push_str(id);
        key.push('\n');
    }
    key
}

/// Reorder `hits` to follow the reranker's id `order` and take the top `k`. Ids
/// in `order` not present in `hits` are skipped; any hit whose id is missing from
/// `order` is dropped (the reranker contract returns a full permutation, so this
/// only guards a misbehaving reranker — and `take(k)` bounds the result either
/// way).
fn reorder_by_ids<T>(
    hits: Vec<T>,
    order: &[String],
    id_of: impl Fn(&T) -> String,
    k: usize,
) -> Vec<T> {
    let mut by_id: std::collections::HashMap<String, T> =
        hits.into_iter().map(|h| (id_of(&h), h)).collect();
    order
        .iter()
        .filter_map(|id| by_id.remove(id))
        .take(k)
        .collect()
}

/// Tuning for the autonomous propose trigger.
#[derive(Clone)]
struct AutoProposeConfig {
    /// Inbox size at/above which a proposal pass fires after a write.
    threshold: usize,
    min_size: usize,
    similarity_threshold: f32,
}

fn err(e: impl std::fmt::Display) -> ErrorData {
    ErrorData::internal_error(e.to_string(), None)
}

fn parse_network(s: &str) -> MemoryNetwork {
    match s.trim().to_lowercase().as_str() {
        "bank" => MemoryNetwork::Bank,
        "opinion" => MemoryNetwork::Opinion,
        _ => MemoryNetwork::World,
    }
}

/// A process-unique, monotonic id with a table prefix: a nanosecond timestamp
/// plus a single process-global counter, so two sessions (even different
/// tenants) minting their first id in the same nanosecond never collide; no
/// extra deps.
/// A caller-supplied anchor, validated: a repo slug without `@` (host/org/name),
/// a 7-40 hex digit commit, a branch without `:`.
fn anchor_from(prov: ProvenanceParams) -> Result<GitProvenance, ErrorData> {
    let anchor = GitProvenance {
        repo: prov.repo,
        commit: prov.commit,
        branch: prov.branch,
        path: prov.path,
    };
    if !anchor.is_valid() {
        return Err(ErrorData::invalid_params(
            "provenance must have a repo slug without '@' (host/org/name), a 7-40 hex digit \
             commit, and a branch without ':'"
                .to_string(),
            None,
        ));
    }
    Ok(anchor)
}

fn next_id(prefix: &str) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}:{t:x}-{n:x}")
}

fn default_network() -> String {
    "world".into()
}

fn parse_edge_type(s: &str) -> EdgeType {
    match s.trim().to_lowercase().as_str() {
        "supersedes" => EdgeType::Supersedes,
        "contradicts" => EdgeType::Contradicts,
        "follows" => EdgeType::Follows,
        "caused" => EdgeType::Caused,
        _ => EdgeType::References,
    }
}

fn default_edge_type() -> String {
    "references".into()
}

fn parse_capability(s: &str) -> Capability {
    match s.trim().to_lowercase().as_str() {
        "link" => Capability::Link,
        _ => Capability::Reference,
    }
}

fn default_capability() -> String {
    "reference".into()
}

mod answer;
mod behavior;
mod bring;
mod candidates;
mod compartments;
mod depgraph;
mod device;
mod documents;
mod engine;
mod handoff;
pub(crate) mod heavy;
mod listing;
mod member_profile;
mod params;
mod provenance;
pub(crate) mod pull;
mod relics;
mod rerank_cache;
mod steward;
mod tags;
pub(crate) use self::device::machine_name;
use self::params::*;
pub(crate) use self::relics::read_relic;
pub(crate) use self::steward::Steward;
use rerank_cache::RerankCache;

#[tool_router(router = memory_router)]
impl McpServer {
    /// Store a memory in this tenant's Penumbra.
    #[tool(
        description = "Store a memory (content + network) in your workspace's memory. Returns the new memory id."
    )]
    async fn store_memory(
        &self,
        Parameters(p): Parameters<StoreParams>,
    ) -> Result<Json<StoredOut>, ErrorData> {
        let embedding = self.embedder.embed(&p.content).await.map_err(err)?;
        let id = next_id("memory");
        let compartment = p
            .compartment
            .map(CompartmentId::new)
            .unwrap_or_else(|| self.default_compartment.clone());
        let mut m = Memory::new(
            id.clone(),
            self.tenant.clone(),
            parse_network(&p.network),
            p.content,
            p.confidence.unwrap_or(0.6),
            Utc::now(),
        )
        .with_embedding(embedding)
        .in_compartment(compartment)
        .by(self.user.clone(), self.device())
        .through(self.agent());
        let mut evidence = p.evidence.unwrap_or_default();
        if let Some(prov) = p.provenance {
            evidence.push(anchor_from(prov)?.to_evidence());
        }
        if !evidence.is_empty() {
            m = m.with_evidence(evidence);
        }
        if p.volatile.unwrap_or(false) {
            m = m.volatile(true);
        }
        // What the writer said it is about, less what it is tagged anyway.
        let given = antumbra_core::tags::for_new(&m, p.tags.as_deref().unwrap_or_default());
        m = m.with_tags(given);
        memory::upsert(&self.store, &m).await.map_err(err)?;
        // The compartment write-ACL silently drops a write into a compartment the
        // caller may not write to (an UPSERT under a record session succeeds but
        // persists nothing). Verify the row landed, so the caller gets a real
        // error instead of a phantom id.
        if memory::get(&self.store, &self.tenant, &MemoryId::new(id.clone()))
            .await
            .map_err(err)?
            .is_none()
        {
            return Err(ErrorData::invalid_params(
                format!(
                    "could not store the memory into compartment '{}': it is not one you can \
                     write to (create it with create_compartment first, or omit it for your default)",
                    m.compartment.as_ref().map(|c| c.as_str()).unwrap_or("(default)")
                ),
                None,
            ));
        }
        // The system links it to what it comes close to, and counts a
        // restatement of what is already known as that memory recurring.
        let policy = self.policy().await;
        let linked = self.link_new(&m, &policy).await;
        // The autonomous propose trigger (a no-op when disabled or below its
        // threshold): the antumbra organizes the inbox once it grows.
        let auto_proposed = self.maybe_auto_propose().await.map_err(err)?;
        Ok(Json(StoredOut {
            id,
            auto_proposed,
            linked,
            tags: antumbra_core::tags::names(&m),
        }))
    }

    /// How many candidates to pull from hybrid recall before reranking: a wide
    /// pool when the cross-encoder is configured (so it has room to reorder) or
    /// the caller narrowed the answer (by scope, or to one machine), else just
    /// the caller's `k`.
    fn recall_pool(&self, k: usize, wide: bool) -> usize {
        if self.reranker.is_some() || wide {
            k.max(1).saturating_mul(10).clamp(20, RERANK_POOL_MAX)
        } else {
            k
        }
    }

    /// Apply the optional cross-encoder precision stage to a wide candidate pool
    /// and truncate to `k`. Best-effort: with no reranker (or a trivial pool, or
    /// any reranker error) the input order is preserved. `id_of`/`text_of` adapt
    /// the row type to the `(id, content)` the reranker scores.
    async fn rerank_to_k<T>(
        &self,
        query: &str,
        hits: Vec<T>,
        k: usize,
        id_of: impl Fn(&T) -> String,
        text_of: impl Fn(&T) -> String,
    ) -> Vec<T> {
        let Some(reranker) = self.reranker.as_ref() else {
            return hits.into_iter().take(k).collect();
        };
        // Nothing to reorder (or no query): skip the round-trip.
        if hits.len() <= 1 || query.trim().is_empty() {
            return hits.into_iter().take(k).collect();
        }

        let candidates: Vec<(String, String)> =
            hits.iter().map(|h| (id_of(h), text_of(h))).collect();
        let cache_key = rerank_cache_key(query, &candidates);

        // Cache hit: reuse the previously-computed order.
        if let Some(order) = self.reranker_cache.lock().await.get(&cache_key) {
            return reorder_by_ids(hits, &order, &id_of, k);
        }

        match reranker.rerank(query, &candidates).await {
            Ok(order) => {
                self.reranker_cache
                    .lock()
                    .await
                    .put(cache_key, order.clone());
                reorder_by_ids(hits, &order, &id_of, k)
            }
            Err(e) => {
                // Degrade to the pre-rerank (RRF) order — a reranker fault must
                // never turn a successful recall into a failure.
                eprintln!("antumbra-mcp: rerank failed, using RRF order: {e}");
                hits.into_iter().take(k).collect()
            }
        }
    }

    /// Semantic recall over this tenant's Penumbra.
    #[tool(
        description = "Recall the memories most relevant to a query from your workspace's memory (semantic search)."
    )]
    async fn recall_memories(
        &self,
        Parameters(p): Parameters<RecallParams>,
    ) -> Result<Json<MemoriesOut>, ErrorData> {
        let net = p.network.as_deref().map(parse_network);
        let k = p.top_k.unwrap_or(5) as usize;
        // Hybrid recall: dense (HNSW) + sparse (BM25 full-text) fused by RRF, so
        // exact tokens the embedding drops still surface. Pull a wide pool when a
        // reranker is configured, then re-score + truncate to k.
        //
        // Also pull a wide pool when the caller named a repo or branch, because
        // scope is applied by DEMOTING out-of-scope hits (below) and a demotion
        // can only reorder what already survived into the top k. With pool == k
        // the scoping is cosmetic: a session-start bootstrap in the antumbra repo
        // recalled twelve memories, none of them about antumbra and every one
        // tagged `[unknown]`, while eight provenance-anchored ones existed and
        // never reached the pool. Retrieval has to give them a chance to compete
        // before the ordering can prefer them.
        let scoped = p.repo.is_some() || p.branch.is_some();
        // One machine's memories are filtered out of the pool, so the pool is
        // drawn wide for the same reason scoping draws it wide: what the filter
        // drops would otherwise leave fewer than k.
        let host = listing::host_filter(p.host.as_deref());
        // Tags filter the pool the same way, and for the same reason.
        let wanted = antumbra_core::tags::wanted(p.tags.as_deref().unwrap_or_default());
        let wide = scoped || host.is_some() || !wanted.is_empty();
        // A prompt that asks for more than one thing is retrieved for each part
        // as well as for the whole, since its blended embedding can land near
        // none of the memories each part is about. The reranker and the floor
        // still read the whole prompt.
        //
        // Each stage from here runs in a span of its own under the tool call's
        // (`telemetry::recall_stage`), so a slow recall says where its time
        // went: embedding, the store's legs, the reranker or the floor.
        let parts = antumbra_core::query::parts(&p.query);
        let embedded = 1 + parts.len();
        let queries = async {
            let mut queries = vec![(
                p.query.clone(),
                self.embedder.embed(&p.query).await.map_err(err)?,
            )];
            for part in parts {
                let vector = self.embedder.embed(&part).await.map_err(err)?;
                queries.push((part, vector));
            }
            Ok::<_, ErrorData>(queries)
        }
        .instrument(crate::telemetry::recall_stage("recall embed", embedded))
        .await?;
        let q = queries[0].1.clone();
        // The dense leg ranks by raw cosine, not calibrated against probes
        // (`antumbra_core::calibrate`). Measured on 2026-10-04 over 2,000 of the
        // user's memories with the chunk index, calibrating cost recall@10 on
        // the dense leg from 0.882 to 0.411 for 399 questions and recall@30
        // from 0.820 to 0.605 for 400 fragments: it inflates the short pieces.
        // The stubs it was built to demote are 25 of this store's 6,422
        // memories.
        let pool = self.recall_pool(k, wide);
        let hits = memory::recall_hybrid_many(&self.store, &self.tenant, &queries, pool, net, &[])
            .instrument(crate::telemetry::recall_stage("recall retrieve", pool))
            .await
            .map_err(err)?;
        // Before the reranker, which then reads only what can be returned.
        let hits: Vec<Memory> = match &host {
            Some(h) => hits
                .into_iter()
                .filter(|m| listing::written_from(m, h))
                .collect(),
            None => hits,
        };
        let hits: Vec<Memory> = if wanted.is_empty() {
            hits
        } else {
            hits.into_iter()
                .filter(|m| listing::tagged(m, &wanted))
                .collect()
        };
        // Truncate to k only once scope has had its say: when scoping is on, the
        // wide pool is carried through the rerank so `demote_out_of_scope` can
        // still promote an in-scope memory that dense+BM25 ranked low -- otherwise
        // the widening above buys nothing.
        let keep = if scoped {
            self.recall_pool(k, scoped)
        } else {
            k
        };
        let candidates = hits.len();
        let hits = self
            .rerank_to_k(
                &p.query,
                hits,
                keep,
                |m| m.id.as_str().to_string(),
                |m| m.content.clone(),
            )
            .instrument(crate::telemetry::recall_stage("recall rerank", candidates))
            .await;
        // Strength moves the relevance order as far as the workspace's knobs
        // let it, before scope demotion, which keeps the order within each
        // scope, so a strong memory rises among its peers and never past an
        // in-scope one.
        let policy = self.policy().await;
        let (hits, strengths) = self.by_strength(hits, &policy).await;
        // Scope each hit against where the caller is (repo + branch): a memory
        // learned on another branch or in another repo is demoted below the
        // in-scope ones, never hidden. The hook that boots a session goes
        // further with git in hand (is the commit on HEAD, does the branch
        // still exist); the server only knows what the caller told it.
        // Say how close each one is while the hit is still in hand. Recall
        // returns `top_k` whether or not anything was relevant, and the order
        // alone cannot tell a near match from the best of a bad lot; the cosine
        // can. Attached here rather than afterwards because the demotion below
        // reorders the views, and a similarity paired with the wrong memory
        // would be worse than none.
        let with_similarity = |m: &Memory, mut view: MemoryView| {
            view.similarity = m
                .embedding
                .as_deref()
                .map(|e| antumbra_core::cosine_similarity(&q, e));
            view.strength = strengths.get(m.id.as_str()).copied();
            view
        };
        let memories: Vec<MemoryView> = if p.repo.is_some() || p.branch.is_some() {
            let ctx = GitContext {
                repo: p.repo,
                branch: p.branch,
            };
            let views: Vec<MemoryView> = hits
                .iter()
                .map(|m| with_similarity(m, MemoryView::scoped(m, &ctx)))
                .collect();
            // Scope first, THEN truncate: this is the line that decides whether a
            // repo-anchored memory reaches the caller at all.
            demote_out_of_scope(views, |v| {
                v.scope.as_deref().map_or(Scope::Unknown, scope_from_str)
            })
            .into_iter()
            .take(k)
            .collect()
        } else {
            hits.iter()
                .map(|m| with_similarity(m, MemoryView::from(m)))
                .collect()
        };

        // The relevance floor, judged by the typed relevance head. Asked as one
        // batch because the questions share a state: the query is encoded once
        // whatever the candidate count.
        let had_rows = !memories.is_empty();
        let memories = match &self.decider {
            Some(decider) => {
                let floor = p.floor.unwrap_or(DEFAULT_RELEVANCE_FLOOR).clamp(0.0, 1.0);
                let candidates = memories.len();
                self.above_floor(decider.as_ref(), &p.query, memories, floor)
                    .instrument(crate::telemetry::recall_stage("recall floor", candidates))
                    .await
            }
            None => memories,
        };
        // Bound the prose unless the caller asked for all of it,
        // once the floor has judged the whole memory, as the reranker read it:
        // judged on the bounded prefix, a long memory whose answer sits past the
        // cut was dropped though it ranked first, which on the user's own
        // memories was more than a third of the right answers.
        let full = p.full.unwrap_or(false);
        let memories: Vec<MemoryView> = memories
            .into_iter()
            .map(|v| v.bounded(full, params::RECALL_CONTENT_CHARS))
            .collect();
        let shown: Vec<MemoryId> = memories.iter().map(|v| MemoryId::new(&v.id)).collect();
        self.record_shown(&shown, p.session.as_deref(), &policy)
            .await;
        Ok(Json(MemoriesOut {
            // Only claim the floor emptied the result when it had something to
            // empty. A store with no matching rows at all is a different answer,
            // and saying "nothing cleared the floor" about it would be a lie the
            // caller cannot check.
            nothing_cleared_the_floor: had_rows && memories.is_empty(),
            memories,
            more: false,
        }))
    }

    /// Keep the memories a typed decider judges relevant to `query`.
    ///
    /// A decider that fails takes nothing with it: the rows are returned
    /// unfiltered and the failure is said on stderr, because a floor that cannot
    /// be computed must not be enforced. That is the same posture the rerank
    /// stage takes, and every typed head is held to it: a head that fails to
    /// load degrades to the path it replaced rather than to nothing.
    async fn above_floor(
        &self,
        decider: &dyn antumbra_core::ports::TypedDecider,
        query: &str,
        memories: Vec<MemoryView>,
        floor: f32,
    ) -> Vec<MemoryView> {
        use antumbra_core::ports::{Answer, Question};
        if memories.is_empty() {
            return memories;
        }
        // One question per candidate, in order, against a state that names both
        // sides of the judgment.
        let questions = vec![Question::Noul; memories.len()];
        let state = antumbra_core::ports::RelevanceState {
            query: query.to_string(),
            memories: memories.iter().map(|m| m.content.clone()).collect(),
        }
        .encode();
        match decider.decide(&state, &questions).await {
            Ok(answers) if answers.len() == memories.len() => memories
                .into_iter()
                .zip(answers)
                .filter(|(_, a)| match a {
                    Answer::Noul { probability } => *probability >= floor,
                    // A decider that answers the wrong variant is misbehaving,
                    // not judging; keep the row rather than silently dropping it.
                    _ => true,
                })
                .map(|(m, _)| m)
                .collect(),
            Ok(answers) => {
                eprintln!(
                    "antumbra-mcp: decider returned {} answers for {} memories, floor not applied",
                    answers.len(),
                    memories.len()
                );
                memories
            }
            Err(e) => {
                eprintln!("antumbra-mcp: relevance floor unavailable, returning unfiltered: {e}");
                memories
            }
        }
    }

    /// Ingest a knowledge document: chunk, embed, and store it for recall. A
    /// document is reference material the agent was *given*, kept distinct from
    /// the episodic memory it *earned* so neither drowns the other.
    #[tool(
        description = "Ingest a knowledge document into your workspace: it is split into overlapping chunks, each embedded for semantic recall (kept distinct from episodic memory). Returns the title and the number of chunks stored. A document is at most 512 KiB; split a larger one, or ingest the part that matters."
    )]
    async fn ingest_document(
        &self,
        Parameters(p): Parameters<IngestDocumentParams>,
    ) -> Result<Json<IngestedOut>, ErrorData> {
        // Before anything is archived or embedded: the cap bounds the
        // embedder's time one call may spend, and a refusal costs none of it.
        if let Some(why) = antumbra_ingest::too_large(&p.content) {
            return Err(ErrorData::invalid_params(why, None));
        }
        let provenance = p.provenance.map(anchor_from).transpose()?;
        let compartment = p
            .compartment
            .filter(|c| !c.trim().is_empty())
            .map(CompartmentId::new);
        // A guest has no shared pool. Its document goes into its own space, as
        // its memories do: under the pool's name, the upload below would put
        // its text in place of the original of a pool document of that title.
        let compartment = match compartment {
            None if self.guest => Some(self.default_compartment.clone()),
            named => named,
        };
        // Ask before anything is archived. The ingest uploads the original first
        // and the engine refuses a chunk it may not write by silently persisting
        // nothing, so a refusal found afterwards would already have left the
        // original in the archive under a compartment its author cannot write to.
        if let Some(compartment) = &compartment {
            let writable =
                compartment::can_write(&self.store, &self.tenant, &self.user, compartment)
                    .await
                    .map_err(err)?;
            if !writable {
                return Err(ErrorData::invalid_params(
                    format!(
                        "cannot ingest into compartment '{}': it is not one you can write to \
                         (create it with create_compartment first, or omit it for the shared pool)",
                        compartment.as_str()
                    ),
                    None,
                ));
            }
        }
        let doc = antumbra_ingest::Document {
            title: p.title.clone(),
            source: p.source,
            content: p.content,
            provenance,
            compartment,
        };
        // One ingest path for every door (`antumbra-ingest`): the original to
        // copal first, fail closed; the title's chunks replaced in place; the
        // anchor folded into every chunk's source.
        let out = antumbra_ingest::ingest_text(
            &self.store,
            self.embedder.as_ref(),
            &self.tenant,
            self.copal.as_deref(),
            &doc,
        )
        .await
        .map_err(|e| err(format!("{e:#}")))?;
        Ok(Json(IngestedOut {
            title: p.title,
            chunks: out.chunks,
        }))
    }

    /// Semantic recall over the ingested knowledge documents.
    #[tool(
        description = "Recall the document chunks most relevant to a query from your ingested knowledge documents (semantic search, separate from episodic memory recall)."
    )]
    async fn recall_documents(
        &self,
        Parameters(p): Parameters<RecallDocumentsParams>,
    ) -> Result<Json<DocumentChunksOut>, ErrorData> {
        let q = self.embedder.embed(&p.query).await.map_err(err)?;
        let k = p.top_k.unwrap_or(5) as usize;
        // Hybrid recall (dense HNSW + sparse BM25, RRF-fused), like memory recall;
        // wide pool + cross-encoder rerank when configured.
        let hits =
            // Documents carry no git scope, so only a reranker widens this pool.
            document::recall_hybrid(
                &self.store,
                &self.tenant,
                &p.query,
                &q,
                self.recall_pool(k, false),
            )
                .await
                .map_err(err)?;
        let hits = self
            .rerank_to_k(
                &p.query,
                hits,
                k,
                |c| c.id.as_str().to_string(),
                |c| c.content.clone(),
            )
            .await;
        Ok(Json(DocumentChunksOut {
            chunks: hits.iter().map(DocumentChunkView::from).collect(),
        }))
    }

    /// The expert population visible to this session (read-only observability for
    /// a dashboard / status view). The expert ACL already scopes the list to
    /// shared experts plus this user's own private ones.
    #[tool(
        description = "List the expert population visible to you (shared experts plus your own private ones), each with its generation, fitness, and status (active experts are routed to; dormant ones are served only when named; archived ones are kept but not served)."
    )]
    async fn population(&self) -> Result<Json<PopulationOut>, ErrorData> {
        let experts = lifecycle::population(&self.store).await.map_err(err)?;
        Ok(Json(PopulationOut {
            experts: experts
                .iter()
                .map(|(e, status)| ExpertView {
                    id: e.id.as_str().to_string(),
                    name: e.name.clone(),
                    generation: e.generation.0,
                    fitness: e.fitness,
                    private: e.owner.as_ref() == Some(&self.user),
                    status: status.as_str().to_string(),
                })
                .collect(),
        }))
    }

    /// At-a-glance counts for this workspace (read-only, ACL-scoped).
    #[tool(
        description = "At-a-glance counts for your workspace: memories, knowledge documents, visible experts, boundaries, and your compartments. Also how this server answers through experts (`serving`: the device, the base's form and the CPU kernels), or null where it cannot and `answer` always escalates."
    )]
    async fn workspace_stats(&self) -> Result<Json<StatsOut>, ErrorData> {
        // Counted by the engine: listing the rows to call `.len()` pulls every
        // embedding over the wire and resets the connection on a real corpus.
        let memories = memory::count(&self.store, &self.tenant)
            .await
            .map_err(err)?;
        let documents = document::summaries(&self.store, &self.tenant)
            .await
            .map_err(err)?
            .len() as u32;
        let experts = expert::list(&self.store).await.map_err(err)?.len() as u32;
        let boundaries = boundary::list(&self.store).await.map_err(err)?.len() as u32;
        let compartments = compartment::list_owned(&self.store, &self.tenant, &self.user)
            .await
            .map_err(err)?
            .len() as u32;
        Ok(Json(StatsOut {
            memories,
            documents,
            experts,
            boundaries,
            compartments,
            serving: self
                .serve
                .as_ref()
                .and_then(|serve| serve.serving())
                .map(ServingView::from),
        }))
    }

    /// Reinforce a memory that proved useful.
    #[tool(
        description = "Reinforce a memory when your own work shows it was right or useful: raises its confidence and restarts its fade. The system already counts the memories your work draws on, so call this for a judgment of your own, not as a chore."
    )]
    async fn reinforce_memory(
        &self,
        Parameters(p): Parameters<IdParams>,
    ) -> Result<Json<ReinforceOut>, ErrorData> {
        let id = MemoryId::new(p.memory_id);
        match memory::reinforce(&self.store, &self.tenant, &id, Utc::now())
            .await
            .map_err(err)?
        {
            Some(m) => {
                self.record_judgment(&id, true).await;
                Ok(Json(ReinforceOut {
                    found: true,
                    reinforcement: m.reinforcement,
                    confidence: m.confidence,
                }))
            }
            None => Ok(Json(ReinforceOut {
                found: false,
                reinforcement: 0,
                confidence: 0.0,
            })),
        }
    }

    /// Penalize a memory whose thesis was falsified (the inverse of reinforce).
    #[tool(
        description = "Penalize a memory when your own work shows it was wrong, stale or misleading (a falsified thesis, e.g. a losing trade): decays its confidence. The inverse of reinforce_memory."
    )]
    async fn penalize_memory(
        &self,
        Parameters(p): Parameters<IdParams>,
    ) -> Result<Json<ReinforceOut>, ErrorData> {
        let id = MemoryId::new(p.memory_id);
        match memory::penalize(&self.store, &self.tenant, &id, Utc::now())
            .await
            .map_err(err)?
        {
            Some(m) => {
                self.record_judgment(&id, false).await;
                Ok(Json(ReinforceOut {
                    found: true,
                    reinforcement: m.reinforcement,
                    confidence: m.confidence,
                }))
            }
            None => Ok(Json(ReinforceOut {
                found: false,
                reinforcement: 0,
                confidence: 0.0,
            })),
        }
    }

    /// Forget (delete) a memory.
    #[tool(description = "Forget (delete) a memory from your workspace's memory.")]
    async fn forget_memory(
        &self,
        Parameters(p): Parameters<IdParams>,
    ) -> Result<Json<ForgetOut>, ErrorData> {
        // Soft-delete (tombstone): hidden from reads here, and the deletion
        // propagates across the fleet and routes to grantees instead
        // of resurfacing from another replica.
        let forgotten = memory::soft_delete(
            &self.store,
            &self.tenant,
            &MemoryId::new(p.memory_id),
            Utc::now(),
        )
        .await
        .map_err(err)?
        .is_some();
        Ok(Json(ForgetOut { forgotten }))
    }

    /// Relate two memories with a typed edge (the Penumbra graph).
    #[tool(
        description = "Relate two memories with a typed edge: references/supersedes/contradicts/follows/caused."
    )]
    async fn relate_memories(
        &self,
        Parameters(p): Parameters<RelateParams>,
    ) -> Result<Json<RelateOut>, ErrorData> {
        // Both ends must be memories this workspace can see: an edge to an id
        // that never existed, or to a forgotten memory, is refused rather than
        // left dangling in the graph.
        for end in [&p.from_id, &p.to_id] {
            let found = memory::get(&self.store, &self.tenant, &MemoryId::new(end.as_str()))
                .await
                .map_err(err)?;
            if found.is_none() {
                return Err(ErrorData::invalid_params(
                    format!("no memory {end} in this workspace: relate two memories that exist"),
                    None,
                ));
            }
        }
        let e = MemoryEdge::new(
            self.tenant.clone(),
            p.from_id,
            p.to_id,
            parse_edge_type(&p.edge_type),
            p.weight.unwrap_or(1.0),
            Utc::now(),
        );
        edge::relate(&self.store, &e).await.map_err(err)?;
        Ok(Json(RelateOut { related: true }))
    }

    /// The memories connected from a memory (optionally one edge type).
    #[tool(
        description = "Get the memories connected from a memory (optionally filtered to one edge type)."
    )]
    async fn get_neighbors(
        &self,
        Parameters(p): Parameters<NeighborsParams>,
    ) -> Result<Json<NeighborsOut>, ErrorData> {
        let et = p.edge_type.as_deref().map(parse_edge_type);
        let from = MemoryId::new(p.memory_id);
        // Only list a memory's edges if the caller can actually see that memory:
        // edge rows are tenant-scoped, so without this a caller who knows another
        // user's private memory id could enumerate its edge structure (types,
        // weights). Target content is already gated below via memory::get.
        if memory::get(&self.store, &self.tenant, &from)
            .await
            .map_err(err)?
            .is_none()
        {
            return Ok(Json(NeighborsOut {
                neighbors: Vec::new(),
            }));
        }
        let edges = edge::neighbors(&self.store, &self.tenant, &from, et)
            .await
            .map_err(err)?;
        let mut neighbors = Vec::new();
        for e in &edges {
            if let Some(m) = memory::get(&self.store, &self.tenant, &e.to_id)
                .await
                .map_err(err)?
            {
                neighbors.push(NeighborView {
                    edge_type: e.edge_type.as_str().to_string(),
                    weight: e.weight,
                    memory: MemoryView::from(&m),
                });
            }
        }
        Ok(Json(NeighborsOut { neighbors }))
    }

    /// Route a task across the shared expert population (the brain). Returns the
    /// covering expert(s) ranked, or escalate when the task is out of
    /// distribution. Pure-arithmetic gate inference (no model load).
    #[tool(
        description = "Route a task across the shared population AND your private experts: which expert(s) cover it, ranked, or escalate if none. Also says, under `standing`, how close the task is to what each of your standing experts was taught and whether one would answer it (pass `repo` for the repository the task is in), and under `taught`, the behaviors of yours nearest the task with whether each was learned."
    )]
    async fn route(
        &self,
        Parameters(p): Parameters<RouteParams>,
    ) -> Result<Json<RouteOut>, ErrorData> {
        let v = self.embedder.embed(&p.task).await.map_err(err)?;
        let (routes, why) = self
            .routed(&v, p.top_k.unwrap_or(3) as usize)
            .await
            .map_err(err)?;
        let standing = self
            .standing_near(&v, p.repo.as_deref())
            .await
            .map_err(err)?;
        let taught = self.taught_near(&v).await.map_err(err)?;
        let covered = !routes.is_empty();
        Ok(Json(RouteOut {
            covered,
            escalate: !covered,
            reason: why.map(str::to_string),
            routes,
            standing,
            taught,
        }))
    }
}

#[cfg(test)]
mod tests;
