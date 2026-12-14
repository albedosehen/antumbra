//! Listing memories: what a workspace holds, without a query.
//!
//! Its own router, joined to the others in `engine.rs`, because `server.rs`
//! is at the size rule.

use super::*;

#[tool_router(router = listing_router, vis = "pub(super)")]
impl McpServer {
    /// List this tenant's memories (optionally one network, or one machine's),
    /// whole or a page at a time.
    #[tool(
        description = "List your workspace's memories, optionally filtered to one network (world/bank/opinion), to those written from one machine (`host`), or to those carrying every one of `tags` (as memory_tags lists them). With `limit`, a page: the most recently updated first, `offset` skipping those already seen, and `more` saying whether another page follows. Without it, every memory in no set order."
    )]
    pub(super) async fn list_memories(
        &self,
        Parameters(p): Parameters<ListParams>,
    ) -> Result<Json<MemoriesOut>, ErrorData> {
        let network = p.network.as_deref().map(parse_network);
        let host = host_filter(p.host.as_deref());
        let wanted = antumbra_core::tags::wanted(p.tags.as_deref().unwrap_or_default());
        if !wanted.is_empty() {
            return self
                .list_tagged(network, host, &wanted, p.limit, p.offset)
                .await;
        }
        let (mems, more) = match p.limit {
            Some(limit) => {
                let limit = limit.clamp(1, MAX_PAGE);
                // One past the page says whether another follows.
                let mut page = memory::recent(
                    &self.store,
                    &self.tenant,
                    network,
                    host.as_deref(),
                    limit + 1,
                    p.offset.unwrap_or(0),
                )
                .await
                .map_err(err)?;
                let more = page.len() > limit as usize;
                page.truncate(limit as usize);
                (page, more)
            }
            None => {
                let all = match network {
                    Some(net) => memory::list_by_network(&self.store, &self.tenant, net).await,
                    None => memory::list(&self.store, &self.tenant).await,
                };
                // Every row is read either way, so the machine is filtered here.
                let all = all.map_err(err)?.into_iter();
                let all: Vec<Memory> = match &host {
                    Some(h) => all.filter(|m| written_from(m, h)).collect(),
                    None => all.collect(),
                };
                (all, false)
            }
        };
        Ok(Json(MemoriesOut {
            memories: mems.iter().map(MemoryView::from).collect(),
            // list_memories has no query, so there is nothing to floor.
            nothing_cleared_the_floor: false,
            more,
        }))
    }
}

impl McpServer {
    /// [`Self::list_memories`] narrowed by tags. Most of a memory's tags are
    /// read off it rather than stored, so the engine cannot filter on them:
    /// every row is read, without its vector, and the page is cut here.
    async fn list_tagged(
        &self,
        network: Option<MemoryNetwork>,
        host: Option<String>,
        wanted: &[String],
        limit: Option<u32>,
        offset: Option<u32>,
    ) -> Result<Json<MemoriesOut>, ErrorData> {
        let mut rows: Vec<Memory> = memory::list_lite(&self.store, &self.tenant)
            .await
            .map_err(err)?
            .into_iter()
            .filter(|m| network.is_none_or(|n| m.network == n))
            .filter(|m| host.as_deref().is_none_or(|h| written_from(m, h)))
            .filter(|m| tagged(m, wanted))
            .collect();
        rows.sort_by_key(|m| std::cmp::Reverse(m.updated_at));
        let (rows, more) = match limit {
            Some(limit) => {
                let (limit, offset) = (
                    limit.clamp(1, MAX_PAGE) as usize,
                    offset.unwrap_or(0) as usize,
                );
                let more = rows.len() > offset.saturating_add(limit);
                (rows.into_iter().skip(offset).take(limit).collect(), more)
            }
            None => (rows, false),
        };
        Ok(Json(MemoriesOut {
            memories: rows.iter().map(MemoryView::from).collect(),
            nothing_cleared_the_floor: false,
            more,
        }))
    }
}

/// Whether `m` carries every tag in `wanted` (as [`antumbra_core::tags::given`]
/// cleans a caller's tags).
pub(super) fn tagged(m: &Memory, wanted: &[String]) -> bool {
    antumbra_core::tags::has_all(&antumbra_core::tags::of(m), wanted)
}

/// The most a page may hold, whatever `limit` asks for.
const MAX_PAGE: u32 = 200;

/// A caller's `host` filter as host names are compared (trimmed, lowercased),
/// or `None` when it names nothing.
pub(super) fn host_filter(raw: Option<&str>) -> Option<String> {
    raw.map(|h| h.trim().to_lowercase())
        .filter(|h| !h.is_empty())
}

/// Whether `m` was written from the machine `host` names, compared as
/// [`host_filter`] normalizes it. A memory with no stamp was written from no
/// machine in particular.
pub(super) fn written_from(m: &Memory, host: &str) -> bool {
    m.author_host
        .as_deref()
        .is_some_and(|a| a.trim().to_lowercase() == host)
}
