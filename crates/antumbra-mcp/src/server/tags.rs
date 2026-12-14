//! Tags: the index of what a workspace's memories are tagged with, and
//! editing one memory's own ([`antumbra_core::tags`]).
//!
//! Its own router, joined to the others in `engine.rs`, because `server.rs`
//! is past the size rule. Most of a memory's tags are read off it when it is
//! shown, so the index reads every memory (without its vector) and counts
//! them here; nothing is kept that could fall behind the memories.

use std::collections::HashMap;

use super::*;
use antumbra_core::tags::{self, Facet};

/// The most tags one answer lists, the commonest first.
const MAX_TAGS: u32 = 300;

#[derive(Deserialize, schemars::JsonSchema)]
pub(super) struct MemoryTagsParams {
    /// Count only the memories carrying every one of these tags, so what
    /// comes back is what they share: how a page narrows a step at a time.
    #[serde(default)]
    pub(super) tags: Option<Vec<String>>,
    /// Count only one network (`world`/`bank`/`opinion`).
    #[serde(default)]
    pub(super) network: Option<String>,
    /// Count only the memories written from this machine, by host name.
    #[serde(default)]
    pub(super) host: Option<String>,
    /// List only one group of tags: `repo`, `device`, `kind` or `topic`.
    #[serde(default)]
    pub(super) facet: Option<String>,
    /// How many tags to list (default and most: 300), the commonest first.
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub(super) struct TagCount {
    pub(super) tag: String,
    /// `repo`, `device`, `kind` or `topic`.
    pub(super) facet: String,
    /// How many of the counted memories carry it.
    pub(super) count: usize,
}

#[derive(Serialize, schemars::JsonSchema)]
pub(super) struct MemoryTagsOut {
    /// How many memories were counted: every one the filter matches.
    pub(super) memories: usize,
    /// The tags they carry, the commonest first, then by name.
    pub(super) tags: Vec<TagCount>,
    /// How many different tags they carry in all, of which `tags` lists the
    /// commonest `limit`.
    pub(super) distinct: usize,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub(super) struct TagMemoryParams {
    /// The memory's `id` (`memory:...`); passed as `id` it is accepted too.
    #[serde(alias = "id")]
    pub(super) memory_id: String,
    /// Tags to give it, a word or two each.
    #[serde(default)]
    pub(super) add: Option<Vec<String>>,
    /// Tags to take from it. One read off the memory (its repository or
    /// machine, or its kind) stays away from then on; adding it back undoes
    /// that.
    #[serde(default)]
    pub(super) remove: Option<Vec<String>>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub(super) struct TaggedOut {
    pub(super) id: String,
    /// Every tag it carries now.
    pub(super) tags: Vec<String>,
}

/// The group a caller named, refused with the names when it is none.
fn facet_param(raw: Option<&str>) -> Result<Option<Facet>, ErrorData> {
    match raw.map(str::trim) {
        None | Some("") => Ok(None),
        Some(name) => Facet::parse(name).map(Some).ok_or_else(|| {
            ErrorData::invalid_params(
                format!("`{name}` is not a group of tags: repo, device, kind or topic"),
                None,
            )
        }),
    }
}

#[tool_router(router = tags_router, vis = "pub(super)")]
impl McpServer {
    /// Every tag the workspace's memories carry, counted.
    #[tool(
        description = "The tags your workspace's memories carry, each with how many carry it and its group: `repo` (the repository a memory is anchored to, as org:name), `device` (the machine a memory with no anchor was written on), `kind` (convention, decision, bug, release, setup, measurement, progress, handoff, behavior, dependency, housekeeping) and `topic` (what its writer or a person tagged it with). Narrow with `tags` (only memories carrying all of them, so what comes back is what they share), `network`, `host` or `facet`. The commonest first. Read-only."
    )]
    pub(super) async fn memory_tags(
        &self,
        Parameters(p): Parameters<MemoryTagsParams>,
    ) -> Result<Json<MemoryTagsOut>, ErrorData> {
        let network = p.network.as_deref().map(parse_network);
        let host = listing::host_filter(p.host.as_deref());
        let wanted = tags::wanted(p.tags.as_deref().unwrap_or_default());
        let facet = facet_param(p.facet.as_deref())?;
        let rows = memory::list_lite(&self.store, &self.tenant)
            .await
            .map_err(err)?;
        let mut memories = 0usize;
        // One entry for each name, filed where a memory's anchor or host puts
        // it: a name that one memory is anchored to and another was given by
        // hand is one tag, a repository, and not a repository and a topic.
        let mut counts: HashMap<String, (Facet, bool, usize)> = HashMap::new();
        for m in rows
            .iter()
            .filter(|m| network.is_none_or(|n| m.network == n))
            .filter(|m| host.as_deref().is_none_or(|h| listing::written_from(m, h)))
        {
            let carried = tags::of(m);
            if !tags::has_all(&carried, &wanted) {
                continue;
            }
            memories += 1;
            for tag in carried {
                let entry = counts
                    .entry(tag.name)
                    .or_insert((tag.facet, tag.derived, 0));
                if tag.derived && !entry.1 {
                    (entry.0, entry.1) = (tag.facet, true);
                }
                entry.2 += 1;
            }
        }
        let mut listed: Vec<TagCount> = counts
            .into_iter()
            .filter(|(_, (filed, _, _))| facet.is_none_or(|f| f == *filed))
            .map(|(tag, (filed, _, count))| TagCount {
                tag,
                facet: filed.as_str().to_string(),
                count,
            })
            .collect();
        listed.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.tag.cmp(&b.tag))
                .then_with(|| a.facet.cmp(&b.facet))
        });
        let distinct = listed.len();
        listed.truncate(p.limit.unwrap_or(MAX_TAGS).clamp(1, MAX_TAGS) as usize);
        Ok(Json(MemoryTagsOut {
            memories,
            tags: listed,
            distinct,
        }))
    }

    /// Add tags to one memory or take them away.
    #[tool(
        description = "Add tags to a memory or take them away: `add` and `remove`, a word or two each. Taking away a tag read off the memory (its repository or machine, or its kind) keeps it away; adding it back undoes that. Returns every tag it carries now."
    )]
    pub(super) async fn tag_memory(
        &self,
        Parameters(p): Parameters<TagMemoryParams>,
    ) -> Result<Json<TaggedOut>, ErrorData> {
        let id = MemoryId::new(p.memory_id.trim());
        let absent = || {
            ErrorData::invalid_params(
                format!("no memory `{}` in this workspace", id.as_str()),
                None,
            )
        };
        let tagged = |m: &Memory| {
            Json(TaggedOut {
                id: id.as_str().to_string(),
                tags: tags::names(m),
            })
        };
        let mut current = memory::get(&self.store, &self.tenant, &id)
            .await
            .map_err(err)?
            .ok_or_else(absent)?;
        // The edit is made on the tags as they are; when another edit lands
        // between reading them and writing, it is made again on what that
        // left, so neither is lost.
        for _ in 0..EDIT_TRIES {
            let stored = tags::edit(
                &current,
                p.add.as_deref().unwrap_or_default(),
                p.remove.as_deref().unwrap_or_default(),
            )
            .map_err(|e| ErrorData::invalid_params(e.to_string(), None))?;
            // Nothing changes: nothing is written, and the memory keeps its
            // place among the most recently updated.
            if stored == current.tags {
                return Ok(tagged(&current));
            }
            let expected = current.tags.clone();
            match memory::set_tags(
                &self.store,
                &self.tenant,
                &id,
                &expected,
                stored,
                Utc::now(),
            )
            .await
            .map_err(err)?
            {
                memory::TagWrite::Written(written) => return Ok(tagged(&written)),
                memory::TagWrite::Moved(now) => current = now,
                memory::TagWrite::Refused => {
                    return Err(ErrorData::invalid_params(
                        format!(
                            "could not tag `{}`: it is in a compartment you cannot write to",
                            id.as_str()
                        ),
                        None,
                    ))
                }
                memory::TagWrite::Absent => return Err(absent()),
            }
        }
        Err(ErrorData::invalid_params(
            format!(
                "the tags of `{}` kept changing while this edit was made; make it again",
                id.as_str()
            ),
            None,
        ))
    }
}

/// How many times an edit is made again when another lands first.
const EDIT_TRIES: usize = 3;
