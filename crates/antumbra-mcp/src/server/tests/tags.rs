//! Tags through the tools: a memory is tagged with where it applies, what
//! kind of note it is and what its writer said it is about; a listing and a
//! recall narrow by tags; the index counts them and narrows step by step; and
//! a person's edit gives a tag or keeps one away.

use super::*;

fn anchored(content: &str, tags: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "content": content,
        "network": "world",
        "provenance": { "repo": "github.com/Oneiriq/antumbra", "commit": "0123abcdef", "branch": "main" },
        "tags": tags,
    })
}

async fn stored(s: &McpServer, args: serde_json::Value) -> anyhow::Result<(String, Vec<String>)> {
    let out = s.call_tool("store_memory", args).await?;
    let Some(id) = out["id"].as_str() else {
        anyhow::bail!("the stored memory carries no id: {out}");
    };
    Ok((id.to_string(), strings(&out["tags"])))
}

fn strings(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn ids(out: &serde_json::Value) -> Vec<String> {
    out["memories"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| m["id"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn count_of(index: &serde_json::Value, tag: &str) -> Option<u64> {
    index["tags"]
        .as_array()?
        .iter()
        .find(|t| t["tag"] == tag)
        .and_then(|t| t["count"].as_u64())
}

#[tokio::test]
async fn a_stored_memory_carries_its_repository_its_kind_and_its_topics() -> anyhow::Result<()> {
    let s = server().await?;
    let (id, tags) = stored(
        &s,
        anchored(
            "Root cause: the session hook read the wrong token file.",
            &["Hooks", "what?", "bug"],
        ),
    )
    .await?;
    assert_eq!(tags, vec!["oneiriq:antumbra", "bug", "hooks"], "{tags:?}");

    // What was given, less what it is tagged anyway, is what is stored.
    let Some(m) = memory::get(&s.store, &s.tenant, &MemoryId::new(id.clone())).await? else {
        anyhow::bail!("the memory does not read back");
    };
    assert_eq!(m.tags, vec!["hooks".to_string()]);

    // A memory with no anchor is tagged with the machine it came from.
    let (_, loose) = stored(
        &s,
        serde_json::json!({ "content": "Decision: keep the NAS on its own switch.", "network": "world" }),
    )
    .await?;
    assert_eq!(loose, vec!["test-host", "decision"], "{loose:?}");

    let listed = s
        .call_tool("list_memories", serde_json::json!({ "limit": 10 }))
        .await?;
    let views = listed["memories"].as_array().cloned().unwrap_or_default();
    let Some(view) = views.iter().find(|v| v["id"] == id.as_str()) else {
        anyhow::bail!("the memory is not listed: {listed}");
    };
    assert_eq!(
        strings(&view["tags"]),
        tags,
        "a listing shows the same tags"
    );
    Ok(())
}

#[tokio::test]
async fn a_listing_narrows_by_every_tag_asked_and_pages() -> anyhow::Result<()> {
    let s = server().await?;
    let (bug, _) = stored(
        &s,
        anchored("Root cause: the hook read the wrong file.", &["hooks"]),
    )
    .await?;
    let (release, _) = stored(&s, anchored("v0.5.3 is tagged and published.", &["hooks"])).await?;
    let (other, _) = stored(
        &s,
        serde_json::json!({ "content": "Root cause: the fan curve was wrong.", "network": "world" }),
    )
    .await?;

    let by = |tags: serde_json::Value| {
        let s = &s;
        async move {
            s.call_tool(
                "list_memories",
                serde_json::json!({ "tags": tags, "limit": 10 }),
            )
            .await
        }
    };
    let mut hooks = ids(&by(serde_json::json!(["hooks"])).await?);
    hooks.sort();
    let mut want = vec![bug.clone(), release.clone()];
    want.sort();
    assert_eq!(hooks, want);
    assert_eq!(
        ids(&by(serde_json::json!(["HOOKS", "bug"])).await?),
        vec![bug.clone()]
    );
    assert_eq!(
        ids(&by(serde_json::json!(["bug", "test-host"])).await?),
        vec![other]
    );
    assert!(ids(&by(serde_json::json!(["hooks", "test-host"])).await?).is_empty());
    assert!(
        ids(&by(serde_json::json!(["what?"])).await?).is_empty(),
        "a tag no memory can carry narrows to nothing, not to everything"
    );

    // A page of one, then the next.
    let first = s
        .call_tool(
            "list_memories",
            serde_json::json!({ "tags": ["hooks"], "limit": 1 }),
        )
        .await?;
    assert_eq!(first["more"], true, "{first}");
    let second = s
        .call_tool(
            "list_memories",
            serde_json::json!({ "tags": ["hooks"], "limit": 1, "offset": 1 }),
        )
        .await?;
    assert!(second.get("more").is_none(), "{second}");
    let mut both = [ids(&first), ids(&second)].concat();
    both.sort();
    assert_eq!(both, want);
    Ok(())
}

#[tokio::test]
async fn a_recall_narrows_by_tags() -> anyhow::Result<()> {
    let s = server().await?;
    let (tagged, _) = stored(
        &s,
        anchored("the session hook reads the token file", &["hooks"]),
    )
    .await?;
    stored(
        &s,
        anchored("the session hook reads the token file twice", &[]),
    )
    .await?;
    let out = s
        .call_tool(
            "recall_memories",
            serde_json::json!({ "query": "session hook token", "tags": ["hooks"], "top_k": 5 }),
        )
        .await?;
    assert_eq!(ids(&out), vec![tagged], "{out}");
    Ok(())
}

#[tokio::test]
async fn the_index_counts_tags_and_narrows_to_what_they_share() -> anyhow::Result<()> {
    let s = server().await?;
    stored(
        &s,
        anchored("Root cause: the hook read the wrong file.", &["hooks"]),
    )
    .await?;
    stored(&s, anchored("v0.5.3 is tagged and published.", &[])).await?;
    stored(
        &s,
        serde_json::json!({ "content": "Decision: keep the NAS on its own switch.", "network": "world", "tags": ["nas"] }),
    )
    .await?;

    let all = s.call_tool("memory_tags", serde_json::json!({})).await?;
    assert_eq!(all["memories"], 3, "{all}");
    assert_eq!(count_of(&all, "oneiriq:antumbra"), Some(2));
    assert_eq!(count_of(&all, "test-host"), Some(1));
    assert_eq!(count_of(&all, "hooks"), Some(1));
    let Some(first) = all["tags"].as_array().and_then(|t| t.first()) else {
        anyhow::bail!("no tags: {all}");
    };
    assert_eq!(
        first["tag"], "oneiriq:antumbra",
        "the commonest first: {all}"
    );
    assert_eq!(first["facet"], "repo");

    let within = s
        .call_tool(
            "memory_tags",
            serde_json::json!({ "tags": ["oneiriq:antumbra"] }),
        )
        .await?;
    assert_eq!(within["memories"], 2, "{within}");
    assert_eq!(count_of(&within, "release"), Some(1));
    assert_eq!(
        count_of(&within, "nas"),
        None,
        "not shared with the repository"
    );

    let kinds = s
        .call_tool(
            "memory_tags",
            serde_json::json!({ "facet": "kind", "limit": 2 }),
        )
        .await?;
    let facets: Vec<&str> = kinds["tags"]
        .as_array()
        .map(|t| t.iter().filter_map(|t| t["facet"].as_str()).collect())
        .unwrap_or_default();
    assert_eq!(facets, vec!["kind", "kind"], "{kinds}");
    assert_eq!(kinds["distinct"], 3, "bug, release, decision: {kinds}");

    let Err(e) = s
        .call_tool("memory_tags", serde_json::json!({ "facet": "colour" }))
        .await
    else {
        anyhow::bail!("an unknown group was accepted");
    };
    assert!(
        e.message.contains("repo, device, kind or topic"),
        "{}",
        e.message
    );
    Ok(())
}

#[tokio::test]
async fn a_tag_is_given_and_a_derived_one_kept_away() -> anyhow::Result<()> {
    let s = server().await?;
    let (id, _) = stored(
        &s,
        anchored("Root cause: the hook read the wrong file.", &[]),
    )
    .await?;
    let before = memory::get(&s.store, &s.tenant, &MemoryId::new(id.clone())).await?;

    let out = s
        .call_tool(
            "tag_memory",
            serde_json::json!({ "id": id, "add": ["Dashboard"], "remove": ["bug"] }),
        )
        .await?;
    assert_eq!(
        strings(&out["tags"]),
        vec!["oneiriq:antumbra", "dashboard"],
        "{out}"
    );
    let hidden = s
        .call_tool("list_memories", serde_json::json!({ "tags": ["bug"] }))
        .await?;
    assert!(ids(&hidden).is_empty(), "taken away: {hidden}");
    let Some(after) = memory::get(&s.store, &s.tenant, &MemoryId::new(id.clone())).await? else {
        anyhow::bail!("the memory is gone");
    };
    assert_eq!(
        after.tags,
        vec!["-bug".to_string(), "dashboard".to_string()]
    );
    assert!(before.is_some_and(|b| after.updated_at >= b.updated_at));

    // Adding it back undoes the taking away; asking for nothing new writes nothing.
    let back = s
        .call_tool(
            "tag_memory",
            serde_json::json!({ "memory_id": id, "add": ["bug"] }),
        )
        .await?;
    assert!(
        strings(&back["tags"]).contains(&"bug".to_string()),
        "{back}"
    );
    let Some(settled) = memory::get(&s.store, &s.tenant, &MemoryId::new(id.clone())).await? else {
        anyhow::bail!("the memory is gone");
    };
    s.call_tool(
        "tag_memory",
        serde_json::json!({ "memory_id": id, "add": ["dashboard"] }),
    )
    .await?;
    let Some(same) = memory::get(&s.store, &s.tenant, &MemoryId::new(id.clone())).await? else {
        anyhow::bail!("the memory is gone");
    };
    assert_eq!(
        same.updated_at, settled.updated_at,
        "nothing changed, nothing written"
    );

    let Err(e) = s
        .call_tool(
            "tag_memory",
            serde_json::json!({ "memory_id": id, "add": ["what?"] }),
        )
        .await
    else {
        anyhow::bail!("a tag that is not one was accepted");
    };
    assert!(e.message.contains("is not a tag"), "{}", e.message);
    let Err(e) = s
        .call_tool(
            "tag_memory",
            serde_json::json!({ "memory_id": "memory:absent", "add": ["x"] }),
        )
        .await
    else {
        anyhow::bail!("an absent memory was tagged");
    };
    assert!(e.message.contains("no memory"), "{}", e.message);
    Ok(())
}

/// A tag given by hand in an `org:name` shape is a topic on its own, but where
/// a memory is anchored to that repository it is one tag with it, filed as
/// the repository.
#[tokio::test]
async fn a_given_tag_is_one_tag_with_the_repository_it_names() -> anyhow::Result<()> {
    let s = server().await?;
    stored(
        &s,
        anchored("Root cause: the hook read the wrong file.", &[]),
    )
    .await?;
    stored(
        &s,
        serde_json::json!({ "content": "The NAS answers on port 5000.", "network": "world", "tags": ["oneiriq:antumbra", "rust:async"] }),
    )
    .await?;
    let all = s.call_tool("memory_tags", serde_json::json!({})).await?;
    let entries: Vec<(String, String, u64)> = all["tags"]
        .as_array()
        .map(|t| {
            t.iter()
                .map(|t| {
                    (
                        t["tag"].as_str().unwrap_or_default().to_string(),
                        t["facet"].as_str().unwrap_or_default().to_string(),
                        t["count"].as_u64().unwrap_or_default(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let named = |tag: &str| {
        entries
            .iter()
            .filter(|e| e.0 == tag)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        named("oneiriq:antumbra"),
        vec![("oneiriq:antumbra".to_string(), "repo".to_string(), 2)],
        "{all}"
    );
    assert_eq!(
        named("rust:async"),
        vec![("rust:async".to_string(), "topic".to_string(), 1)],
        "a topic with a repository's shape is still a topic: {all}"
    );
    Ok(())
}

/// The Share page counts a memory with no tag under `none` and narrows to it,
/// and a full row carries the tags the memory was given, which copying it
/// takes along, and not the ones taken away.
#[tokio::test]
async fn sharing_counts_untagged_memories_and_carries_given_tags() -> anyhow::Result<()> {
    let s = server().await?;
    let now = Utc::now();
    let bare = Memory::new(
        "memory:bare",
        "ws:test",
        MemoryNetwork::World,
        "x",
        0.6,
        now,
    )
    .by("user:test", "");
    let given = Memory::new(
        "memory:given",
        "ws:test",
        MemoryNetwork::World,
        "y",
        0.6,
        now,
    )
    .by("user:test", "laptop")
    .with_tags(vec!["hooks".into(), "-setup".into()]);
    memory::upsert(&s.store, &bare).await?;
    memory::upsert(&s.store, &given).await?;

    let out = s
        .call_tool("bring_candidates", serde_json::json!({ "full": true }))
        .await?;
    let facet = out["facets"]["tag"].as_array().cloned().unwrap_or_default();
    anyhow::ensure!(
        facet.contains(&serde_json::json!(["none", 1])),
        "an untagged memory is counted under none: {out}"
    );
    let rows = out["memories"].as_array().cloned().unwrap_or_default();
    let Some(row) = rows.iter().find(|r| r["id"] == "memory:given") else {
        anyhow::bail!("the given-tag memory is not a candidate: {out}");
    };
    assert_eq!(strings(&row["given_tags"]), vec!["hooks"], "{row}");

    let untagged = s
        .call_tool(
            "bring_candidates",
            serde_json::json!({ "filter": { "tag": "none" } }),
        )
        .await?;
    assert_eq!(
        ids(&untagged),
        vec!["memory:bare".to_string()],
        "{untagged}"
    );
    Ok(())
}

/// A record whose last change is a clock is not tagged, and the refusal
/// leaves the clock where it was.
#[tokio::test]
async fn a_dependency_record_keeps_its_clock() -> anyhow::Result<()> {
    let s = server().await?;
    let claim = antumbra_core::depgraph::Claim::new(
        "github.com/o/a",
        "github.com/o/b",
        antumbra_core::depgraph::Source::Declared,
        "",
    );
    let edge = Memory::new(
        "memory:edge",
        "ws:test",
        MemoryNetwork::World,
        claim.content(),
        0.6,
        Utc::now() - chrono::Duration::days(90),
    )
    .with_evidence(claim.evidence(None));
    memory::upsert(&s.store, &edge).await?;
    let Err(e) = s
        .call_tool(
            "tag_memory",
            serde_json::json!({ "memory_id": "memory:edge", "add": ["infra"] }),
        )
        .await
    else {
        anyhow::bail!("a dependency record was tagged");
    };
    assert!(e.message.contains("record"), "{}", e.message);
    let Some(after) = memory::get(&s.store, &s.tenant, &MemoryId::new("memory:edge")).await? else {
        anyhow::bail!("the record is gone");
    };
    assert_eq!(after.updated_at, edge.updated_at, "its clock did not move");
    assert!(after.tags.is_empty());
    Ok(())
}
