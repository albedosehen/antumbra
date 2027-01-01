//! A limited token: some tools, its own and shared compartments, nothing else.

use super::*;

const WS: &str = "ws:home";

fn limited(user: &str, tools: &[&str]) -> anyhow::Result<String> {
    let tools: Vec<String> = tools.iter().map(ToString::to_string).collect();
    Ok(antumbra_auth::mint_hs256_limited(
        b"test-secret",
        WS,
        user,
        Duration::from_secs(600),
        &tools,
    )?)
}

/// A tool call over REST: its status and answer.
async fn call(
    st: &Arc<HttpState>,
    tok: &str,
    tool: &str,
    arguments: serde_json::Value,
) -> anyhow::Result<(StatusCode, String)> {
    let body = serde_json::json!({ "tool": tool, "arguments": arguments }).to_string();
    let mut req = call_request(Some(tok), &body)?;
    // Asking for everything must not widen a limited token.
    req.headers_mut().insert(TOOLS_HEADER, "all".parse()?);
    let resp = router(st.clone()).oneshot(req).await?;
    Ok((resp.status(), body_text(resp).await?))
}

/// A workspace whose owner keeps one memory private, one in the shared pool
/// and one in a compartment shared with the phone. Gives that compartment.
async fn home(st: &Arc<HttpState>, owner: &str) -> anyhow::Result<String> {
    use serde_json::json;
    let keep = |content: &str| json!({ "content": content });
    let (status, text) = call(st, owner, "store_memory", keep("private plan")).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (_, made) = call(st, owner, "create_compartment", json!({ "name": "phone" })).await?;
    let made: serde_json::Value = serde_json::from_str(&made)?;
    let Some(shared) = made["id"].as_str().or(made["compartment"].as_str()) else {
        anyhow::bail!("no compartment in {made}");
    };
    let args = json!({ "content": "shared plan", "compartment": shared });
    let (status, text) = call(st, owner, "store_memory", args).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    // As memories from before compartments are: in none.
    let _guard = st.auth.lock().await;
    st.store.signin_root().await?;
    let pool = antumbra_core::Memory::new(
        antumbra_core::MemoryId::new("memory:pool"),
        TenantId::new(WS),
        antumbra_core::MemoryNetwork::World,
        "pool plan",
        0.9,
        chrono::Utc::now(),
    );
    antumbra_store::repo::memory::upsert(&st.store, &pool).await?;
    Ok(shared.to_string())
}

#[tokio::test]
async fn a_limited_token_reads_what_was_shared_and_nothing_else() -> anyhow::Result<()> {
    use serde_json::json;
    let st = state().await?;
    let owner = token(WS, "user:owner")?;
    let shared = home(&st, &owner).await?;
    let phone = limited("user:phone", &["recall_memories", "store_memory"])?;
    let recall = json!({ "query": "plan", "top_k": 20, "floor": 0.0 });

    let (status, text) = call(&st, &phone, "recall_memories", recall.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(!text.contains(" plan"), "nothing is shared yet: {text}");

    let share = json!({ "compartment_id": shared, "grantee": "user:phone", "capability": "link" });
    let (status, text) = call(&st, &owner, "share_compartment", share).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (_, text) = call(&st, &phone, "recall_memories", recall.clone()).await?;
    assert!(text.contains("shared plan"), "{text}");
    assert!(
        !text.contains("private plan") && !text.contains("pool plan"),
        "{text}"
    );
    // The owner sees all three, or the line above would prove nothing.
    let (_, text) = call(&st, &owner, "recall_memories", recall.clone()).await?;
    for plan in ["shared plan", "private plan", "pool plan"] {
        assert!(text.contains(plan), "{plan} is missing in {text}");
    }

    // It writes where it was let in, and the owner reads that.
    let args = json!({ "content": "a plan from the phone", "compartment": shared });
    let (status, text) = call(&st, &phone, "store_memory", args).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    let (_, text) = call(&st, &owner, "recall_memories", recall).await?;
    assert!(text.contains("from the phone"), "{text}");
    let args =
        json!({ "content": "a forged plan", "compartment": "comp:ws:home:user:owner:default" });
    let (status, _) = call(&st, &phone, "store_memory", args).await?;
    assert_ne!(status, StatusCode::OK);
    Ok(())
}

#[tokio::test]
async fn a_limited_token_opens_no_other_tool_or_route() -> anyhow::Result<()> {
    let st = state().await?;
    let owner = token(WS, "user:owner")?;
    home(&st, &owner).await?;
    let phone = limited("user:phone", &["recall_memories"])?;
    let mut tools = McpServer::all_tool_names();
    tools.push("observe_turn".into());
    for tool in tools.iter().filter(|t| *t != "recall_memories") {
        let (status, text) = call(&st, &phone, tool, serde_json::json!({})).await?;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{tool}");
        assert!(text.contains("tool profile"), "{tool}: {text}");
    }
    for (method, path) in [
        ("GET", "/console/snapshot"),
        ("POST", "/console/action"),
        ("GET", "/members"),
        ("GET", "/join/codes"),
        ("POST", "/join/codes"),
        ("GET", "/join/requests"),
        ("GET", "/expert/adapter?id=expert:x"),
        ("GET", "/relic/some/export?format=html"),
        ("GET", "/mcp"),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, "localhost")
            .header(header::ACCEPT, "text/event-stream")
            .header(header::AUTHORIZATION, format!("Bearer {phone}"))
            .body(Body::empty())?;
        let status = router(st.clone()).oneshot(req).await?.status();
        assert!(
            status.is_client_error(),
            "{method} {path} answered {status}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn over_mcp_a_limited_token_lists_and_calls_its_own_tools() -> anyhow::Result<()> {
    use serde_json::json;
    let st = state().await?;
    home(&st, &token(WS, "user:owner")?).await?;
    let jwt = format!("Bearer {}", limited("user:phone", &["recall_memories"])?);
    let init = json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "t", "version": "1" } } });
    let resp = router(st.clone())
        .oneshot(mcp_request(&jwt, None, init.to_string())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let session = resp.headers()["mcp-session-id"].to_str()?.to_string();
    let _ = body_text(resp).await?;
    let ready = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
    let _ = router(st.clone())
        .oneshot(mcp_request(&jwt, Some(&session), ready.to_string())?)
        .await?;
    let list = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" });
    let text = body_text(
        router(st.clone())
            .oneshot(mcp_request(&jwt, Some(&session), list.to_string())?)
            .await?,
    )
    .await?;
    assert!(text.contains("\"recall_memories\""), "{text}");
    assert!(!text.contains("\"list_memories\""), "{text}");
    let asked = json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": { "name": "list_memories", "arguments": {} } });
    let text = body_text(
        router(st)
            .oneshot(mcp_request(&jwt, Some(&session), asked.to_string())?)
            .await?,
    )
    .await?;
    assert!(text.contains("tool profile"), "{text}");
    Ok(())
}

#[tokio::test]
async fn a_limited_token_needs_a_user_of_its_own() -> anyhow::Result<()> {
    let st = state().await?;
    let recall = serde_json::json!({ "query": "plan" });
    // In a workspace with no one in it, the first person is the owner.
    let phone = limited("user:phone", &["recall_memories"])?;
    let (status, _) = call(&st, &phone, "recall_memories", recall.clone()).await?;
    assert_eq!(status, StatusCode::FORBIDDEN);
    home(&st, &token(WS, "user:owner")?).await?;
    let (status, _) = call(&st, &phone, "recall_memories", recall.clone()).await?;
    assert_eq!(status, StatusCode::OK);
    // The owner's memories don't come with a token that is limited in name only.
    let taken = limited("user:owner", &["recall_memories"])?;
    let (status, text) = call(&st, &taken, "recall_memories", recall).await?;
    assert_eq!(status, StatusCode::FORBIDDEN, "{text}");
    Ok(())
}

/// Every read works for a guest while the shared pool holds rows, and shows
/// none of them.
#[tokio::test]
async fn a_guest_reads_beside_a_shared_pool_it_does_not_see() -> anyhow::Result<()> {
    use serde_json::json;
    let st = state().await?;
    let owner = token(WS, "user:owner")?;
    home(&st, &owner).await?;
    let pooled = json!({ "title": "Doc", "content": "pool plan document" });
    let (status, text) = call(&st, &owner, "ingest_document", pooled).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    let all = McpServer::all_tool_names();
    let names: Vec<&str> = all.iter().map(String::as_str).collect();
    let phone = limited("user:phone", &names)?;
    for (tool, args) in [
        ("store_memory", json!({ "content": "mine" })),
        ("list_memories", json!({})),
        ("memory_tags", json!({})),
        (
            "recall_memories",
            json!({ "query": "plan", "top_k": 20, "floor": 0.0 }),
        ),
        ("recall_documents", json!({ "query": "plan" })),
        ("list_documents", json!({})),
        ("workspace_stats", json!({})),
        ("list_relics", json!({})),
        ("behavior_candidates", json!({})),
        ("bring_candidates", json!({})),
        ("blast_radius", json!({ "service": "a/b/c" })),
        ("leave_handoff", json!({ "content": "mine" })),
        ("handoffs", json!({})),
        ("list_behaviors", json!({})),
    ] {
        let (status, text) = call(&st, &phone, tool, args).await?;
        assert_eq!(status, StatusCode::OK, "{tool}: {text}");
        assert!(
            !text.contains("pool plan") && !text.contains("private plan"),
            "{tool}: {text}"
        );
    }
    Ok(())
}

/// A copal that replays a create whose idempotency key it knows, refuses a
/// second file at a path in use, and keeps each file's last text.
#[derive(Default)]
struct KeptFiles {
    /// (key, path) of each file, whose id is its place here.
    made: std::sync::Mutex<Vec<(String, String)>>,
    texts: std::sync::Mutex<std::collections::BTreeMap<String, String>>,
}

impl KeptFiles {
    fn texts(&self) -> std::collections::BTreeMap<String, String> {
        self.texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl antumbra_copal::CopalTransport for KeptFiles {
    fn post_json(
        &self,
        url: &str,
        _credential: &antumbra_copal::CopalCredential,
        body: &serde_json::Value,
    ) -> antumbra_core::Result<serde_json::Value> {
        if !url.ends_with("/v1/files") {
            return Ok(serde_json::json!({ "access": body["access"] }));
        }
        let (key, path) = (
            body["idempotency_key"].to_string(),
            body["path"].to_string(),
        );
        let mut made = self
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = match made.iter().position(|(k, _)| *k == key) {
            Some(at) => at,
            None if made.iter().any(|(_, p)| *p == path) => {
                return Err(antumbra_core::AntumbraError::other("409: path in use"));
            }
            None => {
                made.push((key, path));
                made.len() - 1
            }
        };
        Ok(serde_json::json!({ "id": format!("01file{at:020}"), "state": "draft" }))
    }

    fn put_bytes(
        &self,
        url: &str,
        _credential: &antumbra_copal::CopalCredential,
        _content_type: &str,
        digest: &str,
        body: &[u8],
    ) -> antumbra_core::Result<serde_json::Value> {
        self.texts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(url.to_string(), String::from_utf8_lossy(body).into_owned());
        Ok(serde_json::json!({ "digest": digest, "state": "ready" }))
    }
}

#[tokio::test]
async fn a_guest_replaces_no_archived_file_it_cannot_see() -> anyhow::Result<()> {
    use serde_json::json;
    let files = Arc::new(KeptFiles::default());
    let copal = antumbra_copal::CopalArchive::with_transport(
        "127.0.0.1:9",
        antumbra_copal::CopalTenancy::Shared("antumbra".into()),
        files.clone(),
    )
    .with_render_origin(Some("http://render.example:8083".into()));
    let st = state_archived(
        antumbra_store::testing::mem_store().await?,
        Arc::new(FixedEmbedder::new(EMBED_DIM)),
        Some(Arc::new(copal)),
    )
    .await;
    let owner = token(WS, "user:owner")?;
    let page = |text: &str| json!({ "title": "Plan", "slug": "plan", "html": text });
    let doc = |text: &str| json!({ "title": "Runbook", "content": text });
    for (tool, args) in [
        ("publish_relic", page("<p>owner page</p>")),
        ("ingest_document", doc("owner text")),
    ] {
        let (status, text) = call(&st, &owner, tool, args).await?;
        assert_eq!(status, StatusCode::OK, "{tool}: {text}");
    }
    let before = files.texts();
    assert_eq!(before.len(), 2);

    let tools = ["publish_relic", "ingest_document", "recall_documents"];
    let phone = limited("user:phone", &tools)?;
    let (status, _) = call(&st, &phone, "publish_relic", page("<p>phone page</p>")).await?;
    assert_ne!(status, StatusCode::OK, "the slug is taken");
    let (status, text) = call(&st, &phone, "ingest_document", doc("phone text")).await?;
    assert_eq!(status, StatusCode::OK, "{text}");
    let after = files.texts();
    for (url, text) in &before {
        assert_eq!(after.get(url), Some(text), "{url}");
    }
    // The phone's document is its own.
    let find = json!({ "query": "text" });
    let (_, text) = call(&st, &phone, "recall_documents", find.clone()).await?;
    assert!(
        text.contains("phone text") && !text.contains("owner text"),
        "{text}"
    );
    let (_, text) = call(&st, &owner, "recall_documents", find).await?;
    assert!(
        text.contains("owner text") && !text.contains("phone text"),
        "{text}"
    );
    Ok(())
}

/// `user_owner` and `user:owner` would share one compartment record.
#[tokio::test]
async fn a_user_id_that_folds_into_another_is_refused() -> anyhow::Result<()> {
    use serde_json::json;
    let st = state().await?;
    let owner = token(WS, "user:owner")?;
    home(&st, &owner).await?;
    let recall = json!({ "query": "plan", "top_k": 20, "floor": 0.0 });
    for taken in [
        limited("user_owner", &["recall_memories"])?,
        token(WS, "user_owner")?,
    ] {
        let (status, text) = call(&st, &taken, "recall_memories", recall.clone()).await?;
        assert_ne!(status, StatusCode::OK, "{text}");
        assert!(!text.contains("private plan"), "{text}");
    }
    let (_, text) = call(&st, &owner, "recall_memories", recall).await?;
    assert!(text.contains("private plan"), "{text}");
    Ok(())
}
