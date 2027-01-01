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
