//! The coding agent a request names (`X-Antumbra-Agent`) stamps what that
//! request writes, as the machine's name does: read per request, over both
//! doors. A JSON-RPC session that names no agent is stamped with the one its
//! handshake's `clientInfo.name` names.

use super::*;

/// A `POST /mcp/call`, naming an agent when `agent` is given.
fn call_through(
    tok: &str,
    agent: Option<&str>,
    body: serde_json::Value,
) -> anyhow::Result<Request<Body>> {
    let mut b = Request::builder()
        .method("POST")
        .uri("/mcp/call")
        .header(header::AUTHORIZATION, format!("Bearer {tok}"));
    if let Some(a) = agent {
        b = b.header(AGENT_HEADER, a);
    }
    Ok(b.body(Body::from(body.to_string()))?)
}

async fn json_of(resp: Response) -> anyhow::Result<serde_json::Value> {
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await?;
    Ok(serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

/// What the identity's memories say about the agent each came through, by
/// content, with whether the agent is among its tags.
async fn stamps(
    st: &Arc<HttpState>,
    tok: &str,
) -> anyhow::Result<Vec<(String, Option<String>, bool)>> {
    let listed = router(st.clone())
        .oneshot(call_through(
            tok,
            None,
            serde_json::json!({ "tool": "list_memories", "arguments": {} }),
        )?)
        .await?;
    let listed = json_of(listed).await?;
    let Some(memories) = listed["memories"].as_array() else {
        anyhow::bail!("the listing carries no memories: {listed}");
    };
    let mut out = Vec::with_capacity(memories.len());
    for m in memories {
        let Some(content) = m["content"].as_str() else {
            anyhow::bail!("a listed memory has no content: {m}");
        };
        let agent = m["author_agent"].as_str().map(str::to_string);
        let tagged = match &agent {
            Some(agent) => m["tags"].as_array().is_some_and(|tags| {
                tags.iter()
                    .any(|t| t.as_str() == Some(format!("via:{agent}").as_str()))
            }),
            None => false,
        };
        out.push((content.to_string(), agent, tagged));
    }
    out.sort();
    Ok(out)
}

/// One token, four callers through the REST shim: each write carries the
/// agent it named, normalized; one that names none, or names something that
/// is not an agent, carries none and still succeeds. A handoff says which
/// agent left it.
#[tokio::test]
async fn rest_calls_are_stamped_with_the_agent_each_names() -> anyhow::Result<()> {
    let st = state().await?;
    let tok = token("ws:dev", "user:dev")?;
    for (agent, content) in [
        (Some("antigravity"), "through antigravity"),
        (Some("codex-mcp-client"), "through codex"),
        (None, "through nothing named"),
        (Some("not an agent!"), "through a bad name"),
    ] {
        let resp = router(st.clone())
            .oneshot(call_through(
                &tok,
                agent,
                serde_json::json!({ "tool": "store_memory", "arguments": { "content": content } }),
            )?)
            .await?;
        assert_eq!(resp.status(), StatusCode::OK, "{agent:?}");
    }
    let via = |agent: &str| Some(agent.to_string());
    assert_eq!(
        stamps(&st, &tok).await?,
        [
            ("through a bad name".to_string(), None, false),
            ("through antigravity".to_string(), via("antigravity"), true),
            ("through codex".to_string(), via("codex"), true),
            ("through nothing named".to_string(), None, false),
        ]
    );

    // Narrowed by the agent's tag, one agent's memories.
    let theirs = router(st.clone())
        .oneshot(call_through(
            &tok,
            None,
            serde_json::json!({ "tool": "list_memories", "arguments": { "tags": ["via:codex"] } }),
        )?)
        .await?;
    let theirs = json_of(theirs).await?;
    let Some(theirs) = theirs["memories"].as_array() else {
        anyhow::bail!("the listing carries no memories: {theirs}");
    };
    assert_eq!(theirs.len(), 1, "{theirs:?}");
    assert_eq!(theirs[0]["content"], "through codex");

    let left = router(st.clone())
        .oneshot(call_through(
            &tok,
            Some("codex"),
            serde_json::json!({ "tool": "leave_handoff", "arguments": { "content": "Look at the build" } }),
        )?)
        .await?;
    assert_eq!(left.status(), StatusCode::OK);
    let waiting = router(st.clone())
        .oneshot(call_through(
            &tok,
            None,
            serde_json::json!({ "tool": "handoffs", "arguments": { "host": "any" } }),
        )?)
        .await?;
    let waiting = json_of(waiting).await?;
    assert_eq!(waiting["handoffs"][0]["from_agent"], "codex", "{waiting}");
    let Some(announced) = waiting["announcement"].as_str() else {
        anyhow::bail!("a waiting handoff is announced: {waiting}");
    };
    assert!(announced.contains("via Codex"), "{announced}");
    Ok(())
}

/// A POST to `/mcp` within a session, naming an agent when `agent` is given.
fn rpc(
    jwt: &str,
    session: Option<&str>,
    agent: Option<&str>,
    body: serde_json::Value,
) -> anyhow::Result<Request<Body>> {
    let mut b = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header(header::HOST, "localhost")
        .header(header::AUTHORIZATION, jwt)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json, text/event-stream");
    if let Some(s) = session {
        b = b.header("mcp-session-id", s);
    }
    if let Some(a) = agent {
        b = b.header(AGENT_HEADER, a);
    }
    Ok(b.body(Body::from(body.to_string()))?)
}

/// Over JSON-RPC a call that names an agent is stamped with it, and one that
/// names none with the agent the session's handshake named: Claude Code calls
/// itself `claude-code`, which is `claude`.
#[tokio::test]
async fn a_json_rpc_call_is_stamped_with_its_agent_or_its_handshakes() -> anyhow::Result<()> {
    let st = state().await?;
    let tok = token("ws:rpc", "user:rpc")?;
    let jwt = format!("Bearer {tok}");
    let app = router(st.clone());

    let resp = app
        .clone()
        .oneshot(rpc(
            &jwt,
            None,
            None,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": { "protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": { "name": "claude-code", "version": "2" } }
            }),
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let Some(session) = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
    else {
        anyhow::bail!("stateful mode returns a session id");
    };
    let resp = app
        .clone()
        .oneshot(rpc(
            &jwt,
            Some(&session),
            None,
            serde_json::json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::ACCEPTED);

    for (id, agent, content) in [
        (2, None, "said by the handshake's agent"),
        (3, Some("gemini"), "said through gemini"),
    ] {
        let resp = app
            .clone()
            .oneshot(rpc(
                &jwt,
                Some(&session),
                agent,
                serde_json::json!({
                    "jsonrpc": "2.0", "id": id, "method": "tools/call",
                    "params": { "name": "store_memory", "arguments": { "content": content } }
                }),
            )?)
            .await?;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await?;
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("memory:"), "{agent:?}: {text}");
    }

    assert_eq!(
        stamps(&st, &tok).await?,
        [
            (
                "said by the handshake's agent".to_string(),
                Some("claude".to_string()),
                true
            ),
            (
                "said through gemini".to_string(),
                Some("gemini".to_string()),
                true
            ),
        ]
    );
    Ok(())
}
