//! The web dashboard: a browser surface over the same tools an agent calls.
//! It reads, and it does what is a user's own to do, each through the tool an
//! agent would call: a behavior drawn from their memories is accepted, so
//! their expert learns it, or retired; a memory is written, reinforced, judged
//! wrong or forgotten; a document is added and a compartment made; a handoff
//! is left for the agent on one of their machines, and one left for another
//! is marked done; and an
//! operator saves their workspace's policy, through the console's own action.
//!
//! It is one page with several views, the address's fragment naming the one
//! showing: the workspace's (Overview, Memory, Behaviors, Experts,
//! Dependencies, Knowledge, Policy) and the user's own (Account, Devices and
//! handoffs). How it looks for a user (theme, density, opening page) is kept
//! in their browser and nowhere else.
//!
//! The server hands out the page, its script and its style, and nothing else.
//! None of them carries data, so they need no token. Everything the page shows
//! it fetches through `POST /mcp/call` with the bearer token its user pastes in,
//! so it sees what that token's `(tenant, user)` sees and no more: the engine
//! ACL stays the only authority, as it is for any other client.
//!
//! The assets are compiled into the binary, so a deployment has nothing extra
//! to mount and the page always matches the server that serves it.

use axum::http::header;
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use axum::Router;

const PAGE: &str = include_str!("dashboard/index.html");
const SCRIPT: &str = include_str!("dashboard/app.js");
/// The Behaviors section, in its own file so the main script stays readable;
/// loaded after it and sharing its helpers.
const BEHAVIORS: &str = include_str!("dashboard/behaviors.js");
/// The shell: which page shows, the user's own pages (Account, Devices and
/// handoffs), the workspace's policy and what the Overview says is waiting.
/// Loaded last, sharing the helpers of the two before it.
const SHELL: &str = include_str!("dashboard/shell.js");
/// The theme, put on the page before it is first drawn: the one script
/// loaded in the head without `defer`, by the dashboard and by the relics
/// pages, so a held theme never shows as the system's first.
const THEME: &str = include_str!("dashboard/theme.js");
/// The sidebar every page shares, the relics pages among them: collapsing
/// it, and who is signed in at its foot.
const SIDE: &str = include_str!("dashboard/side.js");
/// What the dashboard changes (a memory, a handoff, a document, a
/// compartment) and the Agent page.
const MANAGE: &str = include_str!("dashboard/manage.js");
/// The Share page: choosing which of your own memories go to a workspace.
const BRING: &str = include_str!("dashboard/bring.js");
/// Tags on the Memory page: browsing by them, and giving or taking them.
const TAGS: &str = include_str!("dashboard/tags.js");
const STYLE: &str = include_str!("dashboard/app.css");
/// The relics gallery and viewer (`/relics`, `/relic/<slug>`): one script and
/// one style for both pages, self-contained because the dashboard's script
/// starts against the dashboard's own markup.
const RELICS_SCRIPT: &str = include_str!("dashboard/relics.js");
const RELICS_STYLE: &str = include_str!("dashboard/relics.css");

/// The page's own script and style, and requests back to this server: nothing
/// inline, nothing from elsewhere. The page renders stored text as text, never
/// as markup; this policy is what keeps a memory holding a `<script>` inert if
/// a later change forgets that.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
                      connect-src 'self'; img-src 'self' data:; base-uri 'none'; \
                      form-action 'none'; frame-ancestors 'none'";

/// The dashboard's routes. They take no state, so they merge into any router.
pub(super) fn routes<S: Clone + Send + Sync + 'static>() -> Router<S> {
    Router::new()
        .route("/dashboard", get(page))
        // The page links its assets relative to itself, which only resolves
        // from `/dashboard`. Relative, so it holds behind a path prefix too.
        .route(
            "/dashboard/",
            get(|| async { Redirect::temporary("../dashboard") }),
        )
        .route("/dashboard/app.js", get(script))
        .route("/dashboard/behaviors.js", get(behaviors))
        .route(
            "/dashboard/manage.js",
            get(|| async { asset("text/javascript; charset=utf-8", MANAGE) }),
        )
        .route(
            "/dashboard/bring.js",
            get(|| async { asset("text/javascript; charset=utf-8", BRING) }),
        )
        .route(
            "/dashboard/tags.js",
            get(|| async { asset("text/javascript; charset=utf-8", TAGS) }),
        )
        .route(
            "/dashboard/side.js",
            get(|| async { asset("text/javascript; charset=utf-8", SIDE) }),
        )
        .route(
            "/dashboard/theme.js",
            get(|| async { asset("text/javascript; charset=utf-8", THEME) }),
        )
        .route(
            "/dashboard/shell.js",
            get(|| async { asset("text/javascript; charset=utf-8", SHELL) }),
        )
        .route("/dashboard/app.css", get(style))
        .route(
            "/dashboard/relics.js",
            get(|| async { asset("text/javascript; charset=utf-8", RELICS_SCRIPT) }),
        )
        .route(
            "/dashboard/relics.css",
            get(|| async { asset("text/css; charset=utf-8", RELICS_STYLE) }),
        )
}

async fn page() -> Response {
    asset("text/html; charset=utf-8", PAGE)
}

async fn script() -> Response {
    asset("text/javascript; charset=utf-8", SCRIPT)
}

async fn behaviors() -> Response {
    asset("text/javascript; charset=utf-8", BEHAVIORS)
}

async fn style() -> Response {
    asset("text/css; charset=utf-8", STYLE)
}

fn asset(content_type: &'static str, body: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CONTENT_SECURITY_POLICY, POLICY),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::REFERRER_POLICY, "no-referrer"),
            // Revalidated each load, so a redeployed server's page is the one
            // a reload shows.
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt; // oneshot

    async fn get_path(path: &str) -> anyhow::Result<Response> {
        let req = Request::builder().uri(path).body(Body::empty())?;
        Ok(routes::<()>().oneshot(req).await?)
    }

    #[tokio::test]
    async fn every_asset_is_served_with_its_type_and_the_policy() -> anyhow::Result<()> {
        for (path, kind) in [
            ("/dashboard", "text/html"),
            ("/dashboard/app.js", "text/javascript"),
            ("/dashboard/behaviors.js", "text/javascript"),
            ("/dashboard/shell.js", "text/javascript"),
            ("/dashboard/theme.js", "text/javascript"),
            ("/dashboard/side.js", "text/javascript"),
            ("/dashboard/manage.js", "text/javascript"),
            ("/dashboard/bring.js", "text/javascript"),
            ("/dashboard/tags.js", "text/javascript"),
            ("/dashboard/app.css", "text/css"),
            ("/dashboard/relics.js", "text/javascript"),
            ("/dashboard/relics.css", "text/css"),
        ] {
            let res = get_path(path).await?;
            assert_eq!(res.status(), StatusCode::OK, "{path}");
            let headers = res.headers();
            let content_type = headers[header::CONTENT_TYPE].to_str()?;
            assert!(content_type.starts_with(kind), "{path}: {content_type}");
            assert_eq!(headers[header::CONTENT_SECURITY_POLICY], POLICY, "{path}");
            assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        }
        Ok(())
    }

    /// The page's assets are relative to `/dashboard`, so the trailing-slash
    /// form sends the browser there instead of serving a page whose links
    /// would miss.
    #[tokio::test]
    async fn the_trailing_slash_form_redirects_to_the_page() -> anyhow::Result<()> {
        let res = get_path("/dashboard/").await?;
        assert!(res.status().is_redirection());
        assert_eq!(res.headers()[header::LOCATION], "../dashboard");
        Ok(())
    }

    /// Nothing inline: the policy allows only the page's own files, so an
    /// inline script or style would be refused by the browser, and a `style`
    /// attribute too. Checked here so the page cannot drift from the policy.
    #[test]
    fn the_page_has_nothing_the_policy_would_refuse() -> anyhow::Result<()> {
        assert!(!PAGE.contains("<script>"), "inline script");
        assert!(!PAGE.contains("<style"), "inline style element");
        assert!(!PAGE.contains("style=\""), "style attribute");
        assert!(!PAGE.contains("onclick") && !PAGE.contains("onload"));
        assert!(PAGE.contains(r#"src="dashboard/app.js""#));
        assert!(PAGE.contains(r#"src="dashboard/behaviors.js""#));
        assert!(PAGE.contains(r#"src="dashboard/shell.js""#));
        assert!(PAGE.contains(r#"src="dashboard/tags.js""#));
        assert!(SHELL.contains("function startShell"));
        assert!(TAGS.contains("function startTags") && SCRIPT.contains("startTags();"));
        // The theme is on the page before its style is read or anything is
        // drawn: its script comes first and is not deferred.
        let theme = PAGE
            .find(r#"<script src="dashboard/theme.js"></script>"#)
            .ok_or_else(|| anyhow::anyhow!("the page does not load theme.js undeferred"))?;
        let style = PAGE
            .find(r#"href="dashboard/app.css""#)
            .ok_or_else(|| anyhow::anyhow!("the page does not link its style"))?;
        assert!(theme < style, "theme.js is loaded after the style");
        assert!(
            !THEME.contains("sessionStorage"),
            "the theme reads the token's storage"
        );
        assert!(PAGE.contains(r#"href="dashboard/app.css""#));
        // The main script starts the page only once every deferred script has
        // run, since the sections in their own files define what it loads.
        assert!(SCRIPT.contains(r#"addEventListener("DOMContentLoaded", start)"#));
        assert!(BEHAVIORS.contains("function loadBehaviors"));
        Ok(())
    }

    /// The script writes stored text with `textContent`, never as markup, so a
    /// memory that holds markup is shown, not run.
    #[test]
    fn the_scripts_never_write_markup() -> anyhow::Result<()> {
        for (name, script) in [
            ("app.js", SCRIPT),
            ("behaviors.js", BEHAVIORS),
            ("relics.js", RELICS_SCRIPT),
            ("shell.js", SHELL),
            ("theme.js", THEME),
            ("side.js", SIDE),
            ("manage.js", MANAGE),
            ("bring.js", BRING),
            ("tags.js", TAGS),
        ] {
            for sink in [
                "innerHTML",
                "outerHTML",
                "insertAdjacentHTML",
                "document.write",
            ] {
                assert!(!script.contains(sink), "{name}: {sink}");
            }
            assert!(!script.contains("eval("), "{name}: eval");
        }
        Ok(())
    }
}
