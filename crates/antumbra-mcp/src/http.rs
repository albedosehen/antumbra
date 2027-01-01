//! The networked multi-tenant HTTP transport: the MCP runtime surface.
//!
//! Each request carries a signed JWT; its verified `tenant`/`user` claims become
//! `$auth`, so the engine enforces isolation **per request**: one server, many
//! tenants, no app-side filtering. A leaked token grants exactly its claimed
//! scope and nothing wider.
//!
//! ## One connection, serialized: works on embedded too
//!
//! An embedded SurrealDB (`surrealkv://`, the edge/IoT case) is **single-writer**:
//! only one connection may open the datastore. So the server holds **one** shared
//! connection and multiplexes tenants over it; it does *not* open a connection
//! per identity. Because `signin` binds the whole connection, each **tool call**
//! takes a lock, signs the shared connection in as its identity, runs, and
//! releases ([`McpServer::bound`]); the next call re-signs-in. The signin
//! travels with the call, not with the HTTP request that carried it, because a
//! call over `/mcp` runs on the session's task after that request has been
//! answered. The engine then hides other tenants' rows even on an unfiltered
//! query (proven in `antumbra-store`'s embedded tests). The cost is
//! serialization of the authenticated section: fine for an edge device; a
//! high-concurrency deployment points `--url` at a real `ws://` server.
//!
//! ## Stateful (SSE) mode for live propagation
//!
//! The transport runs in rmcp's stateful mode so a client can hold an open
//! GET/SSE stream that carries **server-initiated** notifications: the only
//! channel the MCP spec defines for push. An SSE stream is MCP transport state
//! (a channel + cache) that does no DB work of its own; the tool call it
//! carries binds the connection for itself when it runs. Live
//! delivery is wired in [`spawn_live_propagation`]: one owner-mode `LIVE`
//! subscription (registered at startup) feeds the change watcher, audience is
//! resolved under the auth lock in owner mode, and the change is pushed to each
//! recipient's captured peer ([`crate::notify`]).
//!
//! ## The dashboard
//!
//! `GET /dashboard` serves a read-only page that calls the same tools through
//! `POST /mcp/call` with a token its user pastes in. The page and its assets
//! carry no data and need no token; what it shows is what the token's identity
//! may see ([`dashboard`]).
//!
//! ## The chunk index
//!
//! One background task keeps every memory cut into the pieces recall's dense
//! leg searches, in owner mode under the auth lock, a memory at a time
//! ([`chunker`]).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, post};
use axum::{Json, Router};
use axum_tracing_opentelemetry::middleware::OtelAxumLayer;
use tokio::sync::Mutex;
use tracing::Instrument as _;

use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::{StreamableHttpServerConfig, StreamableHttpService};

use antumbra_core::ports::Embedder;
use antumbra_core::{TenantId, UserId};
use antumbra_store::Store;

use crate::auth::{Access, AuthError, Identity, JwtVerifier};
use crate::server::McpServer;

mod behaviors;
mod chunker;
mod console;
mod dashboard;
mod devices;
mod experts;
mod github;
mod join;
mod members;
mod pool;
mod relics;
mod revocation;
pub(crate) mod sync;
pub(crate) use github::GithubConfig;

type IdentityService = StreamableHttpService<McpServer, LocalSessionManager>;

/// Cap on cached per-identity MCP services / serving connections. Bounds memory
/// on a long-running multi-tenant host; an evicted identity just re-provisions on
/// its next request.
const MAX_SESSIONS: usize = 4096;
/// Cap on cached per-tenant resolved embedders.
const MAX_EMBEDDERS: usize = 1024;

/// The header a request names its session in.
const SESSION_HEADER: &str = "mcp-session-id";

/// What one identity, one session and one connection may hold open. Fixed
/// numbers for now; a deployment that needs others changes them here.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Open MCP sessions one identity may hold at once. An `initialize` past
    /// it is answered `429` until a session closes or goes idle.
    pub(crate) sessions_per_identity: usize,
    /// A session that has carried no message for this long is closed, its
    /// worker with it (rmcp's `keep_alive`).
    pub(crate) session_idle: Duration,
    /// How long a request has to begin its response. A body already streaming
    /// is not bounded by it; a GET /mcp stream begins its response at once.
    pub(crate) request: Duration,
    /// How long a connection has to send its request headers.
    pub(crate) header_read: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            sessions_per_identity: 16,
            session_idle: Duration::from_secs(5 * 60),
            request: Duration::from_secs(120),
            header_read: Duration::from_secs(30),
        }
    }
}

/// An identity's MCP service with the manager of its sessions beside it, so
/// the sessions open for the identity can be counted, and an admission lock,
/// so two `initialize`s arriving at the bound cannot both pass the count.
#[derive(Clone)]
struct IdentitySessions {
    service: IdentityService,
    manager: Arc<LocalSessionManager>,
    admission: Arc<Mutex<()>>,
}

/// A bounded, insertion-ordered map: at capacity it evicts the oldest entry
/// before adding a new key. Bounds the per-identity caches so a long-running
/// server cannot grow them without limit. Eviction only drops the cache's handle;
/// an in-flight request holding a clone keeps its value alive (cached values are
/// reference-counted).
struct Bounded<K, V> {
    map: HashMap<K, V>,
    order: std::collections::VecDeque<K>,
    cap: usize,
}

impl<K: Clone + Eq + std::hash::Hash, V> Bounded<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: std::collections::VecDeque::new(),
            cap: cap.max(1),
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    fn insert(&mut self, key: K, value: V) {
        // A brand-new key extends the order ring and may evict the oldest; an
        // update to an existing key just replaces the value (no reorder).
        if self.map.insert(key.clone(), value).is_none() {
            self.order.push_back(key);
            while self.order.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
    }
}

/// How a request reaches a scoped (record-signed) connection so the engine ACL is
/// enforced -- never the root `store`, which bypasses it. Chosen at startup
/// by deployment.
enum Serving {
    /// Embedded (no DB credentials): the single connection, the same as `store`.
    /// A tool call signs it in as its record under `auth` and holds the lock
    /// until it returns ([`McpServer::bound`]); with one writer, serializing is
    /// fine, and embedded mem:// / surrealkv expose only one connection anyway.
    /// Boxed: a `Store` carries the SurrealDB 4 client, many times the size of
    /// the other variant.
    Shared(Box<Store>),
    /// Remote (authenticated): a *dedicated, credential-less* connection per
    /// identity, signed in as its record and reused across that identity's
    /// concurrent requests (the surreal client multiplexes them), so requests run
    /// WITHOUT the global lock. Its keeper re-signs it in before the store's
    /// session duration runs out. Bounded; eviction drops only the cache handle --
    /// an in-flight request keeps its clone alive.
    PerIdentity {
        url: String,
        conns: Mutex<Bounded<Identity, Arc<crate::session::SessionKeeper>>>,
    },
}

struct HttpState {
    /// The **root/owner** connection: schema, per-identity provisioning, and the
    /// owner-view live-propagation watcher run here. On a remote it is
    /// root-authenticated.
    store: Store,
    /// The scoped serving strategy (per-identity connections on a remote, the
    /// shared connection on embedded).
    serving: Serving,
    host: String,
    verifier: JwtVerifier,
    /// The server default embedder (the `--embedder-url` / built-in), used for
    /// any workspace without its own configured endpoint.
    embedder: Arc<dyn Embedder>,
    /// Per-tenant resolved embedders: a workspace's own configured
    /// endpoint when set, else `embedder`. Resolved once per tenant and cached.
    embedders: Mutex<Bounded<String, Arc<dyn Embedder>>>,
    /// Serializes the owner-side work on the shared connections (the
    /// `signin_root` + provision on `store`, the keepers, the public relic
    /// read) and, embedded only, every tool call's record signin on the shared
    /// serving connection, held for the whole tool ([`McpServer::bound`]
    /// holds a clone of it). On a remote the per-request hot path holds NO lock
    /// -- each identity has its own serving connection.
    auth: Arc<Mutex<()>>,
    /// Autonomous propose threshold, applied to every per-identity server.
    auto_propose: Option<usize>,
    /// The training every standing expert on this node gets; the serving
    /// engine was built at its rank. Read by the keeper, which trains only
    /// with the models feature.
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    recipe: antumbra_core::behavior::Recipe,
    /// Whether answers are read ahead (`--serve-ahead`): the keeper trains
    /// and audits decoding as the serving engine does, so that admission
    /// reads the answers that will be served.
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    serve_ahead: bool,
    /// Whether the keeper tunes the recipe's regression confidence, per
    /// workspace, from the audits of the experts it admitted.
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    tune_confidence: bool,
    /// The quantized forms the keeper measures an admitted expert on, as the
    /// operator's setting names them (`--behave-drift`).
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    behave_drift: String,
    /// The serving engine the `answer` tool drives, built once from the owner
    /// view of the population and shared by every per-identity server (routing
    /// scopes which expert a session may pick).
    serve: Option<Arc<dyn antumbra_core::ports::Serve>>,
    /// The optional cross-encoder rerank stage, applied to every
    /// per-identity server after hybrid recall. Server-level (one endpoint), not
    /// per-tenant.
    reranker: Option<Arc<dyn antumbra_core::ports::Reranker>>,
    /// The relevance floor applied to every per-identity server.
    decider: Option<Arc<dyn antumbra_core::ports::TypedDecider>>,
    /// The optional copal document-of-record archive, applied to every
    /// per-identity server's ingest. One server-level instance (one endpoint);
    /// its [`antumbra_copal::CopalTenancy`] decides which copal tenant each
    /// workspace's documents land in and how the calls authenticate (the
    /// tenant header, or `ck1` keys once copal runs its deployed auth mode).
    copal: Option<Arc<antumbra_copal::CopalArchive>>,
    /// What prints a relic as PDF for the viewer's download, when the operator
    /// runs one; without it a relic downloads as HTML and Markdown only.
    pdf: Option<Arc<crate::pdf::PdfRenderer>>,
    /// What bounds the relic routes that answer without a token: the public
    /// lookup's and the export's budgets, and the printed PDFs kept for a
    /// repeat request of the same version.
    relics: relics::Guards,
    /// What bounds the route that gives an expert's adapter to another of its
    /// user's servers.
    experts: experts::Guards,
    /// The server this one pulls the adapters it does not hold from, applied
    /// to every per-identity server. `None` = an expert placed on another
    /// machine is not served here.
    source: Option<Arc<crate::server::pull::ExpertSource>>,
    profile: Option<Arc<crate::profile::ToolProfile>>,
    /// The GitHub App webhook receiver (`POST /github/webhook`), when the
    /// operator configured its secret and the repository-to-workspace map.
    github: Option<Arc<GithubConfig>>,
    /// The ids of the tokens revoked before their expiry, as the store's
    /// `revoked_token` table had them at the last refresh ([`revocation`]).
    revoked: std::sync::RwLock<std::collections::HashSet<String>>,
    /// The (workspace, user) pairs whose member was removed, as the store had
    /// them at the last refresh, and as this server's own removals made them
    /// since ([`members`]). A token for one is refused like a revoked one.
    removed: std::sync::RwLock<std::collections::HashSet<(String, String)>>,
    /// The secret this server signs a new member's token with, where it
    /// holds one ([`join`]). A server that verifies RS256 holds a public key
    /// and can let no one in by itself.
    issuer: Option<Vec<u8>>,
    /// Whether only members are served: a signed token for a pair the
    /// workspace does not hold is refused, where it was provisioned.
    members_only: bool,
    /// The control plane that signs this server's tokens, by its address,
    /// where there is one: who asks to join here is sent there, to have an
    /// address verified and a token signed.
    control_plane: Option<String>,
    /// The minute the public join routes are counted in, and how many
    /// requests it has had ([`join::PUBLIC_PER_MINUTE`]).
    join_minute: std::sync::Mutex<(std::time::Instant, u32)>,
    /// The identities of limited tokens that were found to be guests, so that
    /// each is looked up once.
    guests: Mutex<std::collections::HashSet<Identity>>,
    /// What one identity, one session and one connection may hold open.
    limits: Limits,
    /// One MCP service per identity (provisioned once), all sharing `store`,
    /// with the manager of its sessions beside it. Bounded so a host that sees
    /// many distinct identities cannot grow it without limit; an evicted
    /// identity rebuilds its service on the next request.
    sessions: Mutex<Bounded<Identity, IdentitySessions>>,
    /// One server per identity for the REST shim (`/mcp/call`), provisioned once
    /// like `sessions`. Built per request, every hook call and dashboard load
    /// signed in as root, provisioned the identity and re-registered this node
    /// under `auth`, queueing every other request behind it.
    servers: Mutex<Bounded<Identity, McpServer>>,
    /// Live-propagation delivery: each session registers its peer here on
    /// initialize; the change watcher pushes shared-memory changes to recipients.
    registry: crate::notify::PeerRegistry,
    /// The system's hand on memories, shared by every identity's servers: an
    /// agent's recall over `/mcp` and its hook's report over `/mcp/call` land
    /// on different servers, and the console's knob changes clear its cache.
    steward: Arc<crate::server::Steward>,
}

/// Serve the networked surface on `addr` over one shared connection to `url`.
/// Every `/mcp` request must present a JWT this `verifier` accepts.
#[allow(clippy::too_many_arguments)]
pub async fn serve(
    addr: String,
    url: String,
    db: antumbra_store::args::DbAuthArgs,
    host: String,
    embedder: Arc<dyn Embedder>,
    verifier: JwtVerifier,
    auto_propose: Option<usize>,
    chunk_in_flight: usize,
    reranker: Option<Arc<dyn antumbra_core::ports::Reranker>>,
    // The relevance floor, built where the flags are so this
    // module stays free of any calibration choice.
    decider: Option<Arc<dyn antumbra_core::ports::TypedDecider>>,
    copal: Option<Arc<antumbra_copal::CopalArchive>>,
    pdf: Option<Arc<crate::pdf::PdfRenderer>>,
    profile: Option<Arc<crate::profile::ToolProfile>>,
    github: Option<GithubConfig>,
    recipe: antumbra_core::behavior::Recipe,
    tune_confidence: bool,
    behave_drift: String,
    source: Option<Arc<crate::server::pull::ExpertSource>>,
    serve_quant: &str,
    serve_ahead: bool,
    sync: Option<sync::Settings>,
    // The HS256 secret, where the server verifies with one: what lets it mint
    // a token for someone its admins let in. None where it verifies RS256.
    issuer: Option<Vec<u8>>,
    members_only: bool,
    control_plane: Option<String>,
) -> Result<()> {
    let mut store = crate::connect(&url, &db).await?;
    // The scoped serving strategy. On an authenticated remote, requests must run
    // on NON-root connections or the engine ACL is bypassed: give each
    // identity its own credential-less connection (schema already applied by
    // `store`), reused across its requests so the hot path needs no global lock.
    // On embedded there are no credentials and only one connection is possible, so
    // serving reuses `store`; a per-request record signin scopes it.
    // Embedded, the one connection is signed in per request, which drops a LIVE
    // query, so live propagation follows the store's own announced writes
    // instead. Asked for before `store` is cloned, so every clone announces.
    let (serving, announced) = match (db.db_user.as_deref(), db.db_pass.as_deref()) {
        (Some(_), Some(_)) => (
            Serving::PerIdentity {
                url: url.clone(),
                conns: Mutex::new(Bounded::new(MAX_SESSIONS)),
            },
            None,
        ),
        _ => {
            let announced = store.announce_changes();
            (Serving::Shared(Box::new(store.clone())), Some(announced))
        }
    };
    // Built once here in owner mode (before any per-request signin), so it sees
    // the whole population; the answer tool's routing enforces per-session scope.
    let serve = crate::build_serve(&store, &host, &recipe, serve_quant, serve_ahead).await?;
    let state = Arc::new(HttpState {
        store,
        serving,
        host,
        verifier,
        embedder,
        embedders: Mutex::new(Bounded::new(MAX_EMBEDDERS)),
        auth: Arc::new(Mutex::new(())),
        auto_propose,
        recipe,
        serve_ahead,
        tune_confidence,
        behave_drift,
        serve,
        reranker,
        decider,
        copal,
        pdf,
        relics: relics::Guards::new(),
        experts: experts::Guards::new(),
        source,
        profile,
        github: github.map(Arc::new),
        revoked: std::sync::RwLock::new(std::collections::HashSet::new()),
        removed: std::sync::RwLock::new(std::collections::HashSet::new()),
        issuer,
        members_only,
        control_plane: control_plane
            .map(|url| url.trim().trim_end_matches('/').to_string())
            .filter(|url| !url.is_empty()),
        join_minute: std::sync::Mutex::new((std::time::Instant::now(), 0)),
        guests: Mutex::default(),
        limits: Limits::default(),
        sessions: Mutex::new(Bounded::new(MAX_SESSIONS)),
        servers: Mutex::new(Bounded::new(MAX_SESSIONS)),
        registry: crate::notify::PeerRegistry::new(),
        steward: Arc::default(),
    });
    // A revocation written while the server was down applies to its first
    // request; the refresh then keeps the list within REFRESH of the table.
    let revoked = revocation::refresh(&state).await?;
    if revoked > 0 {
        eprintln!("antumbra-mcp: {revoked} revoked token(s) refused");
    }
    revocation::spawn(state.clone());
    spawn_live_propagation(state.clone(), announced);
    spawn_own_heartbeat(state.clone());
    chunker::spawn(state.clone(), chunk_in_flight);
    behaviors::spawn(state.clone());
    sync::spawn(state.clone(), sync);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("antumbra-mcp: networked surface on http://{addr}/mcp (JWT-authenticated)");
    let header_read = state.limits.header_read;
    serve_until(
        listener,
        router(state),
        shutdown_signal(),
        DRAIN,
        header_read,
    )
    .await
}

/// How long a stop waits for the requests still open before it returns
/// anyway. Every client holds a GET /mcp stream open for as long as its session
/// lasts, so a stop that waited for them all would wait out the kubelet's
/// grace period (thirty seconds, the default the deployment keeps) and end in
/// SIGKILL, with the spans still queued for the collector lost. Ten seconds
/// leaves the rest of that period to the flush.
const DRAIN: std::time::Duration = std::time::Duration::from_secs(10);

/// Serve `app` on `listener` until `stop` resolves, then take no new
/// connections and give the open ones `drain` to finish before returning
/// anyway: a request that ends in time ends cleanly, and a stream that never
/// ends does not hold the stop open. Each connection has `header_read` to
/// send its request headers. The connections are accepted here rather than by
/// `axum::serve` for that bound: hyper applies it only once its connection
/// builder has a timer, and axum's never sets one.
async fn serve_until(
    listener: tokio::net::TcpListener,
    app: Router,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
    drain: Duration,
    header_read: Duration,
) -> Result<()> {
    use futures::FutureExt as _;
    use hyper_util::rt::{TokioIo, TokioTimer};
    use hyper_util::service::TowerToHyperService;
    use tower::{Service as _, ServiceExt as _};

    // With the peer's address on each request, so the routes that answer
    // without a token can budget each client ([`limit`]).
    let mut make = app.into_make_service_with_connect_info::<std::net::SocketAddr>();
    let mut http = hyper::server::conn::http1::Builder::new();
    http.timer(TokioTimer::new())
        .header_read_timeout(header_read);
    let http = Arc::new(http);
    // Every connection task waits on `stop_tx.closed()`, which resolves once
    // the one receiver, held here, is dropped at the stop. Every task holds a
    // clone of `open_rx`, so `open_tx.closed()` resolves once the last
    // connection has ended.
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(());
    let stop_tx = Arc::new(stop_tx);
    let (open_tx, open_rx) = tokio::sync::watch::channel(());
    let mut stop = std::pin::pin!(stop);
    loop {
        let (io, peer) = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok(accepted) => accepted,
                Err(e) => {
                    // An accept that fails (descriptors run out, a peer reset
                    // before it was taken) is not the end of serving.
                    eprintln!("antumbra-mcp: accept failed: {e}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            },
            () = &mut stop => break,
        };
        let app = match tower::ServiceExt::<std::net::SocketAddr>::ready(&mut make).await {
            Ok(ready) => match ready.call(peer).await {
                Ok(app) => app,
                Err(never) => match never {},
            },
            Err(never) => match never {},
        };
        let app = TowerToHyperService::new(
            app.map_request(|req: Request<hyper::body::Incoming>| req.map(Body::new)),
        );
        let http = http.clone();
        let stop_tx = stop_tx.clone();
        let open_rx = open_rx.clone();
        tokio::spawn(async move {
            let mut conn = std::pin::pin!(http.serve_connection(TokioIo::new(io), app));
            // Fused: once the stop has been seen, it is not seen again.
            let mut stopped = std::pin::pin!(stop_tx.closed().fuse());
            loop {
                tokio::select! {
                    ended = conn.as_mut() => {
                        if let Err(e) = ended {
                            tracing::debug!("connection from {peer} ended: {e}");
                        }
                        break;
                    }
                    () = &mut stopped => conn.as_mut().graceful_shutdown(),
                }
            }
            drop(open_rx);
        });
    }
    drop(stop_rx);
    drop(open_rx);
    eprintln!(
        "antumbra-mcp: stopping; open requests have {}s to finish",
        drain.as_secs()
    );
    tokio::select! {
        () = open_tx.closed() => {}
        () = tokio::time::sleep(drain) => eprintln!("antumbra-mcp: stopped with requests still open"),
    }
    Ok(())
}

/// Resolves on Ctrl-C, or on SIGTERM, which is how the kubelet stops the pod.
/// The server is PID 1 in its container, where a signal without a handler is
/// ignored, so a stop used to wait out the grace period and end in SIGKILL.
/// A signal that cannot be listened for is waited on forever rather than
/// taken as a stop.
async fn shutdown_signal() {
    let ctrl_c = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

/// Live propagation: watch the memory change feed and push each shared-memory
/// change to its recipients' open sessions. The feed and audience resolution run
/// over the one shared connection, so the resolution is serialized under the auth
/// lock in **owner** mode (it must see across tenants); the notification fan-out
/// touches no DB. The `LIVE` subscription is registered now, while the connection
/// is still the startup owner session (before any per-request signin).
///
/// `announced` is the store's own write announcements, on an embedded store
/// whose one connection cannot keep a LIVE query; `None` watches the server's
/// LIVE feed.
fn spawn_live_propagation(
    state: Arc<HttpState>,
    announced: Option<tokio::sync::mpsc::Receiver<antumbra_store::repo::sync::ChangeEvent>>,
) {
    tokio::spawn(async move {
        let feed = match announced {
            Some(feed) => {
                eprintln!("antumbra-mcp: live propagation following this server's memory writes");
                feed
            }
            None => match antumbra_store::repo::sync::watch_table(&state.store, "memory").await {
                Ok(feed) => {
                    eprintln!("antumbra-mcp: live propagation watching shared-memory changes");
                    feed
                }
                Err(e) => {
                    eprintln!("antumbra-mcp: live propagation disabled (watch failed): {e}");
                    return;
                }
            },
        };
        propagate(state, feed).await;
        // The feed only closes when the watch task ends (stream error/kill or the
        // connection dropping). Surface it: otherwise live propagation would stop
        // for every connected client with no trace.
        eprintln!("antumbra-mcp: live propagation stopped (memory change feed closed)");
    });
}

/// Push each change on `feed` to its recipients' open sessions, until the feed
/// closes.
async fn propagate(
    state: Arc<HttpState>,
    mut feed: tokio::sync::mpsc::Receiver<antumbra_store::repo::sync::ChangeEvent>,
) {
    while let Some(event) = feed.recv().await {
        // Return the shared connection to the owner view under the lock, then
        // resolve the audience OUTSIDE it: resolution only reads, on the
        // always-root `store`, so holding the lock across it would needlessly
        // serialize the watcher with every request.
        {
            let _guard = state.auth.lock().await;
            if state.store.signin_root().await.is_err() {
                continue; // could not return to owner view; skip this event
            }
        }
        let change = antumbra_sync::resolve_change(&state.store, &event).await;
        if let Some(change) = change {
            state.registry.notify(&change).await;
        }
    }
}

/// Whether this server can serve a request: one cheap read of the store, in
/// the owner's view, as a request's own first step is. The dashboard's page
/// is served from the binary and says nothing of the store, so a server whose
/// store had stopped answering looked well to a check that loaded it (#576).
/// It names no workspace and says nothing but well or not.
async fn healthz(State(state): State<Arc<HttpState>>) -> Response {
    let probe = TenantId::new("ws:healthz");
    match members::as_owner(&state, |store| async move {
        antumbra_store::repo::memory::count(&store, &probe).await
    })
    .await
    {
        Ok(_) => (StatusCode::OK, "ok").into_response(),
        Err(e) => {
            eprintln!("antumbra-mcp: /healthz: the store did not answer: {e}");
            (StatusCode::SERVICE_UNAVAILABLE, "store unreachable").into_response()
        }
    }
}

/// The `/mcp` router. Extracted so the auth boundary can be exercised with
/// `oneshot` (no socket) in tests.
///
/// Every request it serves opens a span, exported when the trace export is on
/// ([`crate::telemetry`]), except those [`traced`] leaves out.
fn router(state: Arc<HttpState>) -> Router {
    let request = state.limits.request;
    let app = Router::new()
        .route("/mcp", any(handle))
        .route("/mcp/call", post(handle_call))
        .route("/github/webhook", post(github::handle))
        .route("/healthz", axum::routing::get(healthz))
        .merge(console::routes())
        .merge(members::routes())
        .merge(devices::routes())
        .merge(join::routes())
        .merge(pool::routes())
        .merge(dashboard::routes())
        .merge(relics::routes())
        .merge(experts::routes())
        .with_state(state);
    bounded(app, request).layer(OtelAxumLayer::default().filter(traced))
}

/// `app` with every request given `request` to begin its response, and `408`
/// when it has not: the bound on a handler waiting on something that never
/// answers and on a body that arrives too slowly to be read. A response that
/// has begun is not cut: a stream's body runs for as long as it runs.
fn bounded(app: Router, request: Duration) -> Router {
    app.layer(tower_http::timeout::TimeoutLayer::with_status_code(
        StatusCode::REQUEST_TIMEOUT,
        request,
    ))
}

/// Whether a request gets a span: everything but what sits under the
/// dashboard's page, its script and style, which every page load fetches and
/// which would bury the page view they belong to, and the redirect to the page,
/// whose page view follows it. There is no health path to leave out: the
/// probes are TCP.
fn traced(path: &str) -> bool {
    !path.starts_with("/dashboard/")
}

async fn handle(State(state): State<Arc<HttpState>>, mut req: Request<Body>) -> Response {
    let header_val = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok());
    let access = match state.access_any(header_val) {
        Ok(access) => access,
        Err(e) => {
            // Log the reason server-side; the client only ever sees a generic 401.
            eprintln!("antumbra-mcp: rejected request: {e}");
            return unauthorized();
        }
    };
    let limit = match state.limit_of(&access).await {
        Ok(limit) => limit,
        Err(e) => return init_failed(&e),
    };
    let identity = access.identity;
    if let Some(limit) = limit {
        // The stream carries word of memories as they change, which is no tool.
        if req.method() == axum::http::Method::GET {
            return StatusCode::METHOD_NOT_ALLOWED.into_response();
        }
        req.extensions_mut().insert(limit);
    }

    let sessions = match state.service_for(&identity).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "antumbra-mcp: session init failed for {}/{}: {e}",
                identity.tenant, identity.user
            );
            return init_failed(&e);
        }
    };

    // A tool call this request carries runs on the session's task, after this
    // request has been answered, so a bind of the shared connection here would
    // not cover it: the call binds the connection for itself when it runs
    // ([`McpServer::bound`]). The trace rides along so the call's span joins
    // this request's.
    req.extensions_mut()
        .insert(crate::telemetry::RequestTrace::current());

    // A POST that names no session opens one: the one request the identity's
    // bound applies to. The admission lock is held from the count to the
    // open, so two arriving at the bound cannot both pass it; rmcp answers an
    // open as soon as the session exists, so it is held briefly.
    let opens =
        req.method() == axum::http::Method::POST && !req.headers().contains_key(SESSION_HEADER);
    let _admitted = if opens {
        Some(sessions.admission.lock().await)
    } else {
        None
    };
    if opens {
        let open = sessions.manager.sessions.read().await.len();
        if open >= state.limits.sessions_per_identity {
            eprintln!(
                "antumbra-mcp: {}/{} has {open} sessions open; another refused",
                identity.tenant, identity.user
            );
            return too_many_sessions(req, open, &state.limits).await;
        }
    }
    // rmcp returns its own boxed body; rewrap it as an axum body.
    let (parts, body) = sessions.service.handle(req).await.into_parts();
    Response::from_parts(parts, Body::new(body))
}

impl HttpState {
    /// The request's verified token and role, refused as well when its id is
    /// on the denylist: a token on a lost or shared machine is ended by
    /// `antumbra revoke-token`, and every networked server refuses it within
    /// [`revocation::REFRESH`]. Every route that takes a token comes through
    /// here. What comes back may be limited to some tools ([`Access::only`]).
    fn access_any(&self, header: Option<&str>) -> Result<Access, AuthError> {
        let access = self.verifier.verify_header_access(header)?;
        if let Some(jti) = &access.jti {
            // A poisoned lock holds a whole set: nothing writes it in two steps.
            let revoked = self
                .revoked
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if revoked.contains(jti) {
                return Err(AuthError::Invalid("token revoked".into()));
            }
        }
        // A member removed from their workspace holds a token that is still
        // signed and unexpired: it is refused here, on every route.
        let removed = self
            .removed
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pair = (access.identity.tenant.clone(), access.identity.user.clone());
        if removed.contains(&pair) {
            return Err(AuthError::Invalid("removed from this workspace".into()));
        }
        drop(removed);
        Ok(access)
    }

    /// Note on this server, at once, that a member was removed (`gone`) or
    /// let back in: the next refresh reads the same from the store.
    fn forget_member(&self, pair: (String, String), gone: bool) {
        let mut removed = self
            .removed
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if gone {
            removed.insert(pair);
        } else {
            removed.remove(&pair);
        }
    }

    /// [`Self::access_any`], for a full token alone. A route that knows
    /// nothing of limited tokens refuses them by asking here.
    fn access_of(&self, header: Option<&str>) -> Result<Access, AuthError> {
        self.access_any(header)?.whole()
    }

    /// [`Self::access_of`], as the identity alone.
    fn identity_of(&self, header: Option<&str>) -> Result<Identity, AuthError> {
        self.access_of(header).map(|a| a.identity)
    }

    /// The tools a limited token may call, and its user made a guest
    /// ([`antumbra_store::repo::principal::provision_guest`]); `None` for a
    /// full token. Called before the identity's server is built, which would
    /// make the user a member.
    async fn limit_of(&self, access: &Access) -> Result<Option<crate::server::Limited>> {
        let Some(only) = &access.only else {
            return Ok(None);
        };
        let identity = &access.identity;
        if !self.guests.lock().await.contains(identity) {
            use antumbra_store::repo::principal;
            let tenant = TenantId::new(&identity.tenant);
            let user = UserId::new(&identity.user);
            let _guard = self.auth.lock().await;
            self.store.signin_root().await?;
            if self.members_only && !principal::is_member(&self.store, &tenant, &user).await? {
                return Err(antumbra_core::AntumbraError::rejected(
                    "this server serves only members, and a limited token is none",
                )
                .into());
            }
            let inbox = crate::default_compartment_of(&tenant, &user);
            crate::free_to_use(&self.store, &inbox, &user).await?;
            principal::provision_guest(&self.store, &tenant, &user).await?;
            self.guests.lock().await.insert(identity.clone());
        }
        Ok(Some(crate::server::Limited(
            crate::profile::ToolProfile::only(only),
        )))
    }

    /// Get (or first-time provision) the MCP service for an identity, with the
    /// manager of its sessions. All services share the one `store`; only
    /// their provenance fields differ.
    async fn service_for(&self, identity: &Identity) -> Result<IdentitySessions> {
        if let Some(s) = self.sessions.lock().await.get(identity) {
            return Ok(s.clone());
        }
        // The SSE service registers each session's peer for live propagation.
        let mcp = self
            .mcp_for(identity)
            .instrument(crate::telemetry::session_stage("session build"))
            .await?
            .with_registry(self.registry.clone());
        // A session that carries no message for `session_idle` is closed by
        // its own worker, and rmcp drops it from the manager when the worker
        // ends, so the manager holds the identity's live sessions and no others.
        let mut manager = LocalSessionManager::default();
        manager.session_config.keep_alive = Some(self.limits.session_idle);
        let manager = Arc::new(manager);
        // The factory clones the (store-sharing) server for each MCP exchange.
        let service =
            StreamableHttpService::new(move || Ok(mcp.clone()), manager.clone(), server_config());
        let sessions = IdentitySessions {
            service,
            manager,
            admission: Arc::new(Mutex::new(())),
        };
        self.sessions
            .lock()
            .await
            .insert(identity.clone(), sessions.clone());
        Ok(sessions)
    }

    /// The REST shim's server for an identity, built (and the identity
    /// provisioned) on its first call and reused after, as the SSE path reuses
    /// its service. Two first calls racing both build; provisioning is
    /// idempotent, and the later one is kept.
    async fn rest_server_for(&self, identity: &Identity) -> Result<McpServer> {
        if let Some(s) = self.servers.lock().await.get(identity) {
            return Ok(s.clone());
        }
        let mcp = self
            .mcp_for(identity)
            .instrument(crate::telemetry::session_stage("session build"))
            .await?;
        self.servers
            .lock()
            .await
            .insert(identity.clone(), mcp.clone());
        Ok(mcp)
    }

    /// Provision (owner-side) and build the per-identity [`McpServer`]: the base
    /// the JSON-RPC SSE service wraps, and the one the REST `/mcp/call` shim drives
    /// directly. Its tools run on the SCOPED serving connection so the engine ACL
    /// is enforced per request (not the root `store`, which would bypass it on a
    /// remote).
    async fn mcp_for(&self, identity: &Identity) -> Result<McpServer> {
        let tenant = TenantId::new(&identity.tenant);
        let user = UserId::new(&identity.user);
        // Provision owner-side (principal + default compartment), under the auth
        // lock in owner mode so it never races a signed-in request. The wait
        // for the lock and the work done holding it are traced apart: a first
        // call held up behind the chunker or the keeper shows as the wait.
        let (default_compartment, guest, embedder) = {
            let _guard = self
                .auth
                .lock()
                .instrument(crate::telemetry::session_stage("session auth wait"))
                .await;
            async {
                self.store.signin_root().await?;
                // A server that serves only members provisions no one: a
                // signed token is not a membership there.
                if self.members_only
                    && !antumbra_store::repo::principal::is_member(&self.store, &tenant, &user)
                        .await?
                {
                    return Err(antumbra_core::AntumbraError::rejected(
                        "you are not a member of this workspace; ask one of its admins for a join code",
                    )
                    .into());
                }
                let dc = crate::provision_identity(&self.store, &tenant, &user).await?;
                let guest =
                    antumbra_store::repo::principal::is_guest(&self.store, &tenant, &user).await?;
                // This machine is a node in that user's fabric. A hosted server is
                // not "nobody's machine": the agent's recall and store really are
                // happening here, and if this box can train then it is where that
                // user's genesis belongs. Registered once per identity, because
                // both callers of `mcp_for` cache what it builds per identity
                // (`service_for`, `rest_server_for`).
                //
                // Written as owner rather than under the user's record session,
                // like the principal and the default compartment either side of
                // it: DEVICE_PERMS exists to stop one *member* re-roling another
                // member's machine, and the owner provisioning on behalf of the
                // identity it just created is the same act as the two around it.
                crate::register_node(&self.store, &tenant, &user, &self.host).await;
                // Resolve the workspace's embedder under the owner connection.
                let emb = self.embedder_for(&tenant).await;
                anyhow::Ok((dc, guest, emb))
            }
            .instrument(crate::telemetry::session_stage("session provision"))
            .await?
        };
        // The connection the tools run on: the identity's dedicated serving
        // connection on a remote (signed in once, reused, no per-request lock), or
        // the shared `store` on embedded (a request signs it in per call; `bind`).
        let (conn, keeper) = self
            .serving_conn(identity, &tenant, &user, guest)
            .instrument(crate::telemetry::session_stage("session connect"))
            .await?;
        let mut mcp = McpServer::new(
            conn,
            embedder,
            tenant,
            user,
            self.host.clone(),
            default_compartment,
            self.serve.clone(),
        )
        .for_guest(guest);
        if let Some(keeper) = keeper {
            mcp = mcp.with_session_keeper(keeper);
        }
        // Embedded: the tools share one connection with every other identity
        // and the owner-side work, so each call binds it under the same lock.
        if matches!(self.serving, Serving::Shared(_)) {
            mcp = mcp.with_shared_bind(self.auth.clone());
        }
        if let Some(threshold) = self.auto_propose {
            mcp = mcp.with_auto_propose(threshold);
        }
        if let Some(reranker) = self.reranker.clone() {
            mcp = mcp.with_reranker(reranker);
        }
        if let Some(decider) = self.decider.clone() {
            mcp = mcp.with_decider(decider);
        }
        if let Some(archive) = self.copal.clone() {
            mcp = mcp.with_copal_archive(archive);
        }
        if let Some(source) = self.source.clone() {
            mcp = mcp.with_expert_source(source);
        }
        if let Some(profile) = self.profile.clone() {
            mcp = mcp.with_tool_profile(profile);
        }
        Ok(mcp.with_steward(self.steward.clone()))
    }

    /// The scoped connection an identity's tools run on, with its session keeper
    /// on a remote. Embedded: the shared `store` (a request binds it via
    /// [`HttpState::bind`]; no keeper, the bind signs in per request). Remote: the
    /// identity's own credential-less connection, created + record-signed once and
    /// cached, then reused across that identity's concurrent requests, its keeper
    /// re-signing it in before the store's session duration runs out.
    async fn serving_conn(
        &self,
        identity: &Identity,
        tenant: &TenantId,
        user: &UserId,
        guest: bool,
    ) -> Result<(Store, Option<Arc<crate::session::SessionKeeper>>)> {
        let (url, conns) = match &self.serving {
            Serving::Shared(conn) => return Ok((Store::clone(conn), None)),
            Serving::PerIdentity { url, conns } => (url, conns),
        };
        if let Some(keeper) = conns.lock().await.get(identity) {
            return Ok((keeper.store().clone(), Some(keeper.clone())));
        }
        // The principal was just provisioned on `store`; a fresh connection's
        // signin can briefly not see it (the cold-start race), so verify with a
        // cheap authed read and retry with backoff before caching.
        let conn = crate::connect_serving(url).await?;
        let mut attempt = 0u64;
        loop {
            conn.signin_as(tenant, user, guest).await?;
            match warmup_probe(&conn, tenant).await {
                Ok(()) => break,
                Err(e) if attempt < 3 && is_cold_auth_race_msg(&e.to_string()) => {
                    attempt += 1;
                    tokio::time::sleep(std::time::Duration::from_millis(150 * attempt)).await;
                }
                Err(e) => return Err(e),
            }
        }
        let keeper =
            crate::session::SessionKeeper::new(conn.clone(), tenant.clone(), user.clone(), guest);
        conns.lock().await.insert(identity.clone(), keeper.clone());
        Ok((conn, Some(keeper)))
    }

    /// Bind the scoped serving connection to `identity` for work a handler does
    /// inline, in the request's own span (the console's snapshot, a relic
    /// export). Embedded: sign the shared connection in under `auth` and return
    /// the guard to hold across that work. Remote: the identity's own
    /// connection is already signed in, so return `None` -- the work runs with
    /// no lock. A tool call does not use this: it runs after its request has
    /// been answered, and binds for itself ([`McpServer::bound`]).
    async fn bind(&self, identity: &Identity) -> Result<Option<tokio::sync::MutexGuard<'_, ()>>> {
        match &self.serving {
            Serving::Shared(conn) => {
                let guard = self.auth.lock().await;
                conn.signin(
                    &TenantId::new(&identity.tenant),
                    &UserId::new(&identity.user),
                )
                .await?;
                Ok(Some(guard))
            }
            Serving::PerIdentity { .. } => Ok(None),
        }
    }

    /// Resolve a workspace's embedder: its own configured endpoint
    /// when set, else the server default. Cached per tenant after the first
    /// resolution; a config read error falls back to the default rather than
    /// failing the session. The caller holds the auth lock in owner mode, so the
    /// (tenant-scoped) config row is read on the owner connection.
    async fn embedder_for(&self, tenant: &TenantId) -> Arc<dyn Embedder> {
        let key = tenant.as_str().to_string();
        if let Some(e) = self.embedders.lock().await.get(&key) {
            return e.clone();
        }
        let resolved = match antumbra_store::repo::embedder_config::get(&self.store, tenant).await {
            Ok(Some(cfg)) => Arc::new(antumbra_embed::HttpEmbedder::new_with_dim(
                cfg.url,
                cfg.model,
                cfg.api_key,
                cfg.source_dim,
            )) as Arc<dyn Embedder>,
            Ok(None) => self.embedder.clone(),
            Err(e) => {
                eprintln!(
                    "antumbra-mcp: embedder config read failed for {key}: {e}; using default"
                );
                self.embedder.clone()
            }
        };
        self.embedders.lock().await.insert(key, resolved.clone());
        resolved
    }
}

fn server_config() -> StreamableHttpServerConfig {
    StreamableHttpServerConfig::default()
        // Stateful (SSE) mode: required for the client's GET stream that carries
        // server-initiated notifications (live propagation). The auth lock is
        // still only held while `handle` builds each response -- the GET stream
        // does no DB work and streams *after* the handler returns -- so the lock
        // never spans the stream (the runtime-surface concern does not apply: an SSE
        // stream is MCP transport state, it does not hold the DB connection).
        // rmcp 3 renamed stateful mode: sessions are "legacy" per SEP-2567
        // (protocol 2026-07-28 drops them), but the GET/SSE push this server's
        // live propagation rides exists only under session mode, so legacy
        // session mode stays on until live propagation moves to the new
        // protocol's push.
        .with_legacy_session_mode(true)
        .with_json_response(false)
        // The JWT is the access guard, so we do not restrict by `Host` (the
        // default loopback-only allowlist would refuse LAN clients). DNS-rebinding
        // is moot: every request re-proves identity with a bearer token, there is
        // no ambient-authority cookie or session.
        .disable_allowed_hosts()
}

fn unauthorized() -> Response {
    (StatusCode::UNAUTHORIZED, "invalid or missing bearer token").into_response()
}

/// The answer to an `initialize` past its identity's bound: `429` carrying
/// the JSON-RPC error a client shows, which names the bound and the two ways
/// past it. The request's own id rides back on it when the body is a request.
async fn too_many_sessions(req: Request<Body>, open: usize, limits: &Limits) -> Response {
    let id = axum::body::to_bytes(req.into_body(), 64 * 1024)
        .await
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|body| body.get("id").cloned())
        .unwrap_or(serde_json::Value::Null);
    let idle = limits.session_idle.as_secs();
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(header::RETRY_AFTER, idle.to_string())],
        Json(serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32000,
                "message": format!(
                    "{open} sessions are open for this identity, the most it may hold ({}): \
                     close one with DELETE /mcp and its Mcp-Session-Id, or wait for an idle \
                     one to close ({idle} s without a message)",
                    limits.sessions_per_identity
                ),
            }
        })),
    )
        .into_response()
}

fn internal_error() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "session initialization failed",
    )
        .into_response()
}

/// A session that could not be built: refused with the reason when the
/// identity itself was refused, as a user id that belongs to another
/// workspace is, and an internal error otherwise.
fn init_failed(e: &anyhow::Error) -> Response {
    match e.downcast_ref::<antumbra_core::AntumbraError>() {
        Some(refusal) if refusal.is_rejection() => (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": refusal.to_string() })),
        )
            .into_response(),
        _ => internal_error(),
    }
}

fn bad_request(msg: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({ "error": msg })),
    )
        .into_response()
}

/// The header a client names its machine in (#193): its `ANTUMBRA_HOST_ID`,
/// which the `antumbra-mcp-headers` helper sends on the agent's connection.
/// Without it the server cannot tell two machines apart: they may share an
/// identity and a token, and a hosted server's own name is the hub's.
pub(crate) const DEVICE_HEADER: &str = "x-antumbra-host";

/// The machine a request names, checked and normalized
/// ([`crate::server::machine_name`]), or `None` when it names none. A value
/// that is not a machine's name is said on stderr and stamps nothing: the
/// header is provenance, so getting it wrong costs the stamp and never the
/// call.
pub(crate) fn caller_device(headers: &axum::http::HeaderMap) -> Option<String> {
    let raw = headers.get(DEVICE_HEADER)?;
    let named = raw.to_str().ok().and_then(crate::server::machine_name);
    if named.is_none() {
        eprintln!(
            "antumbra-mcp: ignored {DEVICE_HEADER} {raw:?}: not one machine's name; \
             the server's own name stamps this call"
        );
    }
    named
}

/// The header a client names the coding agent it carries in: the bridge's
/// `--agent`, which `antumbra setup` writes into each agent's config.
pub(crate) const AGENT_HEADER: &str = "x-antumbra-agent";

/// The coding agent a request names ([`AGENT_HEADER`]), normalized
/// ([`antumbra_core::agent::normalize`]), or `None` when it names none. Like
/// the machine's name, it is provenance: a value that is not an agent's name
/// is said on stderr and stamps nothing, and the call goes on.
pub(crate) fn caller_agent(headers: &axum::http::HeaderMap) -> Option<String> {
    let raw = headers.get(AGENT_HEADER)?;
    let named = raw.to_str().ok().and_then(antumbra_core::agent::normalize);
    if named.is_none() {
        eprintln!("antumbra-mcp: ignored {AGENT_HEADER} {raw:?}: not an agent's name");
    }
    named
}

/// The header a connection asks for fewer tools in: `agent`, or tool names,
/// as `--tools` reads them. An agent's connection sends it (setup's headers
/// helper, the bridge), so a coding session is advertised what a session
/// needs while the dashboard and the CLI, which send none, keep every tool
/// the server serves. It narrows what the server serves and never widens it.
pub(crate) const TOOLS_HEADER: &str = "x-antumbra-tools";

/// What a request asks to be given ([`TOOLS_HEADER`]), or `None` for
/// everything the server serves.
pub(crate) fn caller_tools(headers: &axum::http::HeaderMap) -> Option<crate::profile::ToolProfile> {
    static KNOWN: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let spec = headers.get(TOOLS_HEADER)?.to_str().ok()?;
    crate::profile::ToolProfile::asked(
        spec,
        KNOWN.get_or_init(crate::server::McpServer::all_tool_names),
    )
}

/// The body of a `POST /mcp/call`: a tool name and its arguments.
#[derive(serde::Deserialize)]
struct RestCall {
    tool: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

/// A cheap authed SELECT confirming a serving connection's record session is
/// live: a scoped session returns `Ok(None)`; a cold/unscoped one errors with the
/// "anonymous / not enough permissions" message.
async fn warmup_probe(conn: &Store, tenant: &TenantId) -> Result<()> {
    antumbra_store::repo::memory::get(
        conn,
        tenant,
        &antumbra_core::MemoryId::new("memory:__warmup__"),
    )
    .await?;
    Ok(())
}

/// True for the transient "anonymous / not enough permissions" a freshly
/// established serving connection can return before a just-provisioned principal
/// is visible to it; a retry after a short backoff clears it.
fn is_cold_auth_race_msg(msg: &str) -> bool {
    msg.contains("Anonymous access") || msg.contains("Not enough permissions")
}

/// The largest `/mcp/call` body read. A relic's page may be 2 MiB of HTML, and
/// JSON escaping (quotes, backslashes, newlines) grows it, so the ceiling sits
/// above that; a knowledge document rides the same way. It was 64 KiB, which
/// refused any page or document past roughly 60 KB. The body is read only
/// after the token is verified.
const MAX_CALL_BODY: usize = 4 * 1024 * 1024;

/// REST convenience surface: `POST /mcp/call {tool, arguments}` returns the
/// tool's JSON result, so a one-shot client (a lifecycle hook fetching bootstrap
/// context) can call a tool without the JSON-RPC initialize -> tools/call
/// handshake. Same JWT auth and scoped-connection engine ACL as `/mcp` -- a thin
/// transport over the identical tools, not a second authority.
async fn handle_call(State(state): State<Arc<HttpState>>, req: Request<Body>) -> Response {
    let header_val = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok());
    let access = match state.access_any(header_val) {
        Ok(access) => access,
        Err(e) => {
            eprintln!("antumbra-mcp: rejected /mcp/call: {e}");
            return unauthorized();
        }
    };
    let limit = match state.limit_of(&access).await {
        Ok(limit) => limit,
        Err(e) => return init_failed(&e),
    };
    let identity = access.identity;
    // Read per request: the identity's server is shared by every machine that
    // holds its token.
    let device = caller_device(req.headers());
    let agent = caller_agent(req.headers());
    let asked = caller_tools(req.headers());

    let body = match axum::body::to_bytes(req.into_body(), MAX_CALL_BODY).await {
        Ok(b) => b,
        Err(_) => return bad_request("request body unreadable or too large"),
    };
    let call: RestCall = match serde_json::from_slice(&body) {
        Ok(c) => c,
        Err(e) => return bad_request(&format!("invalid JSON body: {e}")),
    };

    // The identity's server, provisioned and built on its first call (its
    // dedicated serving connection is created and warmed then on a remote,
    // retrying the cold-start race once per identity rather than per request).
    let mcp = match state.rest_server_for(&identity).await {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "antumbra-mcp: /mcp/call init failed for {}/{}: {e}",
                identity.tenant, identity.user
            );
            return init_failed(&e);
        }
    };
    let mcp = match device {
        Some(device) => mcp.called_from(device),
        None => mcp,
    };
    let mcp = match agent {
        Some(agent) => mcp.called_through(agent),
        None => mcp,
    };
    let mcp = match asked {
        Some(asked) => mcp.given_only(&asked),
        None => mcp,
    };
    let mcp = match limit {
        Some(limit) => mcp.limited_to(&limit),
        None => mcp,
    };
    // Dispatch. The call binds its connection for itself: embedded, it takes
    // the lock and signs the shared connection in, held across the call;
    // remote, the identity's own connection is already signed in and the call
    // runs with no lock ([`McpServer::bound`]).
    let result = mcp.call_tool(&call.tool, call.arguments).await;

    match result {
        Ok(value) => Json(value).into_response(),
        // A tool error (unknown tool, bad arguments, not found) is the caller's
        // fault -> 400 with the tool's message; auth/ACL failures returned above.
        Err(e) => bad_request(e.message.as_ref()),
    }
}

/// Note this server's own machine up, now and every
/// [`crate::server::SEEN_EVERY`]: the device rows it wrote for its own
/// machine are otherwise as old as its start, though it has answered since
/// (#597). Only rows a server wrote move; a session's row for a machine of
/// the same name is that session's to move.
fn spawn_own_heartbeat(state: Arc<HttpState>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(crate::server::SEEN_EVERY);
        loop {
            tick.tick().await;
            note_own_machine_up(&state).await;
        }
    });
}

/// One beat of [`spawn_own_heartbeat`]. A failure is said and waits for the
/// next beat.
async fn note_own_machine_up(state: &HttpState) {
    let _guard = state.auth.lock().await;
    let noted = async {
        state.store.signin_root().await?;
        antumbra_store::repo::device::saw_server(&state.store, &state.host, chrono::Utc::now())
            .await
    }
    .await;
    if let Err(e) = noted {
        eprintln!("antumbra-mcp: could not note this server's machine up: {e}");
    }
}

#[cfg(test)]
mod tests;
