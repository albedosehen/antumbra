//! The copal document-of-record archive: on ingest, a knowledge document's
//! ORIGINAL content is uploaded to a copal file service (content-addressed,
//! versioned, sealed at rest) before its chunks are stored, and every chunk
//! carries the archived file's id + digest back to it. Without this, ingest
//! keeps only the chunks -- recall works, but the original bytes are gone.
//!
//! Two calls against copal's REST face: `POST {base}/v1/files` creates (or,
//! replayed, returns) the file record, then `PUT {base}/v1/files/{id}/content`
//! uploads the raw bytes and answers with the content digest. The create
//! carries an idempotency key derived from (workspace, title), so re-ingesting
//! the same title *revisions* the same copal file instead of littering a new
//! record per ingest. The upload declares the bytes' sha256 in
//! `x-copal-digest`, so copal refuses bytes that are not the ones hashed here,
//! and a replayed record that already holds exactly these bytes is not
//! uploaded again, since copal would add a version for identical content.
//!
//! Tenancy is a deployment choice ([`CopalTenancy`]), two axes with two
//! answers each. *Which copal tenant?* Per-workspace (each antumbra workspace
//! is a full copal tenant: its own quotas, listings, and search scopes, with
//! cross-tenant reads refusing at copal's own boundary) or shared (every
//! workspace under one). *How does a call prove it?* Copal's `header` auth
//! mode trusts `x-copal-tenant` as the identity; its deployed `keys` mode
//! binds the tenant to a `ck1` bearer credential and ignores what a header
//! claims. The four shapes:
//!
//! - [`CopalTenancy::PerWorkspace`] (the default): the workspace rides the
//!   `x-copal-tenant` header. Header auth mode.
//! - [`CopalTenancy::Shared`] (`--copal-tenant`): one configured tenant rides
//!   the header. Header auth mode.
//! - [`CopalTenancy::PerWorkspaceKeys`] (`--copal-keys`, a JSON file mapping
//!   workspace to `ck1` key): each workspace authenticates with its own
//!   credential, so per-workspace tenancy survives copal's keys-mode upgrade.
//!   A workspace with no key FAILS its ingest (fail closed, like every other
//!   fault here) rather than silently landing in someone else's tenant.
//! - [`CopalTenancy::SharedKey`] (`--copal-key`): one credential, one tenant
//!   (the key's own). Keys auth mode.
//!
//! In EVERY mode the idempotency key and archived path derive from the
//! *(workspace, title)* pair, so two workspaces ingesting the same title can
//! never revision each other's document of record -- under a shared tenant
//! that derivation is the isolation; under per-workspace tenancy copal's
//! boundary isolates again above it -- and a deployment moving between modes
//! never re-identifies a document.
//!
//! The irreducible network calls are isolated behind [`CopalTransport`] (the
//! same seam the embedder uses), so the request shaping, response parsing, and
//! ordering are mock-tested offline. The address, tenancy, and credentials are
//! **operator-configured**; the only request-derived value is the workspace
//! tenant, which comes from the session's verified identity (never from tool
//! arguments) and is refused as a header unless it is a plain printable-ASCII
//! token. Keys ride the `Authorization` header (never the URL, never logged;
//! [`CopalCredential`]'s `Debug` redacts them), and the URL is never
//! request-derived, so this is not an SSRF sink.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Value};

use antumbra_core::{AntumbraError, Result};

#[cfg(feature = "clap")]
pub mod args;
mod transport;

/// How one request proves its copal tenant: the `x-copal-tenant` header
/// (copal's `header` auth mode, where the header IS the identity) or a `ck1`
/// bearer key (its deployed `keys` mode, where the tenant comes out of the
/// credential and no header can name one).
#[derive(Clone, PartialEq, Eq)]
pub enum CopalCredential {
    /// `x-copal-tenant: <tenant>` -- header auth mode.
    Tenant(String),
    /// `Authorization: Bearer <ck1 key>` -- keys auth mode.
    Bearer(String),
}

/// Redacts the bearer secret: a credential in a panic message, an error chain,
/// or a debug log must never be a credential leak (the `HttpEmbedder` rule,
/// enforced here by construction instead of by omitting `Debug`, because the
/// tests assert on recorded credentials).
impl std::fmt::Debug for CopalCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CopalCredential::Tenant(t) => f.debug_tuple("Tenant").field(t).finish(),
            CopalCredential::Bearer(_) => f.debug_tuple("Bearer").field(&"<redacted>").finish(),
        }
    }
}

/// The network operations an archive performs: POST a JSON body (create the
/// file record), PUT raw bytes (upload the content, declaring their sha256
/// `digest` for copal to verify), and GET raw bytes (read a file back, which
/// is how a relic is exported), each authenticated by a [`CopalCredential`].
/// Behind a trait so the archive's logic is testable without a socket.
pub trait CopalTransport: Send + Sync {
    fn post_json(&self, url: &str, credential: &CopalCredential, body: &Value) -> Result<Value>;
    fn put_bytes(
        &self,
        url: &str,
        credential: &CopalCredential,
        content_type: &str,
        digest: &str,
        body: &[u8],
    ) -> Result<Value>;
    /// The body at `url`, refused when it is longer than `limit` bytes. A
    /// transport that only archives need not read, so the default refuses.
    fn get_bytes(&self, url: &str, credential: &CopalCredential, limit: u64) -> Result<Vec<u8>> {
        let _ = (url, credential, limit);
        Err(AntumbraError::other(
            "this copal transport cannot read files",
        ))
    }
    /// [`Self::put_bytes`] for a file that may be large, such as an adapter. A
    /// transport that bounds how long a call may take gives this one a budget
    /// of its own, so the bound that makes a dead copal fail fast does not cut
    /// off a large upload on a slow link. By default, the same call.
    fn put_file(
        &self,
        url: &str,
        credential: &CopalCredential,
        content_type: &str,
        digest: &str,
        body: &[u8],
    ) -> Result<Value> {
        self.put_bytes(url, credential, content_type, digest, body)
    }
    /// [`Self::get_bytes`] for a file that may be large, on the budget
    /// [`Self::put_file`] has. By default, the same call.
    fn get_file(&self, url: &str, credential: &CopalCredential, limit: u64) -> Result<Vec<u8>> {
        self.get_bytes(url, credential, limit)
    }
}

/// The sha256 of `bytes` as copal writes a content digest: 64 lowercase hex
/// characters.
pub fn content_digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// What the archive hands back for a stored document: enough for every chunk
/// to name its document of record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchivedDocument {
    /// The copal file id the original content lives under.
    pub file_id: String,
    /// The content digest copal computed for the uploaded bytes.
    pub digest: String,
}

/// Whose copal tenant an archived document lands in, and how a call proves it
/// (see the module docs for the four shapes). The archive identity
/// (idempotency key + path) derives from the workspace in every mode; tenancy
/// decides only the boundary the file lives inside and the credential on the
/// wire. No `Debug`: two variants carry `ck1` secrets.
pub enum CopalTenancy {
    /// Each antumbra workspace IS its own copal tenant: the workspace tenant
    /// rides the `x-copal-tenant` header, so quotas, listings, and search
    /// scope per workspace and copal's own tenant boundary isolates them.
    /// Needs copal's header auth mode (the header is the trusted identity
    /// there).
    PerWorkspace,
    /// Every workspace lands under this one configured copal tenant, named by
    /// the header. Header auth mode.
    Shared(String),
    /// Each antumbra workspace authenticates with its own `ck1` bearer key
    /// (the map is workspace -> key), so per-workspace tenancy holds under
    /// copal's deployed `keys` auth mode, where the tenant is bound to the
    /// credential. Loaded once at startup (`--copal-keys`); restart to pick up
    /// keys minted afterward, like the serving engine picks up experts. A
    /// workspace absent from the map fails its ingest, closed.
    PerWorkspaceKeys(HashMap<String, String>),
    /// One `ck1` bearer key for every workspace: shared tenancy under keys
    /// auth mode -- the tenant is whichever one the key is bound to.
    SharedKey(String),
}

/// Archives ingested documents to a copal file service (the document of
/// record). One instance per server, operator-configured; absent, ingest
/// behaves exactly as before it existed.
pub struct CopalArchive {
    /// The normalized URL base (`http://host:port` or the full base as given).
    base: String,
    /// Which copal tenant receives each document (see [`CopalTenancy`]).
    tenancy: CopalTenancy,
    transport: Arc<dyn CopalTransport>,
    /// The origin copal's render listener answers on (`COPAL_RENDER_ORIGIN`
    /// on copal's side), where relics are displayed. `None` = relics cannot
    /// be shown, so they cannot be published either.
    render_origin: Option<String>,
}

/// A short-lived address that displays one copal file on the render origin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderLink {
    pub url: String,
    pub expires_at: Option<String>,
}

impl CopalArchive {
    /// Point at `addr` -- a bare `host:port` (given `http://` for this
    /// machine, `https://` elsewhere) or a full URL base (used as-is) --
    /// landing documents per `tenancy`.
    pub fn new(addr: &str, tenancy: CopalTenancy) -> Self {
        Self::with_transport(addr, tenancy, Arc::new(transport::UreqTransport::new()))
    }

    /// As [`Self::new`] with an explicit transport: the test seam, and how any
    /// crate that ingests fakes copal in its own tests.
    pub fn with_transport(
        addr: &str,
        tenancy: CopalTenancy,
        transport: Arc<dyn CopalTransport>,
    ) -> Self {
        Self {
            base: normalize_base(addr),
            tenancy,
            transport,
            render_origin: None,
        }
    }

    /// Name the origin copal's render listener answers on, where relics are
    /// displayed. A trailing slash is dropped.
    pub fn with_render_origin(mut self, origin: Option<String>) -> Self {
        self.render_origin = origin.map(|o| o.trim_end_matches('/').to_string());
        self
    }

    /// Whether the archive is told the tenant in a request header it trusts as
    /// given (copal's header auth mode: [`CopalTenancy::PerWorkspace`] and
    /// [`CopalTenancy::Shared`]), so isolation between workspaces at the
    /// archive rests on the network path alone. The keyed modes prove the
    /// tenant with a credential instead.
    pub fn trusts_headers(&self) -> bool {
        matches!(
            self.tenancy,
            CopalTenancy::PerWorkspace | CopalTenancy::Shared(_)
        )
    }

    /// The render origin, when one is configured.
    pub fn render_origin(&self) -> Option<&str> {
        self.render_origin.as_deref()
    }

    /// How a call for `workspace` proves its copal tenant (see
    /// [`CopalTenancy`]). Fails, closed, for a workspace with no key under
    /// [`CopalTenancy::PerWorkspaceKeys`] or one that cannot be a header.
    fn credential(&self, workspace: &str) -> Result<CopalCredential> {
        Ok(match &self.tenancy {
            CopalTenancy::Shared(t) => CopalCredential::Tenant(t.clone()),
            CopalTenancy::PerWorkspace => {
                // The workspace becomes an HTTP header value here. Session
                // identities are verified upstream, but a header is a syntax,
                // not just a trust question: refuse anything that is not a
                // plain printable-ASCII token rather than hand the HTTP layer
                // a value it would reject (or worse, split) mid-ingest.
                if workspace.is_empty() || !workspace.bytes().all(|b| b.is_ascii_graphic()) {
                    return Err(AntumbraError::other(format!(
                        "workspace {workspace:?} cannot be presented as a copal tenant"
                    )));
                }
                CopalCredential::Tenant(copal_tenant_name(workspace))
            }
            CopalTenancy::SharedKey(key) => CopalCredential::Bearer(key.clone()),
            CopalTenancy::PerWorkspaceKeys(keys) => {
                let key = keys.get(workspace).ok_or_else(|| {
                    AntumbraError::other(format!(
                        "no copal key is configured for workspace {workspace} \
                         (mint one and add it to --copal-keys, then restart)"
                    ))
                })?;
                CopalCredential::Bearer(key.clone())
            }
        })
    }

    /// Store one version of a relic: a new copal file at
    /// `relics/<slug>/v<number>.html`, `public` or `private`. The create is
    /// idempotent per (workspace, slug, number), so a publish retried after a
    /// failure replays the same file instead of adding a second.
    ///
    /// A first version's key has its owner too. Its publisher may not know that
    /// the slug is taken by a page they cannot see: theirs is then another file
    /// at a path in use, which copal refuses, and not a new text for the page
    /// that is there. Whoever publishes a later version owns the relic, so its
    /// key is as it was before 0.6.2, and a publish that failed then is retried.
    #[allow(clippy::too_many_arguments)]
    pub async fn put_relic(
        &self,
        workspace: &str,
        owner: &str,
        slug: &str,
        number: u32,
        title: &str,
        html: &str,
        public: bool,
    ) -> Result<ArchivedDocument> {
        let credential = self.credential(workspace)?;
        let base = self.base.clone();
        let transport = self.transport.clone();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let first_by = (number == 1).then(|| owner.bytes().chain([0u8]));
        for b in workspace
            .bytes()
            .chain([0u8])
            .chain(first_by.into_iter().flatten())
            .chain(slug.bytes())
            .chain([0u8])
            .chain(number.to_string().into_bytes())
        {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let body = json!({
            "path": format!("relics/{slug}/v{number}.html"),
            "content_type": RELIC_CONTENT_TYPE,
            "access": if public { "public" } else { "private" },
            "idempotency_key": format!("antumbra-relic-{hash:016x}"),
            "metadata": {
                "title": title,
                "workspace": workspace,
                "slug": slug,
                "version": number,
            },
        });
        let html = html.to_string();
        tokio::task::spawn_blocking(move || {
            create_and_upload(
                transport.as_ref(),
                &base,
                &credential,
                &body,
                RELIC_CONTENT_TYPE,
                html.as_bytes(),
                Budget::Call,
            )
        })
        .await
        .map_err(|e| AntumbraError::other(format!("copal relic task panicked: {e}")))?
    }

    /// Make a stored relic file public or private again.
    pub async fn set_access(&self, workspace: &str, file_id: &str, public: bool) -> Result<()> {
        let credential = self.credential(workspace)?;
        let url = format!("{}/v1/files/{file_id}/access", self.base);
        let transport = self.transport.clone();
        let body = json!({ "access": if public { "public" } else { "private" } });
        tokio::task::spawn_blocking(move || transport.post_json(&url, &credential, &body))
            .await
            .map_err(|e| AntumbraError::other(format!("copal access task panicked: {e}")))??;
        Ok(())
    }

    /// A link that displays `file_id` on the render origin for `ttl_secs`.
    /// Refused unless copal answers with an address on the configured render
    /// origin, so nothing else is ever framed as a relic.
    pub async fn render_url(
        &self,
        workspace: &str,
        file_id: &str,
        ttl_secs: u32,
    ) -> Result<RenderLink> {
        let origin = self
            .render_origin
            .clone()
            .ok_or_else(|| AntumbraError::other("no copal render origin is configured"))?;
        let credential = self.credential(workspace)?;
        let url = format!("{}/v1/files/{file_id}/render-url", self.base);
        let transport = self.transport.clone();
        let body = json!({ "ttl_secs": ttl_secs });
        let issued =
            tokio::task::spawn_blocking(move || transport.post_json(&url, &credential, &body))
                .await
                .map_err(|e| AntumbraError::other(format!("copal render task panicked: {e}")))??;
        let link = issued
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| AntumbraError::other("copal render response missing `url`"))?;
        if !link.starts_with(&format!("{origin}/")) {
            return Err(AntumbraError::other(
                "copal answered with a render link outside the configured render origin",
            ));
        }
        Ok(RenderLink {
            url: link.to_string(),
            expires_at: issued
                .get("expires_at")
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    /// The bytes `file_id` holds, read as `workspace`: how a relic is exported.
    /// Refused above [`MAX_READ_BYTES`], so one export cannot hold the server's
    /// memory hostage.
    pub async fn read_file(&self, workspace: &str, file_id: &str) -> Result<Vec<u8>> {
        let credential = self.credential(workspace)?;
        let url = format!("{}/v1/files/{file_id}/content", self.base);
        let transport = self.transport.clone();
        tokio::task::spawn_blocking(move || transport.get_bytes(&url, &credential, MAX_READ_BYTES))
            .await
            .map_err(|e| AntumbraError::other(format!("copal read task panicked: {e}")))?
    }

    /// Archive one admitted adapter: a private copal file at
    /// `adapters/<the adapter's own file name>`, uploaded as bytes with
    /// `sha256`, the digest on the adapter's seal, as the one copal verifies.
    /// The create is idempotent per (workspace, expert, sha256), so a mint
    /// retried after a failure replays the same file, and an adapter copal
    /// already holds is not uploaded again.
    ///
    /// Refused before any call when `bytes` are not `sha256`, and after it when
    /// copal's digest of what it holds is not: an archive that is not the
    /// adapter is worse than none.
    pub async fn put_adapter(
        &self,
        workspace: &str,
        expert: &antumbra_core::ExpertId,
        sha256: &str,
        bytes: Vec<u8>,
    ) -> Result<ArchivedDocument> {
        if content_digest(&bytes) != sha256 {
            return Err(AntumbraError::other(format!(
                "the adapter of {} is not the sha256 its seal names; nothing was archived",
                expert.as_str()
            )));
        }
        let credential = self.credential(workspace)?;
        let base = self.base.clone();
        let transport = self.transport.clone();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in workspace
            .bytes()
            .chain([0u8])
            .chain(expert.as_str().bytes())
            .chain([0u8])
            .chain(sha256.bytes())
        {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let body = json!({
            "path": format!("adapters/{}", antumbra_core::adapter::file_name(expert, sha256)),
            "content_type": ADAPTER_CONTENT_TYPE,
            "access": "private",
            "idempotency_key": format!("antumbra-adapter-{hash:016x}"),
            "metadata": {
                "workspace": workspace,
                "expert": expert.as_str(),
                "sha256": sha256,
                "bytes": bytes.len(),
            },
        });
        let stored = tokio::task::spawn_blocking(move || {
            create_and_upload(
                transport.as_ref(),
                &base,
                &credential,
                &body,
                ADAPTER_CONTENT_TYPE,
                &bytes,
                Budget::Transfer,
            )
        })
        .await
        .map_err(|e| AntumbraError::other(format!("copal adapter task panicked: {e}")))??;
        if stored.digest != sha256 {
            return Err(AntumbraError::other(format!(
                "copal holds sha256 {} for the adapter of {}, whose seal names {sha256}",
                stored.digest,
                expert.as_str()
            )));
        }
        Ok(stored)
    }

    /// The bytes of an archived adapter, read as `workspace` and refused past
    /// `limit`, which the caller takes from the size on the adapter's seal. On
    /// the transfer budget, since an adapter is tens of megabytes.
    ///
    /// `file_id` comes from an expert's card and becomes part of a URL, so
    /// only what a copal file id is made of is let through.
    pub async fn read_adapter(
        &self,
        workspace: &str,
        file_id: &str,
        limit: u64,
    ) -> Result<Vec<u8>> {
        if !is_file_id(file_id) {
            return Err(AntumbraError::other(format!(
                "{file_id:?} is not a copal file id"
            )));
        }
        let credential = self.credential(workspace)?;
        let url = format!("{}/v1/files/{file_id}/content", self.base);
        let transport = self.transport.clone();
        tokio::task::spawn_blocking(move || transport.get_file(&url, &credential, limit))
            .await
            .map_err(|e| AntumbraError::other(format!("copal adapter task panicked: {e}")))?
    }

    /// The permanent address of a public relic file, which needs no call:
    /// copal's render listener serves public files at `/v1/public/<id>`.
    pub fn public_url(&self, file_id: &str) -> Option<String> {
        self.render_origin
            .as_deref()
            .map(|origin| format!("{origin}/v1/public/{file_id}"))
    }

    /// Upload `content` as the document of record for (`workspace`, `title`,
    /// `source`): create the file record (idempotent on (workspace, title), so
    /// a re-ingest revisions the same file and two workspaces sharing a title
    /// never revision each other's), then PUT the raw bytes. Returns the file
    /// id + content digest every chunk of the document is stamped with.
    /// `workspace` is the ingesting antumbra tenant; the archive's
    /// [`CopalTenancy`] decides how (and as whom) the calls authenticate.
    ///
    /// Any failure is an error, never a partial success -- the caller fails
    /// the ingest rather than storing chunks whose original was silently
    /// dropped. That includes a workspace with no configured key under
    /// [`CopalTenancy::PerWorkspaceKeys`]: refusing beats archiving into a
    /// tenant that is not the workspace's own.
    pub async fn archive_document(
        &self,
        workspace: &str,
        title: &str,
        source: Option<&str>,
        content: &str,
    ) -> Result<ArchivedDocument> {
        let credential = self.credential(workspace)?;
        let base = self.base.clone();
        let transport = self.transport.clone();
        let workspace = workspace.to_string();
        let title = title.to_string();
        let source = source.map(str::to_string);
        let content = content.to_string();
        // `ureq` is blocking; run both calls off the async runtime so they
        // never stall a worker (the same offload the embedder uses).
        tokio::task::spawn_blocking(move || {
            let hash = provenance_hash(&workspace, &title);
            // The workspace rides the metadata in both modes: under shared
            // tenancy it is the human-readable answer to "whose document is
            // this?" (which the hash in the path only implies), and under
            // per-workspace tenancy it keeps the file self-describing even
            // when exported past copal's tenant boundary.
            let mut body = json!({
                "path": document_path(&title, hash),
                "content_type": "text/plain",
                "idempotency_key": idempotency_key(hash),
                "metadata": { "title": title, "workspace": workspace },
            });
            if let Some(src) = source {
                body["metadata"]["source"] = json!(src);
            }
            create_and_upload(
                transport.as_ref(),
                &base,
                &credential,
                &body,
                "text/plain",
                content.as_bytes(),
                Budget::Call,
            )
        })
        .await
        .map_err(|e| AntumbraError::other(format!("copal archive task panicked: {e}")))?
    }
}

/// The content type relic files are stored and served with.
const RELIC_CONTENT_TYPE: &str = "text/html; charset=utf-8";

/// The most [`CopalArchive::read_file`] reads back: well above any page an
/// agent writes, with its images inlined.
pub const MAX_READ_BYTES: u64 = 16 * 1024 * 1024;

/// The content type adapter files are stored with: their bytes, as they are.
const ADAPTER_CONTENT_TYPE: &str = "application/octet-stream";

/// Whether `text` is what a copal file id is made of: letters, digits, `-`
/// and `_`, and no more of them than an id has.
fn is_file_id(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Which of the transport's budgets an upload is on.
#[derive(Clone, Copy)]
enum Budget {
    /// A page or a document: the bound every other call has.
    Call,
    /// A file that may be large: [`CopalTransport::put_file`].
    Transfer,
}

/// Create a file record from `body`, then upload `bytes` to it, declaring
/// their sha256. A replayed record that already holds exactly these bytes is
/// not uploaded again, since copal would add a version for identical content.
/// Blocking: call it off the async runtime.
fn create_and_upload(
    transport: &dyn CopalTransport,
    base: &str,
    credential: &CopalCredential,
    body: &Value,
    content_type: &str,
    bytes: &[u8],
    budget: Budget,
) -> Result<ArchivedDocument> {
    let created = transport.post_json(&format!("{base}/v1/files"), credential, body)?;
    let file_id = created
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| AntumbraError::other("copal create response missing `id`"))?;
    let digest = content_digest(bytes);
    if created.get("digest").and_then(Value::as_str) == Some(digest.as_str()) {
        return Ok(ArchivedDocument {
            file_id: file_id.to_string(),
            digest,
        });
    }
    let url = format!("{base}/v1/files/{file_id}/content");
    let uploaded = match budget {
        Budget::Call => transport.put_bytes(&url, credential, content_type, &digest, bytes),
        Budget::Transfer => transport.put_file(&url, credential, content_type, &digest, bytes),
    }?;
    let digest = uploaded
        .get("digest")
        .and_then(Value::as_str)
        .ok_or_else(|| AntumbraError::other("copal upload response missing `digest`"))?;
    Ok(ArchivedDocument {
        file_id: file_id.to_string(),
        digest: digest.to_string(),
    })
}

/// A full URL base is used as-is (trailing slash trimmed); a bare `host:port`
/// gets a scheme: `http://` for this machine (`localhost`, `127.x`, `::1`),
/// `https://` for anywhere else, so an address that forgot its scheme never
/// turns into cleartext across a network by default.
fn normalize_base(addr: &str) -> String {
    let addr = addr.trim_end_matches('/');
    if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_string()
    } else if is_loopback(addr) {
        format!("http://{addr}")
    } else {
        format!("https://{addr}")
    }
}

/// Whether `authority` (`host`, `host:port` or `[v6]:port`) names this machine.
fn is_loopback(authority: &str) -> bool {
    let host = match authority.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(rest),
        None => authority.rsplit_once(':').map_or(authority, |(h, _)| h),
    };
    host == "localhost" || host == "::1" || host.starts_with("127.")
}

/// Whether `base` (a normalized URL base) speaks plain HTTP to an address that
/// is not this machine: a token or a document on such a link is in the open.
fn is_cleartext_across_a_network(base: &str) -> bool {
    match base.strip_prefix("http://") {
        Some(rest) => !is_loopback(rest.split('/').next().unwrap_or(rest)),
        None => false,
    }
}

/// A stable 64-bit FNV-1a over (workspace, title) -- the identity of a
/// document within the archive. No extra deps (the `next_id` reasoning); a
/// collision merely makes two titles revision one copal file, and the chunks
/// still point at whatever id copal actually returned. NUL-separated: neither
/// a workspace tenant nor a meaningful title carries `\0`, so the pair is
/// unambiguous. When the workspace IS the configured copal tenant (stdio with
/// matching names, or any single-workspace deployment), this is byte-identical
/// to the original (tenant, title) derivation, so existing archived files keep
/// revisioning under their old keys and paths.
/// A workspace rendered into copal's tenant grammar, which is
/// `[A-Za-z0-9_-]` (its TenantId refuses anything else with a 400 -- found
/// live: every real antumbra workspace is `ws:<name>`, and the colon killed
/// the first per-workspace ingest outright). Names already inside the
/// grammar pass through untouched. Otherwise every foreign character
/// becomes `-` and the result carries a short hash of the ORIGINAL, so the
/// mapping stays injective: `ws:shon` -> `ws-shon-<8 hex>`, which can never
/// collide with a workspace literally named `ws-shon`. The exact original
/// still rides every create as `metadata.workspace`, so copal-side listings
/// stay attributable to the real workspace name.
fn copal_tenant_name(workspace: &str) -> String {
    let clean = workspace
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if clean {
        return workspace.to_string();
    }
    let sanitized: String = workspace
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in workspace.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{sanitized}-{:08x}", (h >> 32) as u32)
}

fn provenance_hash(workspace: &str, title: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in workspace.bytes().chain([0u8]).chain(title.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The create's idempotency key: stable per (workspace, title), so copal
/// replays the original record and the upload revisions it.
fn idempotency_key(hash: u64) -> String {
    format!("antumbra-doc-{hash:016x}")
}

/// A readable, collision-safe path for the archived document: a slug of the
/// title (for humans listing the tenant's files) plus the (workspace, title)
/// hash (so two titles sharing a slug -- or two workspaces sharing a title --
/// still land on distinct paths).
fn document_path(title: &str, hash: u64) -> String {
    let mut slug = String::new();
    for c in title.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
        if slug.len() >= 64 {
            break;
        }
    }
    let slug = slug.trim_end_matches('-');
    if slug.is_empty() {
        format!("antumbra/{hash:016x}.txt")
    } else {
        format!("antumbra/{slug}-{hash:016x}.txt")
    }
}

/// Why the operator's copal flags could not become an archive. Every message
/// names the flag and the workspace, never a credential.
#[derive(Debug, thiserror::Error)]
pub enum CopalConfigError {
    #[error(
        "--copal-tenant, --copal-key, and --copal-keys each pick a copal tenancy; pass at most one"
    )]
    ConflictingTenancy,
    #[error("cannot read --copal-keys {path}: {reason}")]
    KeysUnreadable { path: String, reason: String },
    #[error("--copal-keys {path} is not a JSON object of workspace -> key: {reason}")]
    KeysNotAnObject { path: String, reason: String },
    #[error("--copal-keys {path} maps no workspaces")]
    KeysEmpty { path: String },
    #[error(
        "--copal-addr {0} speaks plain HTTP to an address that is not this machine, so every \
         document and credential on the way would be in the open; use https://, or pass \
         --copal-allow-http for a network you trust"
    )]
    Cleartext(String),
    #[error(
        "--copal-keys {path}: the key for workspace {workspace} is not a plain ASCII credential"
    )]
    KeyNotAscii { path: String, workspace: String },
    #[error(
        "--copal-render-origin must be an http or https origin such as \
         http://10.0.0.130:8083, not {0:?}"
    )]
    RenderOrigin(String),
}

impl CopalArchive {
    /// Resolve an archive from the operator's flags, the same way for every
    /// binary that ingests (the MCP server and the CLI): `None` when no
    /// address is configured, so ingest keeps only the chunks. The tenancy is
    /// exactly one of `tenant` (header auth, shared), `key` (keys auth,
    /// shared), `keys_file` (keys auth, per-workspace), or none of them
    /// (header auth, per-workspace, the default). Naming two is a
    /// contradiction refused up front, not a precedence resolved in silence.
    ///
    /// An explicit `http://` address that is not this machine is refused
    /// unless `allow_http` says the network between the server and the
    /// archive is trusted; a bare address gets `https://` there on its own.
    pub fn from_flags(
        addr: Option<&str>,
        tenant: Option<String>,
        key: Option<String>,
        keys_file: Option<&std::path::Path>,
        render_origin: Option<String>,
        allow_http: bool,
    ) -> std::result::Result<Option<Arc<Self>>, CopalConfigError> {
        let Some(addr) = addr else {
            return Ok(None);
        };
        if !allow_http && is_cleartext_across_a_network(&normalize_base(addr)) {
            return Err(CopalConfigError::Cleartext(addr.to_string()));
        }
        let tenancy = match (tenant, key, keys_file) {
            (None, None, None) => CopalTenancy::PerWorkspace,
            (Some(t), None, None) => CopalTenancy::Shared(t),
            (None, Some(k), None) => CopalTenancy::SharedKey(k),
            (None, None, Some(path)) => CopalTenancy::PerWorkspaceKeys(load_keys(path)?),
            _ => return Err(CopalConfigError::ConflictingTenancy),
        };
        let render_origin = render_origin
            .map(|raw| parse_render_origin(&raw))
            .transpose()?;
        Ok(Some(Arc::new(
            Self::new(addr, tenancy).with_render_origin(render_origin),
        )))
    }
}

/// An `http` or `https` origin with no path, query or fragment, as copal
/// itself requires of `COPAL_RENDER_ORIGIN`: relic links are built by
/// appending a path to it, and the dashboard's frame policy names it.
fn parse_render_origin(raw: &str) -> std::result::Result<String, CopalConfigError> {
    let origin = raw.trim().trim_end_matches('/');
    let authority = origin
        .strip_prefix("https://")
        .or_else(|| origin.strip_prefix("http://"));
    match authority {
        Some(a) if !a.is_empty() && !a.contains(['/', '?', '#', ' ', ';', '\'']) => {
            Ok(origin.to_string())
        }
        _ => Err(CopalConfigError::RenderOrigin(raw.to_string())),
    }
}

/// Load and validate the workspace -> `ck1` key map for per-workspace keys
/// tenancy: a JSON object of strings, non-empty, every key a plain
/// printable-ASCII credential (a real `ck1` token is; anything else is a
/// mangled file worth stopping over up front rather than at some tenant's
/// first ingest). Errors name the workspace, never the credential.
pub fn load_keys(
    path: &std::path::Path,
) -> std::result::Result<HashMap<String, String>, CopalConfigError> {
    let shown = path.display().to_string();
    let raw = std::fs::read_to_string(path).map_err(|e| CopalConfigError::KeysUnreadable {
        path: shown.clone(),
        reason: e.to_string(),
    })?;
    let keys: HashMap<String, String> =
        serde_json::from_str(&raw).map_err(|e| CopalConfigError::KeysNotAnObject {
            path: shown.clone(),
            reason: e.to_string(),
        })?;
    if keys.is_empty() {
        return Err(CopalConfigError::KeysEmpty { path: shown });
    }
    for (workspace, key) in &keys {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(CopalConfigError::KeyNotAscii {
                path: shown,
                workspace: workspace.clone(),
            });
        }
    }
    Ok(keys)
}

#[cfg(test)]
mod tests;
