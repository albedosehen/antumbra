//! Schema as code on SurrealDB as the unified substrate, defined entirely with surql-rs schema builders;
//! no hand-authored SurrealQL. v0 keeps tables `SCHEMALESS` and leans on
//! explicit unique + HNSW indexes; the DDL is *generated* by surql-rs.
//!
//! The HNSW dimension is parameterized so tests use small vectors while
//! production uses the 384-d all-MiniLM-L6-v2 convention (the real candle
//! embedder in antumbra-serve).

use surql::schema::access::{record_access, AccessDefinition, RecordAccessConfig};

/// How long a record (tenant) session lives once signed in. A connection kept
/// signed in for longer answers every query with "the session has expired", so
/// the servers re-sign in well before this (`antumbra-mcp`'s session keeper).
pub const TENANT_SESSION: std::time::Duration = std::time::Duration::from_secs(60 * 60);
use surql::schema::table::{
    bm25_index, hnsw_index, index, table_schema, unique_index, HnswDistanceType, MTreeVectorType,
    TableDefinition, TableMode,
};
use surql::schema::{
    generate_analyzer_sql_with_options, generate_table_sql, standard_analyzer, AnalyzerDefinition,
};

use antumbra_core::Result;

use crate::error::map;
use crate::tables;

/// Default embedding dimension (all-MiniLM-L6-v2).
pub const EMBED_DIM: usize = 384;

/// The full-text analyzer name shared by the `memory` and `document_chunk` BM25
/// indexes (the lexical/sparse leg of hybrid recall). A generalist tokenizer +
/// case/ascii folding -- no stemming -- so exact tokens (code identifiers, error
/// codes, tickers) match, which is precisely what dense vectors silently drop.
pub const CONTENT_ANALYZER: &str = "antumbra_content";

/// The `DEFINE ANALYZER` definition for [`CONTENT_ANALYZER`].
fn content_analyzer() -> AnalyzerDefinition {
    standard_analyzer(CONTENT_ANALYZER)
}

/// Permissions for the shared-population tables (the umbra: the learned
/// router and its kin). Any authenticated tenant session may READ them (the
/// brain is shared across tenants), but only the owner/root may WRITE (a record
/// session is denied; the rootful owner connection bypasses the clause).
/// `WHERE true` / `WHERE false` are the always / never predicates. Private
/// per-tenant data (`memory`, `memory_edge`) uses tenant-scoped permissions
/// instead; the rest of the tables are owner-internal (no record access).
const SHARED_POPULATION_PERMS: [(&str, &str); 4] = [
    ("select", "true"),
    ("create", "false"),
    ("update", "false"),
    ("delete", "false"),
];

/// Expert population permissions (multi-tenant isolation across compartments, the latent-spaces of memory): a session reads a **shared**
/// expert (`owner = NONE`, the common umbra) or one it **owns** (a private
/// expert consolidated from its compartment); only the owner/root writes (a
/// record session is denied; the rootful owner connection bypasses).
const EXPERT_PERMS: [(&str, &str); 4] = [
    ("select", "owner = NONE OR owner = $auth.user"),
    ("create", "false"),
    ("update", "false"),
    ("delete", "false"),
];

/// Boundary permissions, the experts' rule: a session reads a **shared**
/// boundary (`owner = NONE`) or one it **owns**. A boundary recorded from
/// training a user's behaviors holds the behavior's rule, which is as private
/// as the standing expert that carries it on its card.
const BOUNDARY_PERMS: [(&str, &str); 4] = EXPERT_PERMS;

/// Tenant-scoped permissions: any authenticated session in the tenant may
/// read/write the row (the engine still bars cross-tenant access).
const TENANT_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "tenant_id = $auth.tenant"),
    ("update", "tenant_id = $auth.tenant"),
    ("delete", "tenant_id = $auth.tenant"),
];

/// Permissions for a row only the owner view touches: a member's record
/// session neither reads nor writes it. The owner view (root, or the database
/// user) is not subject to table permissions, so the server's own reads and
/// the operator's writes go through as before.
const OWNER_VIEW_PERMS: [(&str, &str); 4] = [
    ("select", "false"),
    ("create", "false"),
    ("update", "false"),
    ("delete", "false"),
];

/// Compartment permissions: any member may read a row, since the memory rule's
/// subqueries resolve through it, but only its owner may create, update or
/// delete it. The memory rule trusts the row live (`OWN_COMPARTMENT.owner =
/// $auth.user`), so a member who could set `owner` on another member's
/// compartment would read everything in it; and a member may create a
/// compartment only as its owner.
const COMPARTMENT_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "tenant_id = $auth.tenant AND owner = $auth.user"),
    ("update", "tenant_id = $auth.tenant AND owner = $auth.user"),
    ("delete", "tenant_id = $auth.tenant AND owner = $auth.user"),
];

/// Only the **owner** of the referenced compartment may write the row. The
/// compartment table is tenant-readable, so the subquery resolves for any session,
/// but it returns the compartment id only when `$auth.user` owns it.
const COMPARTMENT_OWNER_RULE: &str = "tenant_id = $auth.tenant AND compartment IN \
    (SELECT VALUE key FROM compartment WHERE tenant_id = $auth.tenant AND owner = $auth.user AND deleted_at IS NONE)";

/// Grant-table permissions. Any tenant member may **read** grants (so the memory
/// rule's `grantee = $auth.user` subquery resolves), but only the **owner of the
/// compartment** may create/update/delete a grant on it. Without the owner check
/// any tenant member could forge a grant to another user's private compartment
/// (the `share_compartment` tool accepts an arbitrary compartment id and runs
/// under the caller's scoped session) and then read it; engine-enforced here so a
/// non-owner's `share`/`revoke` fails closed regardless of the app layer.
const GRANT_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", COMPARTMENT_OWNER_RULE),
    ("update", COMPARTMENT_OWNER_RULE),
    ("delete", COMPARTMENT_OWNER_RULE),
];

/// The compartment-aware read rule for `memory` (the grant-graph ACL): a memory
/// is visible to a session when it is in the session's tenant AND either it is
/// un-compartmentalized (the shared tenant pool), OR its compartment is owned by
/// `$auth.user`, OR its compartment is granted to `$auth.user`. Evaluated by the
/// engine per row via subqueries over the (tenant-readable) compartment/grant
/// tables, so a forgotten app filter cannot leak and a revoke takes effect at
/// once.
/// The active-hive read branch, one more OR in the same shape as
/// the owner and grant subqueries beside it. A memory is hive-visible when its
/// compartment has an **accepted** offer, from a member who **opted in**, in a
/// tenant whose hive the owner **enabled**.
///
/// All three conditions, every time. Dropping any one of them would make the
/// hive something other than what was designed: without `accepted` a
/// member publishes unilaterally, without `opted_in` an owner conscripts a
/// member's memory by accepting an offer they have since withdrawn consent for,
/// and without `enabled` a member publishes into an org that never opened one.
///
/// Read only. The write rule is deliberately untouched: the hive is a shared
/// read layer, so a member seeing another's offered compartment cannot write
/// into it. That asymmetry is intentional here, unlike the ones an earlier
/// increment had to remove -- and the replication scope already handles it,
/// because a user's nodes carry what they own rather than what they can read.
fn hive_visible_rule() -> String {
    format!("compartment IN ({})", hive_compartments("$auth.tenant"))
}

/// The compartments a member of `tenant` reads through the hive, as a list:
/// the hive branch of the read rule. `tenant` is a SurrealQL expression,
/// `$auth.tenant` in the rule and a bound variable outside it, where a record
/// session cannot read its own principal and `$auth.tenant` is empty.
pub(crate) fn hive_compartments(tenant: &str) -> String {
    format!(
        "SELECT VALUE subject_id FROM hive_offer \
         WHERE tenant_id = {tenant} AND subject_kind = 'compartment' AND status = 'accepted' \
         AND offered_by IN (SELECT VALUE user FROM hive_membership WHERE tenant_id = {tenant} AND opted_in = true) \
         AND {tenant} IN (SELECT VALUE tenant_id FROM hive WHERE enabled = true)"
    )
}

/// The compartments granted to `user` in `tenant`, as a list: the grant branch
/// of the read rule. Both are SurrealQL expressions, as for
/// [`hive_compartments`]. The tenant is named here and not left to the grant
/// table's own permission, which a permission subquery may not apply.
pub(crate) fn granted_compartments(tenant: &str, user: &str) -> String {
    format!(
        "SELECT VALUE compartment FROM grant \
         WHERE tenant_id = {tenant} AND grantee = {user} AND deleted_at IS NONE"
    )
}

/// The compartments `user` owns in `tenant`, live, as a list: the owner
/// branch of the read rule, which reads each row's compartment record instead
/// (see `memory_select_without_hive`); the same compartments, owner and
/// tombstone.
pub(crate) fn owned_compartments(tenant: &str, user: &str) -> String {
    format!(
        "SELECT VALUE key FROM compartment \
         WHERE tenant_id = {tenant} AND owner = {user} AND deleted_at IS NONE"
    )
}

/// A row's own compartment record, by the id `compartment::create` gives it:
/// the key with `:`, `/`, `\`, `|` and spaces made `_` (`compartment::sanitize`,
/// which this mirrors and a test holds it to).
pub(crate) const OWN_COMPARTMENT: &str =
    r"type::record('compartment', string::replace(compartment, /[:\/\\| ]/, '_'))";

/// What a session may read without the hive: the shared pool, its own
/// compartments, and the ones granted to it. A guest, who came with a limited
/// token ([`crate::repo::principal::provision_guest`]), has neither the shared
/// pool nor the hive.
///
/// The compartment record is asked for only on a row that has a compartment:
/// for a guest the first branch is false on a pool row, and the mapping of a
/// missing key is an error that fails the whole read.
///
/// Its own compartment is read off the row's compartment record rather than
/// asked as `compartment IN (SELECT VALUE key FROM compartment WHERE owner =
/// $auth.user AND deleted_at IS NONE)`: the same compartment, owner and
/// tombstone, seen through the same tenant-scoped compartment rule, for one
/// key read instead of a query. The engine runs this rule on every row a read
/// examines, and on the user's store 7,018 of 7,041 memories sit in a
/// compartment, so nearly every row ran that query. Measured with
/// `repo::memory::acl_cost` (7,000 memories in the user's compartment): the
/// dense leg 353 to 114 ms and the lexical leg 731 to 326 ms, against 102 and
/// 264 for a rule that checks the tenant alone, with the same rows seen.
fn memory_select_without_hive() -> String {
    format!(
        "tenant_id = $auth.tenant AND ((compartment = NONE AND $auth.guest != true) \
         OR (compartment != NONE AND {OWN_COMPARTMENT}.owner = $auth.user AND {OWN_COMPARTMENT}.deleted_at IS NONE) \
         OR compartment IN ({})",
        granted_compartments("$auth.tenant", "$auth.user")
    )
}

/// The read rule the `memory`, `memory_chunk` and `document_chunk` tables
/// carry: the private rule above, with the active hive OR'd in and the group
/// closed.
///
/// Composed rather than written out twice. Two copies of an ACL is how the copy
/// that matters stops matching the one that is read, and this one is read on
/// every recall in the system.
pub(crate) fn memory_select_rule() -> String {
    format!(
        "{} OR ({} AND $auth.guest != true))",
        memory_select_without_hive(),
        hive_visible_rule()
    )
}

/// The write rule for `memory` (create/update). A session may write a memory only
/// into a compartment it may contribute to: the shared pool (un-compartmentalized),
/// a compartment it owns, or one granted to it with the **`link`** capability (not
/// mere `reference`, which is read-only). Without this, the create rule would only
/// check the tenant, letting any tenant member inject a memory into another user's
/// private compartment (which the owner would then see as their own). This mirrors
/// `EDGE_LINK_RULE` for the write side of the graph (the dual of `GRANT_PERMS`).
const MEMORY_WRITE_RULE: &str = "tenant_id = $auth.tenant AND ((compartment = NONE AND $auth.guest != true) \
     OR compartment IN (SELECT VALUE key FROM compartment WHERE tenant_id = $auth.tenant AND owner = $auth.user AND deleted_at IS NONE) \
     OR compartment IN (SELECT VALUE compartment FROM grant WHERE tenant_id = $auth.tenant AND grantee = $auth.user AND capability = 'link' AND deleted_at IS NONE))";

/// `document_chunk` follows the compartment rules a memory does, because a
/// document is shared the way a memory is: through its compartment. It used to
/// carry [`TENANT_PERMS`], under which every document in a tenant was readable by
/// every member, however privately it was ingested.
///
/// Delete takes the write rule, not the tenant-wide predicate `memory` keeps:
/// ingest deletes a title's previous generation before writing the next, so a
/// tenant-wide delete would let any member erase another's private document by
/// naming its title.
fn document_perms() -> [(&'static str, String); 4] {
    [
        ("select", memory_select_rule()),
        ("create", MEMORY_WRITE_RULE.to_string()),
        ("update", MEMORY_WRITE_RULE.to_string()),
        ("delete", MEMORY_WRITE_RULE.to_string()),
    ]
}

/// A relic is read as a document is, through its compartment: its owner and
/// the compartment's grantees see it. Writes are the owner's alone, on top of
/// the compartment write rule, so a member granted `link` on the compartment
/// can still not republish, retitle or make public someone else's page. A
/// public relic is served to strangers through a root read that names its
/// slug and visibility, never through this rule.
fn relic_perms() -> [(&'static str, String); 4] {
    let write = format!("({MEMORY_WRITE_RULE}) AND owner = $auth.user");
    [
        ("select", memory_select_rule()),
        ("create", write.clone()),
        ("update", write.clone()),
        ("delete", write),
    ]
}

/// A device profile is a machine describing itself into its owner's fabric.
/// Read is tenant-wide, because dispatch has to be able to find the user's
/// genesis node from whichever node is asking. Write is the user's own:
/// a node registers only the row keyed to the session running on it, so one
/// tenant member cannot re-declare another's laptop a trainer and have work
/// routed to it. The table was previously owner-only, under which a node could
/// never register itself at all.
const DEVICE_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("update", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("delete", "tenant_id = $auth.tenant AND user = $auth.user"),
];

/// A genesis request is one node in a user's fabric asking another to run what
/// it cannot. Same shape as [`DEVICE_PERMS`], and for the same
/// reason: the asking node and the node that takes the work are two machines of
/// one user, so `user = $auth.user` lets the trainer claim a request its own
/// laptop wrote while barring another tenant member from touching it.
const GENESIS_REQUEST_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("update", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("delete", "tenant_id = $auth.tenant AND user = $auth.user"),
];

/// The tenant's hive gate. Any member reads whether the hive is
/// open, because the read rule they are subject to depends on it; nobody with a
/// record session writes it. `false` on all three writes is what makes the
/// owner's decision the owner's: a record session is denied outright, and the
/// rootful owner bypasses permissions entirely.
const HIVE_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "false"),
    ("update", "false"),
    ("delete", "false"),
];

/// What a repository's manifests declared, as the server last read them from
/// GitHub (`repo::manifest_set`). Members read it; only the rootful owner
/// writes it, so nobody can forge a manifest into the dependency graph's
/// evidence.
const MANIFEST_SET_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "false"),
    ("update", "false"),
    ("delete", "false"),
];

/// The member's hive gate. A member reads who has joined -- the read rule needs
/// it, and a hive whose membership were secret could not be audited by the
/// people in it -- and writes only their own row. So an owner cannot opt a
/// member in on their behalf, which is the half of the two-gate design that
/// protects the member.
const HIVE_MEMBERSHIP_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    ("create", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("update", "tenant_id = $auth.tenant AND user = $auth.user"),
    ("delete", "tenant_id = $auth.tenant AND user = $auth.user"),
];

/// Offer and curation, engine-enforced, and the dual of [`GRANT_PERMS`].
///
/// A member creates and withdraws their own offers. **Update is `false` for
/// every record session**, and that is the whole curation boundary: the flip to
/// `accepted` is the only thing that puts a subject in the active hive, so
/// denying update to members means contribution is theirs and curation is the
/// owner's, enforced rather than agreed. Without it a member could accept their
/// own offer and publish into the org unilaterally.
const HIVE_OFFER_PERMS: [(&str, &str); 4] = [
    ("select", "tenant_id = $auth.tenant"),
    (
        "create",
        "tenant_id = $auth.tenant AND offered_by = $auth.user",
    ),
    ("update", "false"),
    (
        "delete",
        "tenant_id = $auth.tenant AND offered_by = $auth.user",
    ),
];

/// The link-capability gate for `memory_edge` create/update: you may create an
/// edge only when its *target* memory is in a compartment you may LINK into:
/// the shared pool (un-compartmentalized), a compartment you own, or one granted
/// to you with the `link` capability (not mere `reference`). Read visibility of
/// the target is already enforced when an edge is resolved back to a memory.
const EDGE_LINK_RULE: &str = "tenant_id = $auth.tenant AND to_id IN (SELECT VALUE key FROM memory \
     WHERE tenant_id = $auth.tenant AND ((compartment = NONE AND $auth.guest != true) \
     OR compartment IN (SELECT VALUE key FROM compartment WHERE tenant_id = $auth.tenant AND owner = $auth.user AND deleted_at IS NONE) \
     OR compartment IN (SELECT VALUE compartment FROM grant WHERE tenant_id = $auth.tenant AND grantee = $auth.user AND capability = 'link' AND deleted_at IS NONE)))";

/// The full table set, built with surql-rs builders.
pub fn tables(embed_dim: u32) -> Vec<TableDefinition> {
    vec![
        // Expert population (umbra), the population of small frozen experts, with multi-tenant isolation across compartments. Shared experts read by
        // all; private experts read only by their owner; owner writes.
        table_schema(tables::EXPERT)
            .with_mode(TableMode::Schemaless)
            .with_permissions(EXPERT_PERMS)
            .with_indexes([
                unique_index("expert_key_uq", ["key"]),
                // What changed since: a pass that carries experts between
                // stores reads `updated_at > since` as a range scan.
                index("expert_updated_at_idx", ["updated_at"]),
                hnsw_index(
                    "expert_cap_hnsw",
                    "capability_vec",
                    embed_dim,
                    HnswDistanceType::Cosine,
                    MTreeVectorType::F32,
                    None,
                    None,
                ),
            ]),
        // Shadow lifecycle (penumbra): shadow models hold the plasticity.
        table_schema(tables::SHADOW)
            .with_mode(TableMode::Schemaless)
            .with_indexes([
                unique_index("shadow_key_uq", ["key"]),
                index("shadow_status_idx", ["status", "generation"]),
            ]),
        // Critic signal (verifier-first): the critic for credit assignment.
        table_schema(tables::REWARD_SIGNAL)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("reward_run_idx", ["run_id", "step_idx"])]),
        // Inhibitory store (antumbra): the counterfactual boundary of competence.
        // Shared, but for the boundaries a user's own training recorded.
        table_schema(tables::FAILURE_BOUNDARY)
            .with_mode(TableMode::Schemaless)
            .with_permissions(BOUNDARY_PERMS)
            .with_indexes([
                unique_index("fb_key_uq", ["key"]),
                hnsw_index(
                    "fb_ctx_hnsw",
                    "context_vec",
                    embed_dim,
                    HnswDistanceType::Cosine,
                    MTreeVectorType::F32,
                    None,
                    None,
                ),
            ]),
        // Durable orchestration (the boundary-conditioned gate, routing-as-retrieval).
        table_schema(tables::ORCHESTRATION_RUN)
            .with_mode(TableMode::Schemaless)
            .with_indexes([
                unique_index("orun_key_uq", ["key"]),
                index("orun_status_idx", ["status", "updated_at"]),
            ]),
        // Durable generational loop head (the generation_head checkpoint).
        table_schema(tables::GENERATION_HEAD).with_mode(TableMode::Schemaless),
        // Out-of-band loop control (operator graceful-stop signal) for the durable generational loop.
        table_schema(tables::LOOP_CONTROL).with_mode(TableMode::Schemaless),
        // Hosted-onboarding control plane and product surface. No PERMISSIONS clause, so
        // both default to deny for record/tenant sessions; only the control
        // plane's owner connection reads/writes them (an account row maps a login
        // to a tenant and must never be tenant-readable).
        table_schema(tables::INVITE_CODE).with_mode(TableMode::Schemaless),
        table_schema(tables::ACCOUNT).with_mode(TableMode::Schemaless),
        // The workspaces an account is in, a row for each. Owner-only like
        // the account itself: it says which logins reach which workspaces.
        table_schema(tables::ACCOUNT_MEMBERSHIP)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("account_membership_subject_idx", ["subject"])]),
        // Join codes and join requests: a way into a workspace, and the digest
        // of the secret a request's token is collected with. Owner-only like
        // the two above; the server reads them for an admin it has checked.
        table_schema(tables::JOIN_CODE)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("join_code_tenant_idx", ["tenant"])]),
        table_schema(tables::JOIN_REQUEST)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("join_request_tenant_idx", ["tenant"])]),
        // Consumed magic-link ids (keyed by `jti`): the single-use ledger a
        // verify writes through, with an `expires_at` matching the link's so
        // rows self-expire out at the next sweep. Owner-only, like the rest of
        // the control-plane tables.
        table_schema(tables::MAGIC_LINK_USE).with_mode(TableMode::Schemaless),
        // A sign-in a machine is waiting to collect, made when its link was
        // followed. Owner-only like the rest of the control plane's tables.
        table_schema(tables::SIGNIN).with_mode(TableMode::Schemaless),
        // Revoked token ids (keyed by `jti`), each kept until the token it
        // names would have expired: the denylist every networked server reads
        // in the owner view. Owner-only, like the rest of the control-plane
        // tables.
        table_schema(tables::REVOKED_TOKEN).with_mode(TableMode::Schemaless),
        // Expert lifecycle: every status change, appended and
        // numbered per expert. Readable where its expert is, through the same
        // owner rule, so no session sees an expert without its moves.
        table_schema(tables::EXPERT_TRANSITION)
            .with_mode(TableMode::Schemaless)
            .with_permissions(EXPERT_PERMS)
            .with_indexes([
                unique_index("xtrans_seq_uq", ["expert", "seq"]),
                // What changed since: a pass that carries moves between
                // stores reads `at > since` as a range scan.
                index("xtrans_at_idx", ["at"]),
            ]),
        // Each shared expert's leave-one-out contribution per measured
        // generation, the history retirement reads. Readable
        // like the shared population it measures.
        table_schema(tables::CONTRIBUTION)
            .with_mode(TableMode::Schemaless)
            .with_permissions(SHARED_POPULATION_PERMS)
            .with_indexes([index("contribution_expert_idx", ["expert", "generation"])]),
        // The population against its single best expert, per measured
        // generation of a run: the rolling comparison that is
        // reported whether or not it flatters the architecture.
        table_schema(tables::POPULATION_BASELINE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(SHARED_POPULATION_PERMS)
            .with_indexes([index("baseline_run_idx", ["run_id", "generation"])]),
        // Each live task's clear winner among the experts, from the latest
        // contribution measurement that scored them all: what
        // the learned router trains on beside the capability exemplars.
        table_schema(tables::ROUTING_OUTCOME)
            .with_mode(TableMode::Schemaless)
            .with_permissions(SHARED_POPULATION_PERMS)
            .with_indexes([index("routing_outcome_winner_idx", ["winner"])]),
        // The grow step: the region census each contribution
        // measurement takes, and the decision each generation made from it.
        table_schema(tables::REGION_CENSUS)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("census_run_idx", ["run_id", "generation"])]),
        table_schema(tables::GROW)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("grow_run_idx", ["run_id", "generation"])]),
        // The verifier namespace: verifiers keyed by content
        // address, and the append-only measurements and state changes that
        // decide whether each may grant reward. No permissions clause: owner
        // only, so no tenant session and nothing that trains can write one.
        table_schema(tables::VERIFIER)
            .with_mode(TableMode::Schemaless)
            .with_indexes([unique_index("verifier_key_uq", ["key"])]),
        table_schema(tables::VERIFIER_TRANSITION)
            .with_mode(TableMode::Schemaless)
            .with_indexes([unique_index("vtrans_seq_uq", ["verifier", "seq"])]),
        table_schema(tables::VERIFIER_MEASUREMENT)
            .with_mode(TableMode::Schemaless)
            .with_indexes([unique_index("vmeasure_seq_uq", ["verifier", "seq"])]),
        // Validation harness.
        table_schema(tables::EVALUATION_RUN)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("eval_subject_idx", ["subject_kind", "subject_id"])]),
        // The recipe search: one row per shadow's training
        // recipe, read back by run in generation order.
        table_schema(tables::RECIPE)
            .with_mode(TableMode::Schemaless)
            .with_indexes([index("recipe_run_idx", ["run_id", "generation"])]),
        // A user's fabric: which of their machines an agent is running on, and
        // which one of them can train. Keyed per (tenant, user, host),
        // so the user index is what dispatch looks their genesis node up by.
        table_schema(tables::DEVICE_PROFILE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(DEVICE_PERMS)
            .with_indexes([
                index("device_host_idx", ["host", "backend"]),
                index("device_user_idx", ["user", "role"]),
            ]),
        // What a person decided about bringing each of their memories to a
        // workspace: their own to write, by the rule a device's row has.
        table_schema(tables::MEMORY_CHOICE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(DEVICE_PERMS)
            .with_indexes([index("memory_choice_user_idx", ["tenant_id", "user"])]),
        // A member's name and image: read by the workspace's members, written
        // by its own user, which is the rule a device's row has.
        table_schema(tables::MEMBER_PROFILE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(DEVICE_PERMS)
            .with_indexes([index("member_profile_tenant_idx", ["tenant_id"])]),
        // The tenant hive: two gates and an offer ledger. One hive
        // row per tenant, so the gate cannot be ambiguous.
        table_schema(tables::HIVE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(HIVE_PERMS)
            .with_indexes([unique_index("hive_tenant_uq", ["tenant_id"])]),
        table_schema(tables::HIVE_MEMBERSHIP)
            .with_mode(TableMode::Schemaless)
            .with_permissions(HIVE_MEMBERSHIP_PERMS)
            .with_indexes([unique_index("hive_member_uq", ["tenant_id", "user"])]),
        table_schema(tables::HIVE_OFFER)
            .with_mode(TableMode::Schemaless)
            .with_permissions(HIVE_OFFER_PERMS)
            .with_indexes([index(
                "hive_offer_idx",
                ["tenant_id", "subject_kind", "subject_id"],
            )]),
        // What a node could not run itself, left where the machine that can will
        // find it. Indexed by the pair a trainer looks it up on.
        table_schema(tables::GENESIS_REQUEST)
            .with_mode(TableMode::Schemaless)
            .with_permissions(GENESIS_REQUEST_PERMS)
            .with_indexes([index("genesis_user_idx", ["user", "status"])]),
        // Each repository's manifests as last read through the GitHub App, one
        // row per (tenant, repository), so the declared edges into and out of
        // one repository can be worked out again from every other's last
        // reading.
        table_schema(tables::MANIFEST_SET)
            .with_mode(TableMode::Schemaless)
            .with_permissions(MANIFEST_SET_PERMS)
            .with_indexes([index("manifest_set_tenant_idx", ["tenant_id"])]),
        // Learned router singleton (the learned gate). Shared population: tenants read
        // it to route a task across the shared experts; the owner trains/writes
        // it. Previously auto-created (which defaulted to deny for record
        // sessions); defined here so the read permission is explicit.
        table_schema(tables::LEARNED_ROUTER)
            .with_mode(TableMode::Schemaless)
            .with_permissions(SHARED_POPULATION_PERMS),
        // Penumbra memory (the soft, editable consolidation source). Tenant-
        // isolated the way the data-plane design intends: a `tenant_id` on every
        // row and an engine-enforced row-level `PERMISSIONS` clause comparing it
        // to `$auth.tenant`, so a handler that forgets its filter still cannot
        // leak; the engine refuses the read. The repo also carries an explicit
        // `WHERE tenant_id = ...` as the documented second layer. The clause
        // becomes load-bearing once a per-tenant `ScopeCredentials` session binds
        // `$auth.tenant`; a rootful schema/migration session bypasses it.
        table_schema(tables::MEMORY)
            .with_mode(TableMode::Schemaless)
            .with_permissions([
                ("select", memory_select_rule()),
                ("create", MEMORY_WRITE_RULE.to_string()),
                ("update", MEMORY_WRITE_RULE.to_string()),
                // A session may delete what it may write, and no more: the
                // tenant filter alone let a member hard-delete any memory of
                // the workspace, private compartments included.
                ("delete", MEMORY_WRITE_RULE.to_string()),
            ])
            .with_indexes([
                unique_index("memory_tenant_key_uq", ["tenant_id", "key"]),
                index("memory_tenant_network_idx", ["tenant_id", "network"]),
                // One compartment's memories (the handoffs a session start
                // announces, a user's behaviors) without reading the whole
                // workspace and running the read rule on every row of it.
                index(
                    "memory_tenant_compartment_idx",
                    ["tenant_id", "compartment"],
                ),
                // Supports the collector's incremental watermark filter
                // (`updated_at > since`) as a range scan.
                index("memory_updated_at_idx", ["updated_at"]),
                // Bounds the GC purge to a range scan over actual tombstones
                // (`deleted_at IS NOT NONE AND deleted_at < cutoff`) instead of a
                // full-table read.
                index("memory_deleted_at_idx", ["deleted_at"]),
                hnsw_index(
                    "memory_embedding_hnsw",
                    "embedding",
                    embed_dim,
                    HnswDistanceType::Cosine,
                    MTreeVectorType::F32,
                    None,
                    None,
                ),
                // BM25 full-text over content: the sparse leg of hybrid recall,
                // fused with the HNSW dense leg by Reciprocal Rank Fusion.
                bm25_index("memory_content_fts", ["content"], CONTENT_ANALYZER),
            ]),
        // The chunk index: each memory's text in overlapping pieces,
        // each with its own vector, so a passage from the middle of a long
        // memory can find it. It carries the memory's workspace and
        // compartment, so its select rule is the memory's own and a chunk is
        // visible exactly when its memory is. Only the server writes it.
        table_schema(tables::MEMORY_CHUNK)
            .with_mode(TableMode::Schemaless)
            .with_permissions([
                ("select", memory_select_rule()),
                ("create", "false".to_string()),
                ("update", "false".to_string()),
                ("delete", "false".to_string()),
            ])
            .with_indexes([
                index("memory_chunk_tenant_memory_idx", ["tenant_id", "memory"]),
                // The pieces of a few compartments, read exactly for a session
                // that can read little of a workspace
                // (`memory_chunk::nearest_scored`).
                index(
                    "memory_chunk_tenant_compartment_idx",
                    ["tenant_id", "compartment"],
                ),
                hnsw_index(
                    "memory_chunk_embedding_hnsw",
                    "embedding",
                    embed_dim,
                    HnswDistanceType::Cosine,
                    MTreeVectorType::F32,
                    None,
                    None,
                ),
            ]),
        // Penumbra graph: typed, directed edges between memories
        // (references/supersedes/contradicts/follows/caused). Tenant-isolated
        // like `memory` (engine-enforced PERMISSIONS + the repo's explicit
        // filter). A plain table keyed by from/to/type, queried by clean
        // equality (native N-hop RELATION traversal is a later enhancement).
        table_schema(tables::MEMORY_EDGE)
            .with_mode(TableMode::Schemaless)
            .with_permissions([
                ("select", "tenant_id = $auth.tenant"),
                ("create", EDGE_LINK_RULE),
                ("update", EDGE_LINK_RULE),
                // Unlinking is writing the graph: the same rule as linking.
                ("delete", EDGE_LINK_RULE),
            ])
            .with_indexes([
                index("memory_edge_from_idx", ["tenant_id", "from_id"]),
                index("memory_edge_to_idx", ["tenant_id", "to_id"]),
                index("memory_edge_created_at_idx", ["created_at"]),
            ]),
        // What the system has seen of each memory's use: one row per
        // (tenant, memory), counted by the server as it watches recall and the
        // work after it. Apart from `memory` so a count never rewrites the
        // memory (its `updated_at` drives replication); not replicated.
        table_schema(tables::MEMORY_USE)
            .with_mode(TableMode::Schemaless)
            .with_permissions(TENANT_PERMS)
            .with_indexes([unique_index(
                "memory_use_tenant_memory_uq",
                ["tenant_id", "memory_id"],
            )]),
        // A workspace's memory knobs: one row per tenant. Its own sessions
        // read it; only the owner (an operator's console action) writes it.
        table_schema(tables::MEMORY_POLICY)
            .with_mode(TableMode::Schemaless)
            .with_permissions([
                ("select", "tenant_id = $auth.tenant"),
                ("create", "false"),
                ("update", "false"),
                ("delete", "false"),
            ])
            .with_indexes([unique_index("memory_policy_tenant_uq", ["tenant_id"])]),
        // Knowledge documents: a document's embedded chunks, a distinct type
        // from episodic `memory` but isolated the same way (the compartment rule
        // in the engine + the repo's tenant filter). HNSW-indexed for semantic
        // recall over reference material.
        table_schema(tables::DOCUMENT_CHUNK)
            .with_mode(TableMode::Schemaless)
            .with_permissions(document_perms())
            .with_indexes([
                index("document_chunk_tenant_title_idx", ["tenant_id", "title"]),
                index("document_chunk_created_at_idx", ["created_at"]),
                hnsw_index(
                    "document_chunk_embedding_hnsw",
                    "embedding",
                    embed_dim,
                    HnswDistanceType::Cosine,
                    MTreeVectorType::F32,
                    None,
                    None,
                ),
                // BM25 full-text over content (sparse leg of hybrid recall).
                bm25_index("document_chunk_content_fts", ["content"], CONTENT_ANALYZER),
            ]),
        // Relics: the pages a user keeps in copal, one row per relic keyed by
        // its slug (unique across the server, since a public relic is found by
        // slug alone), each version's copal file listed inside it. Read through
        // the compartment like a document; written by its owner only.
        table_schema(tables::RELIC)
            .with_mode(TableMode::Schemaless)
            .with_permissions(relic_perms())
            .with_indexes([
                index("relic_tenant_owner_idx", ["tenant_id", "owner"]),
                index("relic_tenant_updated_idx", ["tenant_id", "updated_at"]),
                index("relic_tenant_compartment_idx", ["tenant_id", "compartment"]),
            ]),
        // Compartments (the latent-spaces). Tenant-readable so the memory ACL's
        // subqueries resolve; written by their owner alone, since the memory
        // rule trusts the row's owner live (COMPARTMENT_PERMS).
        table_schema(tables::COMPARTMENT)
            .with_mode(TableMode::Schemaless)
            .with_permissions(COMPARTMENT_PERMS)
            .with_indexes([
                unique_index("compartment_key_uq", ["tenant_id", "key"]),
                index("compartment_owner_idx", ["tenant_id", "owner"]),
                index("compartment_updated_at_idx", ["updated_at"]),
            ]),
        // Capability grants (intra-tenant, user-to-user). Tenant-readable so the
        // memory ACL can resolve `grantee = $auth.user`; only the compartment's
        // owner may write a grant on it (GRANT_PERMS) so a grant cannot be forged.
        table_schema(tables::GRANT)
            .with_mode(TableMode::Schemaless)
            .with_permissions(GRANT_PERMS)
            .with_indexes([
                index("grant_grantee_idx", ["tenant_id", "grantee"]),
                index("grant_compartment_idx", ["tenant_id", "compartment"]),
                index("grant_updated_at_idx", ["updated_at"]),
            ]),
        // Principals: one record per (tenant, user). The record-access SIGNIN
        // resolves a principal so `$auth` carries both `$auth.tenant` (the hard
        // isolation key) and `$auth.user` (the compartment-ownership / sharing
        // actor). Provisioned by the owner/root; read only by the SIGNIN.
        table_schema(tables::PRINCIPAL)
            .with_mode(TableMode::Schemaless)
            .with_indexes([
                unique_index("principal_tenant_user_uq", ["tenant", "user"]),
                // The workspaces a user id belongs to, which provisioning
                // reads to keep one to a user.
                index("principal_user_idx", ["user"]),
            ]),
        // Per-workspace embedder endpoint (hosted multi-tenant): one row per
        // tenant. The server reads it as the owner when it builds a workspace's
        // session, and the operator's CLI writes it as the owner; it holds the
        // endpoint's key, so no member session reads or writes it.
        table_schema(tables::EMBEDDER_CONFIG)
            .with_mode(TableMode::Schemaless)
            .with_permissions(OWNER_VIEW_PERMS)
            .with_indexes([unique_index("embedder_config_tenant_uq", ["tenant_id"])]),
        // The loop's readings of a workspace's behavior audits against the
        // regression confidence admission is held to: one row per reading,
        // appended, the latest in force. Tenant-scoped like the behaviors.
        table_schema(tables::BEHAVIOR_TUNING)
            .with_mode(TableMode::Schemaless)
            .with_permissions(TENANT_PERMS)
            .with_indexes([index("behavior_tuning_tenant_idx", ["tenant_id"])]),
    ]
}

/// The record-access method that binds `$auth.tenant` for a session. Signing in
/// with a `tenant` variable (via `ScopeCredentials`) resolves the matching
/// principal; `$auth` becomes that record, so the `memory` table's row-level
/// `PERMISSIONS ... WHERE tenant_id = $auth.tenant` are enforced by the engine
/// for that session. Root/owner sessions (no signin) bypass the clause and see
/// across tenants.
pub fn tenant_access() -> AccessDefinition {
    record_access(
        "tenant",
        RecordAccessConfig::new()
            // A removed member's row stays, marked, and does not sign in.
            .with_signin(
                "SELECT * FROM principal WHERE tenant = $tenant AND user = $user \
                 AND (status IS NONE OR status IS NULL OR status != 'removed')",
            ),
    )
    .with_session(format!("{}s", TENANT_SESSION.as_secs()))
}

/// [`tenant_access`] for an embedded store: the same sign-in, and a session
/// that does not expire.
///
/// An embedded engine has one connection. A request signs it in as its
/// record, and the server's own work then takes the owner's view back by
/// invalidating that session. The engine keeps the session's expiry through
/// the invalidation, so an hour after the last request every query on the
/// one connection, the owner's too, answered "the session has expired", and
/// went on answering it: a server left idle for an hour served nothing until
/// it was restarted. A session there guards nothing a restart of the process
/// would not undo, and a request signs in afresh every time, which is where a
/// removed member is refused. So it is given no end.
pub fn tenant_access_embedded() -> AccessDefinition {
    record_access(
        "tenant",
        RecordAccessConfig::new().with_signin(
            "SELECT * FROM principal WHERE tenant = $tenant AND user = $user \
             AND (status IS NONE OR status IS NULL OR status != 'removed')",
        ),
    )
}

/// The record-access method name (the `ac` in a scope signin).
pub const TENANT_ACCESS: &str = "tenant";

/// Validate every table and render the idempotent (`IF NOT EXISTS`) DDL the
/// builders generate. The returned statements are surql-rs output, not
/// hand-authored SurrealQL. Table-level `PERMISSIONS` render inline on the
/// `DEFINE TABLE` statement (the surql-rs fix; published 0.2.7 emitted a
/// malformed `DEFINE FIELD PERMISSIONS ...`, patched via the workspace's local
/// checkout until released).
pub fn schema_statements(embed_dim: u32) -> Result<Vec<String>> {
    let mut out = Vec::new();
    // The full-text analyzer must be defined before any FULLTEXT index that
    // references it (the `memory` / `document_chunk` BM25 indexes), so emit it
    // first. Idempotent (`IF NOT EXISTS`), re-applied on every connect.
    out.extend(generate_analyzer_sql_with_options(&content_analyzer(), true).map_err(map)?);
    let tables = tables(embed_dim);
    for table in &tables {
        table.validate().map_err(map)?;
        out.extend(generate_table_sql(table, true));
    }
    // `IF NOT EXISTS` skips a table that already exists, so on a database that
    // predates a change to a table's PERMISSIONS the old rule would stay in force
    // forever: a tightened rule would pass every test on a fresh store and never
    // reach a deployed one. Re-assert each table's own definition. This is the
    // `DEFINE TABLE` statement alone (mode, permissions), not its fields or
    // indexes, so no index is rebuilt and no row is touched.
    out.extend(tables.iter().map(TableDefinition::to_surql_overwrite));
    // The tenant record-access method (binds $auth.tenant), re-asserted like
    // the tables: `IF NOT EXISTS` kept the first definition for good, so a
    // tightened SIGNIN or a shorter session reached new stores only. A
    // redefinition leaves the principal rows alone; the live record sessions
    // of other connections keep their authenticated state, and every
    // connection of this process signs in afresh after the schema is applied.
    out.push(tenant_access().to_surql_overwrite().map_err(map)?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tenant_access_renders_its_session_duration() -> Result<()> {
        let rendered = tenant_access().to_surql_overwrite().map_err(map)?;
        assert!(rendered.contains("FOR SESSION 3600s"), "{rendered}");
        Ok(())
    }

    /// The access method is re-asserted with every schema apply, like the
    /// tables, so a changed definition reaches a store that already has one.
    #[tokio::test]
    async fn the_access_method_is_overwritten_on_reapply() -> Result<()> {
        let statements = schema_statements(4)?;
        assert!(
            statements
                .iter()
                .any(|s| s.starts_with("DEFINE ACCESS OVERWRITE tenant ")),
            "the access method is defined with OVERWRITE"
        );
        assert!(
            !statements
                .iter()
                .any(|s| s.contains("DEFINE ACCESS IF NOT EXISTS")),
            "no access method is defined IF NOT EXISTS"
        );

        /// The access method's definition as the store holds it.
        async fn defined(store: &crate::Store) -> Result<String> {
            let rows: Vec<serde_json::Value> = store
                .query_rows(
                    "RETURN [(INFO FOR DB).accesses.tenant]",
                    std::collections::BTreeMap::new(),
                )
                .await?;
            let Some(definition) = rows.first().and_then(|v| v.as_str()) else {
                return Err(antumbra_core::AntumbraError::other(format!(
                    "no tenant access in INFO FOR DB: {rows:?}"
                )));
            };
            Ok(definition.to_string())
        }
        let store = crate::testing::mem_store_of(4).await?;
        let first = defined(&store).await?;
        assert!(first.contains("SIGNIN"), "{first}");

        // A shorter session, applied over the one the connect left behind.
        let shorter = tenant_access()
            .with_session("60s")
            .to_surql_overwrite()
            .map_err(map)?;
        store
            .query_rows::<serde_json::Value>(&shorter, std::collections::BTreeMap::new())
            .await?;
        let changed = defined(&store).await?;
        assert_ne!(changed, first, "the redefinition reached the store");

        // The schema, applied again, restores it.
        store.ensure_schema().await?;
        assert_eq!(defined(&store).await?, first);
        // An embedded store's sessions have no end: one that ran out there
        // took the owner's view of the one connection with it.
        assert!(
            !first.contains("FOR SESSION 3600s") && !first.contains("FOR SESSION 1h"),
            "{first}"
        );
        Ok(())
    }

    /// Why an embedded store's sessions are given no end. On the engine's one
    /// connection a record session that has run out is not left by
    /// invalidating it: the owner's view answers "the session has expired"
    /// too, until some record signs in again. With no end to run out, the
    /// owner's view is there after any wait.
    ///
    /// The first half states the engine's behaviour as it is. If it fails,
    /// the engine has changed and [`tenant_access_embedded`] may no longer be
    /// needed; the second half is what Antumbra relies on.
    #[tokio::test]
    async fn an_ended_session_takes_the_owners_view_with_it_and_an_endless_one_does_not(
    ) -> Result<()> {
        use crate::repo::principal;
        use antumbra_core::{TenantId, UserId};
        let store = crate::testing::mem_store_of(4).await?;
        let (tenant, user) = (TenantId::new("ws:a"), UserId::new("user:a"));
        principal::provision(&store, &tenant, &user).await?;
        let nothing = std::collections::BTreeMap::new;

        // A server's definition, with its hour cut to a second.
        let ends = tenant_access()
            .with_session("1s")
            .to_surql_overwrite()
            .map_err(map)?;
        store
            .query_rows::<serde_json::Value>(&ends, nothing())
            .await?;
        store.signin(&tenant, &user).await?;
        store.signin_root().await?;
        tokio::time::sleep(std::time::Duration::from_millis(2200)).await;
        let owner = principal::is_member(&store, &tenant, &user).await;
        assert!(
            owner
                .as_ref()
                .is_err_and(|e| e.to_string().contains("expired")),
            "the engine now leaves an ended session when it is invalidated: {owner:?}"
        );
        // Only a record signing in again brings the connection back, and only
        // for that session's second: SurrealDB 4 ends a statement that runs
        // past it, and applying the whole schema takes longer than that in a
        // debug build. So the endless definition goes back in one statement
        // first, and a record signs in under it before the schema is applied.
        store.signin(&tenant, &user).await?;
        store.signin_root().await?;
        let endless = tenant_access_embedded().to_surql_overwrite().map_err(map)?;
        store
            .query_rows::<serde_json::Value>(&endless, nothing())
            .await?;
        store.signin(&tenant, &user).await?;
        store.signin_root().await?;

        // What an embedded store is given: the same wait, and the owner's
        // view is there, and a member is still a member.
        store.ensure_schema().await?;
        store.signin(&tenant, &user).await?;
        store.signin_root().await?;
        tokio::time::sleep(std::time::Duration::from_millis(2200)).await;
        assert!(principal::is_member(&store, &tenant, &user).await?);
        Ok(())
    }

    /// The read rule is built from the subqueries the readable-compartment
    /// lists share with it, and reads exactly as it did written out whole.
    #[test]
    fn the_read_rule_is_unchanged_by_sharing_its_subqueries() -> Result<()> {
        let before = r"tenant_id = $auth.tenant AND ((compartment = NONE AND $auth.guest != true) OR (compartment != NONE AND type::record('compartment', string::replace(compartment, /[:\/\\| ]/, '_')).owner = $auth.user AND type::record('compartment', string::replace(compartment, /[:\/\\| ]/, '_')).deleted_at IS NONE) OR compartment IN (SELECT VALUE compartment FROM grant WHERE tenant_id = $auth.tenant AND grantee = $auth.user AND deleted_at IS NONE) OR (compartment IN (SELECT VALUE subject_id FROM hive_offer WHERE tenant_id = $auth.tenant AND subject_kind = 'compartment' AND status = 'accepted' AND offered_by IN (SELECT VALUE user FROM hive_membership WHERE tenant_id = $auth.tenant AND opted_in = true) AND $auth.tenant IN (SELECT VALUE tenant_id FROM hive WHERE enabled = true)) AND $auth.guest != true))";
        assert_eq!(memory_select_rule(), before);
        assert!(before.contains(&granted_compartments("$auth.tenant", "$auth.user")));
        assert!(before.contains(&hive_compartments("$auth.tenant")));
        assert_eq!(
            owned_compartments("$t", "$u"),
            "SELECT VALUE key FROM compartment WHERE tenant_id = $t AND owner = $u AND deleted_at IS NONE"
        );
        Ok(())
    }

    /// Every subquery a rule asks of the grant, compartment or memory table
    /// names the tenant itself, so no rule leans on the inner table's own
    /// permission to keep another tenant's rows out of the answer.
    #[test]
    fn every_rule_subquery_names_the_tenant() -> Result<()> {
        let rules = [
            memory_select_rule(),
            MEMORY_WRITE_RULE.to_string(),
            EDGE_LINK_RULE.to_string(),
            COMPARTMENT_OWNER_RULE.to_string(),
        ];
        for rule in &rules {
            for (n, fragment) in rule.split("(SELECT VALUE").enumerate().skip(1) {
                let body = fragment.split(')').next().unwrap_or(fragment);
                assert!(
                    body.contains("tenant_id"),
                    "subquery {n} of `{rule}` names no tenant: {body}"
                );
            }
        }
        Ok(())
    }

    /// The edge delete rule is the edge write rule: a member may unlink only
    /// an edge whose target they may write, so an edge into another member's
    /// private memory survives their `DELETE` and goes under its owner's.
    #[tokio::test]
    async fn a_member_cannot_delete_an_edge_into_a_memory_they_cannot_write() -> Result<()> {
        use crate::repo::{compartment, edge, memory};
        use antumbra_core::{
            Compartment, CompartmentId, EdgeType, Memory, MemoryEdge, MemoryNetwork, TenantId,
            UserId,
        };

        let store = crate::testing::mem_store_of(4).await?;
        let tenant = TenantId::new("ws:org");
        let (lily, oslo) = (UserId::new("user:lily"), UserId::new("user:oslo"));
        crate::testing::members(&store, &tenant, &[&lily, &oslo]).await?;
        let now = chrono::Utc::now();
        let private = CompartmentId::new("comp:lily-private");
        compartment::create(
            &store,
            &Compartment::new(
                private.clone(),
                tenant.clone(),
                lily.clone(),
                "lily private",
                now,
            ),
        )
        .await?;
        for (id, comp) in [("memory:shared", None), ("memory:salary", Some(private))] {
            let mut m = Memory::new(id, tenant.clone(), MemoryNetwork::World, id, 0.9, now);
            m.compartment = comp;
            m.embedding = Some(vec![1.0, 0.0, 0.0, 0.0]);
            memory::upsert(&store, &m).await?;
        }
        edge::relate(
            &store,
            &MemoryEdge::new(
                tenant.clone(),
                "memory:shared",
                "memory:salary",
                EdgeType::References,
                1.0,
                now,
            ),
        )
        .await?;
        let edges = |store: &crate::Store| {
            let store = store.clone();
            async move { edge::all_unscoped(&store).await.map(|e| e.len()) }
        };
        assert_eq!(edges(&store).await?, 1);

        // oslo may not write lily's private memory, so may not unlink an edge
        // into it: the engine leaves the row, without an error.
        store.signin(&tenant, &oslo).await?;
        store
            .query_rows::<serde_json::Value>(
                "DELETE memory_edge",
                std::collections::BTreeMap::new(),
            )
            .await?;
        store.invalidate().await?;
        assert_eq!(
            edges(&store).await?,
            1,
            "the edge survived a member's delete"
        );

        // lily, who may write the target, may unlink it.
        store.signin(&tenant, &lily).await?;
        store
            .query_rows::<serde_json::Value>(
                "DELETE memory_edge",
                std::collections::BTreeMap::new(),
            )
            .await?;
        store.invalidate().await?;
        assert_eq!(edges(&store).await?, 0, "the owner's delete lands");
        Ok(())
    }

    #[test]
    fn memory_table_carries_engine_enforced_tenant_permissions() -> Result<()> {
        let stmts = schema_statements(EMBED_DIM as u32)?;
        let Some(define) = stmts
            .iter()
            .find(|s| s.starts_with("DEFINE TABLE") && s.contains(" memory "))
        else {
            return Err(antumbra_core::AntumbraError::other(
                "no memory DEFINE TABLE statement",
            ));
        };
        // The clause renders inline on DEFINE TABLE (valid SurrealQL), not as a
        // malformed `DEFINE FIELD PERMISSIONS ...` statement. (Actions are
        // emitted in BTreeMap order, so don't assume select is first.)
        assert!(define.contains("PERMISSIONS FOR"));
        assert!(define.contains("FOR select WHERE tenant_id = $auth.tenant"));
        assert!(define.contains("FOR create WHERE tenant_id = $auth.tenant"));
        assert!(define.contains("FOR update WHERE tenant_id = $auth.tenant"));
        assert!(define.contains("FOR delete WHERE tenant_id = $auth.tenant"));
        assert!(!stmts.iter().any(|s| s.contains("DEFINE FIELD PERMISSIONS")));
        Ok(())
    }
}
