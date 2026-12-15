//! `antumbra behave`: train a user's accepted behaviors into their private
//! standing expert. The work is `antumbra_serve::behave`; this
//! prints what it did and why. `--import` records behaviors from a file
//! instead, as the `record_behavior` tool would: accepted, or with
//! `--propose` proposed, for the user to accept.

use std::hash::{Hash, Hasher};

use clap::Args;
use serde_json::Value;

use antumbra_core::behavior::{normalize_scope, Spec, Status};
use antumbra_core::{MemoryId, TenantId, UserId};
use antumbra_store::repo::behavior as store_behavior;

#[derive(Args, Debug)]
pub struct BehaveArgs {
    #[arg(long)]
    pub tenant: String,
    #[arg(long)]
    pub user: String,
    /// A repository (`host/org/name`); omit for the behaviors that apply
    /// everywhere.
    #[arg(long)]
    pub scope: Option<String>,
    /// Record the behaviors in this JSON file, accepted, and stop: an array
    /// of `{rule, must, must_not, examples: [{task, answer}], violations,
    /// scope}`. Each is checked as `record_behavior` checks it. Importing the
    /// same rule again replaces it.
    #[arg(long)]
    pub import: Option<String>,
    /// With `--import`, record them proposed: for the user to accept, as a
    /// behavior drawn from older memories is, rather than one they stated.
    #[arg(long, default_value_t = false)]
    pub propose: bool,
    /// The adapter's LoRA rank. Nine behaviors were all learned at 16; 32 in
    /// one expert were not.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// Epochs over the examples and the replay: three taught four behaviors
    /// when this procedure was first run by hand.
    #[arg(long, default_value_t = 3)]
    pub rounds: usize,
    /// The longest answer generated: the base model's replay answers among
    /// them. One cut short would teach the expert to stop mid-answer, since
    /// training ends every answer it is given.
    #[arg(long, default_value_t = 256)]
    pub max_new_tokens: usize,
    /// The learning rate. Above 1.5e-4, a set of more than a few behaviors
    /// pulls the expert off the base model's answers everywhere else.
    #[arg(long, default_value_t = 1.5e-4)]
    pub lr: f64,
    /// How sure admission has to be, from a behavior's held-out counts, that
    /// the expert answers it worse than the base model before that refuses
    /// the set (above 0.5, below 1).
    #[arg(long, default_value_t = 0.9)]
    pub regression_confidence: f64,
    /// Which quantized forms of the base an admitted expert is measured on:
    /// `auto` (Q8_0 and Q6_K), `off`, `q8_0`, `q6_k`, `q4_k`, or several with
    /// commas.
    /// Each form is one more load of the base, and what it finds goes on the
    /// expert's card.
    #[arg(long, default_value = "auto")]
    pub drift: String,
    /// Whether the answers admission reads are read ahead, as the server
    /// that will serve the expert reads them (its `--serve-ahead`): `on` or
    /// `off`. It changes nothing but time, except on a CUDA device, where
    /// reading ahead decodes through passes of another width and an answer
    /// can differ in a word from the one a pass a token writes. Train as the
    /// server is set.
    #[arg(
        long,
        env = "ANTUMBRA_SERVE_AHEAD",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    pub serve_ahead: bool,
}

/// One behavior in an `--import` file.
struct Imported {
    spec: Spec,
    scope: Option<String>,
    /// The memories it was drawn from, when it came from the store.
    sources: Vec<String>,
}

/// An `--import` file's rows: each a spec, with the scope and the sources
/// beside it.
fn rows(text: &str) -> anyhow::Result<Vec<Imported>> {
    let parsed: Vec<Value> = serde_json::from_str(text)?;
    parsed
        .into_iter()
        .map(|v| {
            let scope = v.get("scope").and_then(Value::as_str).map(str::to_string);
            let sources = v
                .get("sources")
                .and_then(Value::as_array)
                .map(|xs| {
                    xs.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            Ok(Imported {
                spec: serde_json::from_value(v)?,
                scope,
                sources,
            })
        })
        .collect()
}

/// The id an imported behavior is stored under: the same user, scope and
/// rule land on the same record, so importing a file again replaces it. The
/// prefix keeps the spelling the records already stored were written with,
/// or an import would add a second copy of each instead of replacing it.
fn import_id(user: &str, scope: &str, rule: &str) -> MemoryId {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (user, scope, rule.trim()).hash(&mut h);
    MemoryId::new(format!("memory:behaviour-{:x}", h.finish()))
}

async fn import(url: &str, a: &BehaveArgs, path: &str) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let rows = rows(&text)?;
    let store = crate::connect(url).await?;
    let embedder = crate::make_embedder()?;
    let (tenant, user) = (
        TenantId::new(a.tenant.as_str()),
        UserId::new(a.user.as_str()),
    );
    let host = antumbra_core::this_host();
    let status = if a.propose {
        Status::Proposed
    } else {
        Status::Accepted
    };
    let mut refused = 0;
    for row in rows {
        let problems = row.spec.problems();
        if !problems.is_empty() {
            refused += 1;
            println!("refused: {}", row.spec.rule);
            for p in problems {
                println!("  {p}");
            }
            continue;
        }
        let scope = normalize_scope(row.scope.as_deref().or(a.scope.as_deref()));
        let id = import_id(user.as_str(), &scope, &row.spec.rule);
        let embedding = embedder
            .embed(&antumbra_core::behavior::content(&row.spec))
            .await?;
        store_behavior::record(
            &store,
            &tenant,
            &user,
            &host,
            // An import from a file, by a person at the command line: no
            // agent wrote it.
            None,
            id.clone(),
            &row.spec,
            status,
            &scope,
            None,
            &row.sources,
            embedding,
        )
        .await?;
        println!(
            "{} {} ({scope}): {}",
            status.as_str(),
            id.as_str(),
            row.spec.rule
        );
    }
    if refused > 0 {
        anyhow::bail!("{refused} behavior(s) refused; nothing was written for them");
    }
    Ok(())
}

pub async fn run(url: &str, a: BehaveArgs) -> anyhow::Result<()> {
    match a.import.clone() {
        Some(path) => import(url, &a, &path).await,
        None => train(url, a).await,
    }
}

#[cfg(feature = "models")]
async fn train(url: &str, a: BehaveArgs) -> anyhow::Result<()> {
    let store = crate::connect(url).await?;
    let embedder = crate::make_embedder()?;
    let scope = normalize_scope(a.scope.as_deref());
    let recipe =
        antumbra_core::behavior::Recipe::new(a.rank, a.rounds, a.lr, a.regression_confidence)
            .map_err(|e| anyhow::anyhow!("--rank/--rounds/--lr/--regression-confidence: {e}"))?;
    let cfg = antumbra_serve::RaftConfig {
        max_new_tokens: a.max_new_tokens,
        read_ahead: a.serve_ahead,
        ..antumbra_serve::behave::standing_config(&recipe)
    };
    let measure = antumbra_serve::ServeQuant::drift_from_setting(&a.drift)
        .map_err(|e| anyhow::anyhow!("--drift: {e}"))?;
    let report = antumbra_serve::behave::train_behaviors(
        &store,
        embedder.as_ref(),
        &TenantId::new(a.tenant.as_str()),
        &UserId::new(a.user.as_str()),
        &scope,
        &cfg,
        recipe.regression_confidence,
        &measure,
    )
    .await?;
    let Some(r) = report else {
        println!("no accepted behaviors in scope {scope}: nothing to teach");
        return Ok(());
    };
    println!(
        "{} behavior(s) in scope {scope}, with {} base answers replayed",
        r.behaviors.len(),
        r.replay
    );
    for b in &r.verdict.behaviors {
        println!(
            "  {:<40} held out: base {:.2} -> expert {:.2} {}",
            b.id,
            b.base,
            b.expert,
            if b.admitted { "learned" } else { "missed" }
        );
    }
    for c in &r.verdict.controls {
        println!(
            "  {:<40} base {:.2} -> expert {:.2}",
            c.family, c.base, c.expert
        );
    }
    match &r.expert {
        Some((id, uri)) => println!(
            "admitted: private expert {} ({uri}), holding the {} of {} behavior(s) it learned",
            id.as_str(),
            r.verdict.learned().len(),
            r.behaviors.len()
        ),
        None => {
            println!("not admitted, nothing minted:");
            for reason in &r.verdict.reasons {
                println!("  {reason}");
            }
        }
    }
    if !r.drift.is_empty() {
        println!("{}", antumbra_serve::behave::drift::describe(&r.drift));
    }
    // Left in place: a server started before this may still serve from it.
    if let Some(old) = &r.superseded {
        println!(
            "the adapter it replaces is still at {old}; remove it once no running server serves from it"
        );
    }
    Ok(())
}

#[cfg(not(feature = "models"))]
async fn train(_url: &str, _a: BehaveArgs) -> anyhow::Result<()> {
    anyhow::bail!("training behaviors requires building with --features models (candle + a GPU)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_imported_rule_keeps_its_id_and_a_scope_or_rule_changes_it() -> anyhow::Result<()> {
        let a = import_id("user:a", "everywhere", "Use --save-exact.");
        assert_eq!(a, import_id("user:a", "everywhere", " Use --save-exact.\n"));
        assert_ne!(
            a,
            import_id("user:a", "github.com/a/b", "Use --save-exact.")
        );
        assert_ne!(a, import_id("user:a", "everywhere", "Pin versions."));
        assert_ne!(a, import_id("user:b", "everywhere", "Use --save-exact."));
        Ok(())
    }

    #[test]
    fn an_import_row_carries_a_spec_an_optional_scope_and_its_sources() -> anyhow::Result<()> {
        let rows = rows(
            r#"[{"rule":"r","must":["x"],"examples":[{"task":"t","answer":"x"}],"violations":["y"],"scope":"github.com/a/b","sources":["memory:1","memory:2"]},
                {"rule":"s","must":["x"],"examples":[],"violations":[]}]"#,
        )?;
        assert_eq!(rows[0].scope.as_deref(), Some("github.com/a/b"));
        assert_eq!(rows[0].spec.examples.len(), 1);
        assert_eq!(rows[0].sources, ["memory:1", "memory:2"]);
        assert!(rows[1].scope.is_none());
        assert!(rows[1].sources.is_empty());
        assert!(!rows[1].spec.problems().is_empty());
        Ok(())
    }
}
