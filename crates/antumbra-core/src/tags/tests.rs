use super::*;
use crate::behavior::{status_evidence, Status};
use crate::depgraph::{Claim, Source};
use crate::{TenantId, UserId};
use anyhow::Context as _;
use chrono::Utc;

fn memory(network: MemoryNetwork, content: &str) -> Memory {
    Memory::new("memory:t", "ws:1", network, content, 0.6, Utc::now())
}

fn names_of(m: &Memory) -> Vec<String> {
    names(m)
}

#[test]
fn normalize_keeps_what_a_tag_may_hold() -> anyhow::Result<()> {
    assert_eq!(normalize("  Hooks ").as_deref(), Some("hooks"));
    assert_eq!(normalize("#Compartments").as_deref(), Some("compartments"));
    assert_eq!(
        normalize("session  start").as_deref(),
        Some("session-start")
    );
    assert_eq!(normalize("--release--").as_deref(), Some("release"));
    assert_eq!(
        normalize("oneiriq:antumbra").as_deref(),
        Some("oneiriq:antumbra")
    );
    assert_eq!(normalize("v0.5.3").as_deref(), Some("v0.5.3"));
    assert_eq!(normalize("Grüße").as_deref(), Some("grüße"));
    for not in [
        "",
        "   ",
        "#",
        "a:b:c",
        "c++",
        "what?",
        "a,b",
        &"x".repeat(49),
        "none",
        " None ",
    ] {
        assert_eq!(normalize(not), None, "{not:?}");
    }
    assert!(normalize(&"x".repeat(48)).is_some());
    // An `org:name` tag may run longer: a repository's path can.
    let long = format!("group/sub:{}", "x".repeat(MAX_REPO_TAG_CHARS - 10));
    assert_eq!(normalize(&long).as_deref(), Some(long.as_str()));
    assert_eq!(normalize(&format!("{long}x")), None);
    Ok(())
}

#[test]
fn a_long_repository_path_is_still_its_tag_and_never_the_machine() -> anyhow::Result<()> {
    let slug = "gitlab.com/my-company/platform-team/infrastructure-terraform-modules";
    let tag = "my-company/platform-team:infrastructure-terraform-modules";
    assert_eq!(repo_tag(slug).as_deref(), Some(tag));
    let anchored = memory(MemoryNetwork::World, "The module pins the provider.")
        .by("user:a", "laptop")
        .with_evidence(vec![GitProvenance::new(slug, "0123abc").to_evidence()]);
    let tags = of(&anchored);
    assert_eq!(tags.first().map(|t| t.name.as_str()), Some(tag));
    assert!(has_all(&tags, &wanted(&[tag.to_string()])));
    // An anchor whose slug makes no tag gives no scope tag, not the machine.
    let odd = memory(MemoryNetwork::World, "x")
        .by("user:a", "laptop")
        .with_evidence(vec![
            GitProvenance::new("github.com/o/r~x", "0123abc").to_evidence()
        ]);
    assert!(
        !of(&odd).iter().any(|t| t.facet == Facet::Device),
        "{:?}",
        of(&odd)
    );
    Ok(())
}

#[test]
fn a_records_clock_is_not_moved_by_tagging_it() -> anyhow::Result<()> {
    let claim = Claim::new("github.com/o/a", "github.com/o/b", Source::Declared, "");
    let edge = memory(MemoryNetwork::World, &claim.content()).with_evidence(claim.evidence(None));
    let behavior = memory(MemoryNetwork::Opinion, "Never stack a pull request.")
        .with_evidence(vec![status_evidence(Status::Proposed)]);
    let counter = memory(MemoryNetwork::World, "[skill-use:review] 3").volatile(true);
    for record in [edge, behavior, counter] {
        let Err(AntumbraError::Rejected(why)) = edit(&record, &["infra".into()], &[]) else {
            anyhow::bail!("a record was tagged: {}", record.content);
        };
        assert!(why.contains("record"), "{why}");
    }
    // A handoff keeps no such clock, and is tagged like any memory.
    let handoff = memory(MemoryNetwork::Bank, "Rerun it.")
        .with_evidence(vec![handoff::for_evidence("desktop")]);
    assert_eq!(
        edit(&handoff, &["gpu".into()], &[])?,
        vec!["gpu".to_string()]
    );
    Ok(())
}

#[test]
fn a_full_memory_can_still_take_a_derived_tag_away() -> anyhow::Result<()> {
    let m = memory(MemoryNetwork::Bank, "v0.5.3 is tagged and published.").by("user:a", "laptop");
    let many: Vec<String> = (0..40).map(|i| format!("t{i}")).collect();
    let m = m.clone().with_tags(for_new(&m, &many));
    assert_eq!(m.tags.len(), MAX_STORED);
    let stored = edit(&m, &[], &["release".into()])?;
    assert!(stored.contains(&"-release".to_string()));
    assert!(!names(&m.clone().with_tags(stored)).contains(&"release".to_string()));
    let Err(AntumbraError::Rejected(_)) = edit(&m, &["one-more".into()], &[]) else {
        anyhow::bail!("a 17th tag of its own was kept");
    };
    Ok(())
}

#[test]
fn a_repository_is_its_owner_and_name() -> anyhow::Result<()> {
    assert_eq!(
        repo_tag("github.com/Oneiriq/antumbra.git").as_deref(),
        Some("oneiriq:antumbra")
    );
    assert_eq!(
        repo_tag("gitlab.com/group/sub/name").as_deref(),
        Some("group/sub:name")
    );
    assert_eq!(repo_tag("owner/name").as_deref(), Some("owner:name"));
    assert_eq!(repo_tag("name").as_deref(), Some("name"));
    assert_eq!(repo_tag(""), None);
    Ok(())
}

#[test]
fn a_machine_is_its_host_name() -> anyhow::Result<()> {
    assert_eq!(device_tag(" Laptop ").as_deref(), Some("laptop"));
    assert_eq!(device_tag(""), None, "no host is no machine");
    assert_eq!(device_tag("any"), None);
    Ok(())
}

#[test]
fn an_anchored_memory_is_tagged_with_its_repository_not_its_machine() -> anyhow::Result<()> {
    let anchored = memory(MemoryNetwork::World, "The recall pool widens for scope.")
        .by("user:a", "laptop")
        .with_evidence(vec![GitProvenance::new("github.com/o/r", "0123abc")
            .on_branch("main")
            .to_evidence()]);
    let tags = of(&anchored);
    assert_eq!(
        tags.first().map(|t| (t.facet, t.name.as_str())),
        Some((Facet::Repo, "o:r"))
    );
    assert!(!tags.iter().any(|t| t.facet == Facet::Device));

    let loose =
        memory(MemoryNetwork::World, "The NAS answers on port 5000.").by("user:a", "Laptop");
    let tags = of(&loose);
    assert_eq!(
        tags.first().map(|t| (t.facet, t.name.as_str())),
        Some((Facet::Device, "laptop"))
    );
    Ok(())
}

#[test]
fn a_memory_is_tagged_with_the_agent_it_was_written_through() -> anyhow::Result<()> {
    // Anchored or not: where a memory applies does not depend on the agent.
    let anchored = memory(MemoryNetwork::World, "The recall pool widens for scope.")
        .by("user:a", "laptop")
        .through(Some("codex-mcp-client"))
        .with_evidence(vec![
            GitProvenance::new("github.com/o/r", "0123abc").to_evidence()
        ]);
    let tags = of(&anchored);
    let by: Vec<(Facet, &str)> = tags
        .iter()
        .filter(|t| t.facet != Facet::Kind)
        .map(|t| (t.facet, t.name.as_str()))
        .collect();
    assert_eq!(by, vec![(Facet::Repo, "o:r"), (Facet::Agent, "via:codex")]);

    let loose = memory(MemoryNetwork::World, "The NAS answers on port 5000.")
        .by("user:a", "laptop")
        .through(Some("antigravity"));
    let tags = of(&loose);
    assert!(tags
        .iter()
        .any(|t| t.facet == Facet::Agent && t.name == "via:antigravity" && t.derived));
    assert!(has_all(&tags, &["laptop".into(), "via:antigravity".into()]));

    // Taken away by a person, it stays away.
    let taken = loose.clone().with_tags(vec!["-via:antigravity".into()]);
    assert!(!of(&taken).iter().any(|t| t.facet == Facet::Agent));

    // A memory written before writes were stamped with an agent has none.
    let old = memory(MemoryNetwork::World, "The NAS answers on port 5000.").by("user:a", "laptop");
    assert!(!of(&old).iter().any(|t| t.facet == Facet::Agent));
    assert_eq!(agent_tag("Claude Code").as_deref(), Some("via:claude"));

    // The agent's bare name is a topic: a writer's own is kept, and finds
    // what is about the agent and not all it wrote.
    let wrote = memory(MemoryNetwork::World, "Hooks time out after ten seconds.")
        .by("user:a", "laptop")
        .through(Some("claude-code"));
    assert!(!has_all(&of(&wrote), &["claude".into()]));
    let topics = for_new(&wrote, &["claude".into(), "via:claude".into()]);
    assert_eq!(topics, vec!["claude".to_string()]);
    let about = wrote.with_tags(topics);
    assert!(has_all(
        &of(&about),
        &["claude".into(), "via:claude".into()]
    ));
    assert_eq!(Facet::parse("Agent"), Some(Facet::Agent));
    Ok(())
}

#[test]
fn records_are_tagged_by_their_marks_alone() -> anyhow::Result<()> {
    let behavior = memory(
        MemoryNetwork::Opinion,
        "Never stack a pull request. Release it.",
    )
    .with_evidence(vec![status_evidence(Status::Accepted)]);
    assert_eq!(kinds(&behavior), vec![Kind::Behavior]);

    let claim = Claim::new("github.com/o/a", "github.com/o/b", Source::Declared, "");
    let edge = memory(MemoryNetwork::World, &claim.content()).with_evidence(claim.evidence(None));
    assert_eq!(kinds(&edge), vec![Kind::Dependency]);

    let handoff = memory(MemoryNetwork::Bank, "Rerun the release on the GPU box.")
        .with_evidence(vec![handoff::for_evidence("desktop")]);
    assert_eq!(kinds(&handoff), vec![Kind::Handoff]);
    let in_compartment = memory(MemoryNetwork::Bank, "Rerun it.").in_compartment(
        handoff::compartment_id(&TenantId::new("ws:1"), &UserId::new("user:a")),
    );
    assert_eq!(kinds(&in_compartment), vec![Kind::Handoff]);

    let counter = memory(MemoryNetwork::World, "[skill-use:review] 3").volatile(true);
    assert_eq!(kinds(&counter), vec![Kind::Housekeeping]);
    Ok(())
}

#[test]
fn the_opening_says_what_kind_of_note_it_is() -> anyhow::Result<()> {
    let cases: &[(MemoryNetwork, &str, &[Kind])] = &[
        (
            MemoryNetwork::Opinion,
            "[feedback] Run the E2E stack before opening a pull request.",
            &[Kind::Convention],
        ),
        (
            MemoryNetwork::World,
            "Root cause of the empty skills page: the hook took the token only from the flag.",
            &[Kind::Bug],
        ),
        (
            MemoryNetwork::Bank,
            "v0.5.3 is tagged and published: the release succeeded on all five targets.",
            &[Kind::Release],
        ),
        (
            MemoryNetwork::World,
            "Decision: tags are derived when read, rather than stored, because a better reading must apply to old memories.",
            &[Kind::Decision],
        ),
        (
            MemoryNetwork::Bank,
            "Measured recall@10 on 2,000 memories: the dense leg went from 0.882 to 0.411 when calibrated.",
            &[Kind::Measurement],
        ),
        (
            MemoryNetwork::World,
            "Session state snapshot: the store work is done; next steps are the dashboard and the tests.",
            &[Kind::Progress],
        ),
        (
            MemoryNetwork::World,
            "Install the CLI with the installer, then configure the hooks in settings.json.",
            &[Kind::Setup],
        ),
    ];
    for (network, content, want) in cases {
        let got = kinds(&memory(*network, content));
        assert_eq!(&got, want, "{content}");
    }
    Ok(())
}

#[test]
fn a_word_deep_in_a_long_note_does_not_make_it_a_rule() -> anyhow::Result<()> {
    let filler = "The handler reads the page in order and writes each row. ".repeat(10);
    let content = format!(
        "The importer reads every page of the export into rows.\n{filler}It must never skip a row."
    );
    let got = kinds(&memory(MemoryNetwork::World, &content));
    assert!(!got.contains(&Kind::Convention), "{got:?}");
    Ok(())
}

#[test]
fn a_note_that_says_nothing_of_its_kind_has_none() -> anyhow::Result<()> {
    assert!(kinds(&memory(
        MemoryNetwork::World,
        "The NAS answers on port 5000."
    ))
    .is_empty());
    Ok(())
}

#[test]
fn stored_tags_follow_derived_ones_and_negations_hide_them() -> anyhow::Result<()> {
    let m = memory(MemoryNetwork::Bank, "v0.5.3 is tagged and published.")
        .by("user:a", "laptop")
        .with_tags(vec![
            "hooks".into(),
            "-release".into(),
            "decision".into(),
            "o:other".into(),
        ]);
    let tags = of(&m);
    let by: Vec<(Facet, &str, bool)> = tags
        .iter()
        .map(|t| (t.facet, t.name.as_str(), t.derived))
        .collect();
    // A stored `o:other` has a repository's shape but no anchor: a topic.
    assert_eq!(
        by,
        vec![
            (Facet::Device, "laptop", true),
            (Facet::Kind, "decision", false),
            (Facet::Topic, "hooks", false),
            (Facet::Topic, "o:other", false),
        ]
    );
    assert!(has_all(&tags, &["laptop".into(), "hooks".into()]));
    assert!(!has_all(&tags, &["release".into()]), "taken away");
    assert!(has_all(&tags, &[]));
    Ok(())
}

#[test]
fn a_writers_tags_are_cleaned_and_what_is_derived_is_not_stored() -> anyhow::Result<()> {
    let m = memory(MemoryNetwork::Bank, "v0.5.3 is tagged and published.").by("user:a", "laptop");
    let kept = for_new(
        &m,
        &[
            "Hooks".into(),
            "hooks".into(),
            "what?".into(),
            "release".into(),
            "Laptop".into(),
            " dashboard ".into(),
        ],
    );
    assert_eq!(kept, vec!["hooks".to_string(), "dashboard".to_string()]);
    let many: Vec<String> = (0..40).map(|i| format!("t{i}")).collect();
    assert_eq!(for_new(&m, &many).len(), MAX_STORED);
    Ok(())
}

#[test]
fn a_filter_keeps_what_cannot_be_a_tag_so_it_matches_nothing() -> anyhow::Result<()> {
    let filter = wanted(&["Hooks".into(), " ".into(), "what?".into(), "hooks".into()]);
    assert_eq!(filter, vec!["hooks".to_string(), "what?".to_string()]);
    let m = memory(MemoryNetwork::World, "x").with_tags(vec!["hooks".into()]);
    assert!(
        !has_all(&of(&m), &filter),
        "an impossible tag narrows to nothing"
    );
    assert!(wanted(&[" ".into()]).is_empty(), "blanks are no filter");
    Ok(())
}

#[test]
fn editing_negates_a_derived_tag_and_drops_a_stored_one() -> anyhow::Result<()> {
    let m = memory(MemoryNetwork::Bank, "v0.5.3 is tagged and published.")
        .by("user:a", "laptop")
        .with_tags(vec!["hooks".into()]);
    let stored = edit(
        &m,
        &["Dashboard".into()],
        &["release".into(), "hooks".into()],
    )?;
    assert_eq!(
        stored,
        vec!["-release".to_string(), "dashboard".to_string()]
    );
    let m = m.with_tags(stored);
    assert!(!names_of(&m).contains(&"release".to_string()));

    // Adding a derived tag back drops its negation and stores nothing else.
    let stored = edit(&m, &["release".into()], &[])?;
    assert_eq!(stored, vec!["dashboard".to_string()]);
    let m = m.with_tags(stored);
    assert!(names_of(&m).contains(&"release".to_string()));

    // A tag in both lists is added; taking away what is not there is nothing.
    assert_eq!(
        edit(&m, &["x".into()], &["x".into(), "absent".into()])?,
        vec!["dashboard".to_string(), "x".to_string()]
    );

    let Err(AntumbraError::Rejected(why)) = edit(&m, &["what?".into()], &[]) else {
        anyhow::bail!("a tag that is not one was accepted");
    };
    assert!(why.contains("what?"), "{why}");
    let many: Vec<String> = (0..MAX_STORED).map(|i| format!("t{i}")).collect();
    let Err(AntumbraError::Rejected(_)) = edit(&m, &many, &[]) else {
        anyhow::bail!("more than the most a memory keeps was accepted");
    };
    Ok(())
}

#[test]
fn the_cues_build_one_matcher_and_none_is_listed_twice() -> anyhow::Result<()> {
    let Some(matcher) = MATCHER.as_ref() else {
        anyhow::bail!("the cue table did not build a matcher");
    };
    let mut seen = BTreeSet::new();
    for cues in CUES {
        for phrase in cues.anywhere.iter().chain(cues.opening) {
            assert!(seen.insert(*phrase), "`{phrase}` is listed twice");
            assert_eq!(*phrase, phrase.to_lowercase(), "cues are lowercase");
        }
    }
    assert_eq!(matcher.patterns.len(), seen.len());
    for kind in Kind::ALL.into_iter().take(7) {
        assert!(CUES.iter().any(|c| c.kind == kind), "{kind} has no cues");
    }
    Ok(())
}

#[test]
fn cues_are_found_whole_and_in_any_case() -> anyhow::Result<()> {
    let at = |content: &str, kind: Kind| -> u32 {
        scores(content, MemoryNetwork::World)
            .into_iter()
            .find(|(k, _)| *k == kind)
            .map_or(0, |(_, s)| s)
    };
    assert_eq!(at("ROOT CAUSE found.", Kind::Bug), OPENING_WEIGHT);
    assert_eq!(
        at("Debugging the parser.", Kind::Bug),
        0,
        "not inside a word"
    );
    // Past the opening, an anywhere cue counts once and an opening cue not at all.
    let deep = format!("{} a regression and a crash.", "x ".repeat(OPENING_CHARS));
    assert_eq!(at(&deep, Kind::Bug), 1);
    // Twice is once.
    assert_eq!(
        at("A regression, another regression.", Kind::Bug),
        OPENING_WEIGHT
    );
    Ok(())
}

#[test]
fn a_rule_shaped_opening_and_a_bracket_name_a_convention() -> anyhow::Result<()> {
    let rule = memory(
        MemoryNetwork::World,
        "Never stack a pull request on another one.",
    );
    assert_eq!(kinds(&rule), vec![Kind::Convention]);
    let bracketed = memory(
        MemoryNetwork::World,
        "[Decision] Keep the store schemaless.",
    );
    assert_eq!(kinds(&bracketed), vec![Kind::Decision]);
    // A bracket names its kind once, however many of its words it holds.
    let twice = scores("[standing workflow] x", MemoryNetwork::World);
    assert!(
        twice.contains(&(Kind::Convention, BRACKET_SCORE)),
        "{twice:?}"
    );
    Ok(())
}

#[test]
fn a_stored_tag_is_grouped_by_what_it_names() -> anyhow::Result<()> {
    assert_eq!(facet_of_stored("decision"), Facet::Kind);
    assert_eq!(
        facet_of_stored("rust:async"),
        Facet::Topic,
        "only an anchor makes a repository"
    );
    assert_eq!(facet_of_stored("hooks"), Facet::Topic);
    for kind in Kind::ALL {
        assert_eq!(Kind::parse(kind.as_str()), Some(kind));
        assert_eq!(kind.to_string(), kind.as_str());
    }
    assert_eq!(Kind::parse("nonsense"), None);
    for facet in Facet::ALL {
        assert_eq!(Facet::parse(facet.as_str()), Some(facet));
    }
    assert_eq!(Facet::parse(" Repo "), Some(Facet::Repo));
    assert_eq!(Facet::parse("nonsense"), None);
    Ok(())
}

/// How the tagger reads a real store. Write one with `antumbra export --out
/// <file>` and run with `ANTUMBRA_EXPORT=<file>` and `--ignored --nocapture`:
/// prints each kind's share, how many memories have no kind, and a few
/// openings of each kind to judge by eye.
#[test]
#[ignore = "reads a store export; set ANTUMBRA_EXPORT"]
fn measure_on_an_export() -> anyhow::Result<()> {
    let Ok(path) = std::env::var("ANTUMBRA_EXPORT") else {
        println!("ANTUMBRA_EXPORT unset -- skipped");
        return Ok(());
    };
    let text = std::fs::read_to_string(&path).with_context(|| format!("the export {path}"))?;
    let mut memories = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).context("a line of the export")?;
        let Some(content) = v["content"].as_str() else {
            continue; // the header
        };
        let network = match v["network"].as_str() {
            Some("opinion") => MemoryNetwork::Opinion,
            Some("bank") => MemoryNetwork::Bank,
            _ => MemoryNetwork::World,
        };
        // An export writes the anchor as an object, not an evidence entry.
        let p = &v["provenance"];
        let evidence: Vec<String> = match (p["repo"].as_str(), p["commit"].as_str()) {
            (Some(repo), Some(commit)) => {
                let mut anchor = GitProvenance::new(repo, commit);
                if let Some(branch) = p["branch"].as_str() {
                    anchor = anchor.on_branch(branch);
                }
                vec![anchor.to_evidence()]
            }
            _ => Vec::new(),
        };
        let mut m = memory(network, content)
            .with_evidence(evidence)
            .volatile(v["volatile"].as_bool().unwrap_or(false));
        if let Some(host) = v["host"].as_str() {
            m = m.by("user:a", host);
        }
        if v["compartment"].as_str() == Some(handoff::COMPARTMENT_NAME) {
            m = m.in_compartment(handoff::compartment_id(
                &TenantId::new("ws:1"),
                &UserId::new("user:a"),
            ));
        }
        memories.push(m);
    }
    let started = std::time::Instant::now();
    let tagged: Vec<Vec<Tag>> = memories.iter().map(of).collect();
    let took = started.elapsed();
    let total = memories.len().max(1);
    let mut by_kind: std::collections::BTreeMap<String, Vec<usize>> = Default::default();
    let mut by_scope: std::collections::BTreeMap<String, usize> = Default::default();
    let mut none = 0usize;
    let mut two = 0usize;
    for (i, tags) in tagged.iter().enumerate() {
        let kinds: Vec<&Tag> = tags.iter().filter(|t| t.facet == Facet::Kind).collect();
        if kinds.is_empty() {
            none += 1;
        }
        if kinds.len() == 2 {
            two += 1;
        }
        for t in kinds {
            by_kind.entry(t.name.clone()).or_default().push(i);
        }
        for t in tags
            .iter()
            .filter(|t| matches!(t.facet, Facet::Repo | Facet::Device))
        {
            *by_scope
                .entry(format!("{}:{}", t.facet.as_str(), t.name))
                .or_default() += 1;
        }
    }
    println!("{} memories tagged in {took:?}", memories.len());
    println!(
        "no kind: {none} ({:.1}%), two kinds: {two}",
        100.0 * none as f64 / total as f64
    );
    for (kind, ids) in &by_kind {
        println!(
            "{kind:>13}: {:>5} ({:.1}%)",
            ids.len(),
            100.0 * ids.len() as f64 / total as f64
        );
    }
    let mut scopes: Vec<(&String, &usize)> = by_scope.iter().collect();
    scopes.sort_by(|a, b| b.1.cmp(a.1));
    for (scope, n) in scopes.iter().take(15) {
        println!("  {scope}: {n}");
    }
    let sample = std::env::var("ANTUMBRA_EXPORT_SAMPLE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4usize);
    for (kind, ids) in &by_kind {
        println!("\n== {kind}");
        let step = (ids.len() / sample.max(1)).max(1);
        for &i in ids.iter().step_by(step).take(sample) {
            let m = &memories[i];
            let opening = first_chars(&m.content, 140).replace('\n', " ");
            println!("  [{}] {opening}", names(m).join(" "));
        }
    }
    let unkinded: Vec<&Memory> = memories
        .iter()
        .zip(&tagged)
        .filter(|(_, t)| !t.iter().any(|t| t.facet == Facet::Kind))
        .map(|(m, _)| m)
        .collect();
    println!("\n== no kind");
    let step = (unkinded.len() / (sample * 2).max(1)).max(1);
    for m in unkinded.iter().step_by(step).take(sample * 2) {
        println!("  {}", first_chars(&m.content, 140).replace('\n', " "));
    }
    Ok(())
}
