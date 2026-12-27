//! Tags: finding a memory again by where it applies, what kind of note it
//! is, and what it is about.
//!
//! Most of a memory's tags are DERIVED: read off the memory each time it is
//! shown and never stored, so every memory in a store has them the moment
//! this code runs, and none goes stale when the reading improves.
//!
//! - **Where it applies** ([`Facet::Repo`], [`Facet::Device`]): the
//!   repository its git anchor names, as `org:name` (`oneiriq:antumbra`); or,
//!   for a memory with no anchor, the machine it was written on. A memory
//!   about a repository is about it whichever machine wrote it down; a memory
//!   about nothing in git is most often about the machine.
//! - **What it was written through** ([`Facet::Agent`]): the coding agent
//!   that called the tool, as `via:claude` or `via:codex`, on every
//!   memory stamped with one ([`crate::agent`]). Where a memory applies does
//!   not depend on it, so a memory anchored to a repository carries it too.
//! - **What kind of note it is** ([`Facet::Kind`], [`Kind`]): a record's own
//!   kind exactly (`handoff`, `behavior`, `dependency`, `housekeeping`), and
//!   for prose up to two of `convention`, `decision`, `bug`, `release`,
//!   `setup`, `measurement`, `progress`, read from a leading `[feedback]`-style
//!   tag, the network, and cue phrases.
//!
//! The cue phrases are read mostly from the OPENING of a memory, where a note
//! says what it is. `behavior::candidate` measured why: on a store of 7,000
//! memories a cue word anywhere in the text picked 68% of it, because long
//! technical notes say "must" and "never" constantly. So the words that mean
//! something only as a headline (`never`, `fix`, `status`) count only there,
//! and a phrase deep in the body counts a third of one in the opening.
//!
//! The rest are STORED on the memory ([`Memory::tags`]): what its writer said
//! it is about (`store_memory`'s `tags`: an agent's topics, such as
//! `compartments` or `hooks`), and what a person added or took away in the
//! dashboard. Taking a derived tag away stores it negated (`-release`), so a
//! wrong reading is corrected by the person who saw it, without a model.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::LazyLock;

use aho_corasick::{AhoCorasick, AhoCorasickKind};
use serde::{Deserialize, Serialize};

use crate::behavior::{candidate, State};
use crate::depgraph::Edge;
use crate::elevation;
use crate::handoff::{self, HandoffState};
use crate::provenance::{normalize_repo, GitProvenance};
use crate::text::{first_chars, has_phrase, is_word};
use crate::{AntumbraError, Memory, MemoryNetwork, Result};

/// The longest a tag may be, in characters.
pub const MAX_TAG_CHARS: usize = 48;

/// The longest an `org:name` tag may be: a repository's group path and name,
/// which on a host that nests groups runs past [`MAX_TAG_CHARS`].
pub const MAX_REPO_TAG_CHARS: usize = 160;

/// The most tags a memory stores of its own (negations included). Derived
/// tags are not counted: they are not stored.
pub const MAX_STORED: usize = 16;

/// What a stored tag starts with when it takes a derived tag away.
pub const NOT: char = '-';

/// How much of a memory is its opening: about a headline and a sentence.
pub const OPENING_CHARS: usize = 220;

/// How much of a memory the body cues are read from. A cue past this is too
/// deep in a long note to say what the note is.
pub const BODY_CHARS: usize = 1_400;

/// A cue in the opening counts this many times one in the body.
const OPENING_WEIGHT: u32 = 3;

/// The least a kind must score to be a memory's tag: one cue in the opening,
/// or three different ones in the body.
const MIN_SCORE: u32 = 3;

/// A second kind is tagged only when it scores at least this share of the
/// first, in percent: a note is seldom two things equally, and a second tag
/// that is a stray word is worse than none.
const SECOND_SHARE: u32 = 60;

/// Which group of tags a tag belongs to: how a page lays them out and how a
/// caller can ask for one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Facet {
    /// The repository a memory is anchored to, `org:name`.
    Repo,
    /// The machine a memory with no anchor was written on.
    Device,
    /// The coding agent a memory was written through.
    Agent,
    /// What kind of note it is ([`Kind`]).
    Kind,
    /// What it is about, as its writer or a person tagged it.
    Topic,
}

impl Facet {
    /// Every group, in the order a page lays them out.
    pub const ALL: [Facet; 5] = [
        Facet::Repo,
        Facet::Device,
        Facet::Agent,
        Facet::Kind,
        Facet::Topic,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Facet::Repo => "repo",
            Facet::Device => "device",
            Facet::Agent => "agent",
            Facet::Kind => "kind",
            Facet::Topic => "topic",
        }
    }

    /// The group a name names, in either case.
    pub fn parse(name: &str) -> Option<Facet> {
        let name = name.trim().to_lowercase();
        Facet::ALL.into_iter().find(|f| f.as_str() == name)
    }
}

/// What kind of note a memory is. A closed set, so a page can lay the kinds
/// out and a caller can pick among them without guessing at spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// How to act: a rule, a preference, a correction.
    Convention,
    /// What was chosen and why.
    Decision,
    /// What broke and why: a defect, a root cause, an incident.
    Bug,
    /// What shipped: a version, a tag, a changelog, a merge.
    Release,
    /// How something is installed, configured or deployed, and where.
    Setup,
    /// What was measured or verified: a benchmark, an experiment, a result.
    Measurement,
    /// Where work stands: a snapshot, what is open, what is next.
    Progress,
    /// A note left for another of the user's machines.
    Handoff,
    /// A behavior record: a rule with a check, that an expert learns.
    Behavior,
    /// A dependency claim between two services.
    Dependency,
    /// The hooks' own counters and rules.
    Housekeeping,
}

impl Kind {
    /// Every kind, in the order a page lists them.
    pub const ALL: [Kind; 11] = [
        Kind::Convention,
        Kind::Decision,
        Kind::Bug,
        Kind::Release,
        Kind::Setup,
        Kind::Measurement,
        Kind::Progress,
        Kind::Handoff,
        Kind::Behavior,
        Kind::Dependency,
        Kind::Housekeeping,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Convention => "convention",
            Kind::Decision => "decision",
            Kind::Bug => "bug",
            Kind::Release => "release",
            Kind::Setup => "setup",
            Kind::Measurement => "measurement",
            Kind::Progress => "progress",
            Kind::Handoff => "handoff",
            Kind::Behavior => "behavior",
            Kind::Dependency => "dependency",
            Kind::Housekeeping => "housekeeping",
        }
    }

    /// The kind a tag names, when it names one.
    pub fn parse(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.as_str() == name)
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One of a memory's tags, with the group it belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Tag {
    pub facet: Facet,
    pub name: String,
    /// Whether the system read it off the memory rather than anyone storing
    /// it: a derived tag is taken away by negating it, a stored one by
    /// dropping it.
    pub derived: bool,
}

impl Tag {
    fn derived(facet: Facet, name: impl Into<String>) -> Self {
        Self {
            facet,
            name: name.into(),
            derived: true,
        }
    }
}

/// A tag as tags are kept: trimmed, lowercased, a leading `#` dropped, and
/// runs of spaces and dashes made one dash; letters, digits and `_ . / :`
/// kept, with at most one `:`. `None` for anything else, or for nothing, or
/// for more than [`MAX_TAG_CHARS`] characters ([`MAX_REPO_TAG_CHARS`] for an
/// `org:name` one, since a repository's path can be long). A leading `-` is
/// dropped too: a negation is how a removal is stored, never something a
/// caller types. `none` is not a tag: it is what every way of narrowing says
/// for "not set", here and on the Share page.
pub fn normalize(raw: &str) -> Option<String> {
    let lowered = raw.trim().trim_start_matches('#').to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    for c in lowered.chars() {
        if c.is_whitespace() || c == NOT {
            if !out.ends_with(NOT) {
                out.push(NOT);
            }
        } else if c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | ':') {
            out.push(c);
        } else {
            return None;
        }
    }
    let out = out.trim_matches(|c: char| matches!(c, '-' | '_' | '.' | '/' | ':'));
    let most = if out.contains(':') {
        MAX_REPO_TAG_CHARS
    } else {
        MAX_TAG_CHARS
    };
    let fits = !out.is_empty() && out.chars().count() <= most && out != NONE;
    (fits && out.matches(':').count() <= 1).then(|| out.to_string())
}

/// What a way of narrowing says for "not set", so never a tag.
pub const NONE: &str = "none";

/// The tag a repository slug is shown as: `github.com/oneiriq/antumbra` is
/// `oneiriq:antumbra`. The host is dropped (one person's repositories are
/// seldom on two hosts under one name), and a group nested deeper keeps its
/// path: `gitlab.com/group/sub/name` is `group/sub:name`.
pub fn repo_tag(slug: &str) -> Option<String> {
    let slug = normalize_repo(slug);
    let parts: Vec<&str> = slug.split('/').filter(|p| !p.is_empty()).collect();
    let tag = match parts.as_slice() {
        [] => return None,
        [name] => (*name).to_string(),
        [owner, name] => format!("{owner}:{name}"),
        [_host, owner @ .., name] => format!("{}:{name}", owner.join("/")),
    };
    normalize(&tag)
}

/// The tag a machine is shown as: its host name as handoffs compare them.
pub fn device_tag(host: &str) -> Option<String> {
    let host = handoff::normalize_host(host);
    (host != handoff::ANY)
        .then_some(host)
        .and_then(|h| normalize(&h))
}

/// The tag a coding agent is shown as: `via:` and its name as memories are
/// stamped with it ([`crate::agent::normalize`]). The bare name is left to
/// writers: a note about Claude is tagged `claude`, and most of what Claude
/// writes is not about Claude.
pub fn agent_tag(agent: &str) -> Option<String> {
    crate::agent::normalize(agent).and_then(|a| normalize(&format!("via:{a}")))
}

/// The group a STORED tag belongs to, read from the tag alone: a kind's name
/// is a kind, and anything else is a topic. A repository, a machine and an
/// agent are only ever derived tags, read off an anchor and a host: a topic such as
/// `rust:async` has the shape of `org:name` and is no repository.
pub fn facet_of_stored(name: &str) -> Facet {
    if Kind::parse(name).is_some() {
        Facet::Kind
    } else {
        Facet::Topic
    }
}

/// Cue phrases for one kind, matched as whole words in the lowercased text.
struct Cues {
    kind: Kind,
    /// Count in the opening, and a third as much in the body.
    anywhere: &'static [&'static str],
    /// Count only in the opening: words a long note uses for anything.
    opening: &'static [&'static str],
}

/// The cue table. Measured against a store of 9,372 memories: "verified" and
/// "passed" said a fact had been checked far more often than that it was a
/// measurement, "tagged" said as much about tags as about releases, and a
/// bare "never" or "must" in a headline was as often a fact about code as a
/// rule. Those are left out, or kept to the opening; a rule is found by the
/// shape of its sentence instead ([`crate::behavior::candidate::rule_sentences`]).
const CUES: &[Cues] = &[
    Cues {
        kind: Kind::Convention,
        anywhere: &[
            "convention",
            "conventions",
            "standing rule",
            "standing preference",
            "standing expectation",
            "standing authorization",
            "standing order",
            "user preference",
            "user feedback",
            "user correction",
            "user corrected",
            "corrected me",
            "the user wants",
            "the user prefers",
            "from now on",
            "going forward",
            "make it a rule",
            "the rule is",
            "pushed back",
            "directive",
        ],
        opening: &[
            "feedback",
            "correction",
            "preference",
            "preferences",
            "prefers",
            "rule",
            "rules",
            "lesson",
            "lessons",
            "policy",
            "guideline",
            "guidelines",
        ],
    },
    Cues {
        kind: Kind::Decision,
        anywhere: &[
            "decided",
            "we chose",
            "went with",
            "opted for",
            "trade-off",
            "tradeoff",
            "adr",
            "design decision",
            "rationale",
            "rejected because",
        ],
        opening: &[
            "decision",
            "decide",
            "design",
            "chose",
            "chosen",
            "picked",
            "verdict",
            "recommendation",
            "approach",
            "architecture",
            "plan",
            "proposal",
        ],
    },
    Cues {
        kind: Kind::Bug,
        anywhere: &[
            "root cause",
            "regression",
            "bug",
            "bugs",
            "panicked",
            "stack trace",
            "segfault",
            "incident",
            "incidents",
            "outage",
            "workaround",
            "flaky",
            "broke",
        ],
        opening: &[
            "fix", "fixed", "fixes", "broken", "crash", "crashed", "fails", "failed", "failing",
            "failure", "error", "issue", "wrong", "gotcha", "gotchas", "pitfall",
        ],
    },
    Cues {
        kind: Kind::Release,
        anywhere: &[
            "changelog",
            "release notes",
            "release branch",
            "release pr",
            "version bump",
        ],
        opening: &[
            "release",
            "released",
            "shipped",
            "tagged",
            "published",
            "merged",
            "upgrade",
        ],
    },
    Cues {
        kind: Kind::Setup,
        anywhere: &[
            "installer",
            "installed",
            "docker compose",
            "docker-compose",
            "environment variable",
            "settings.json",
            "configured",
            "deployed",
        ],
        opening: &[
            "install",
            "setup",
            "set up",
            "configure",
            "config",
            "configuration",
            "deploy",
            "deployment",
            "environment",
            "permissions",
            "settings",
            "path",
            "location",
            "lives",
        ],
    },
    Cues {
        kind: Kind::Measurement,
        anywhere: &[
            "measured",
            "benchmark",
            "benchmarks",
            "benchmarked",
            "baseline",
            "accuracy",
            "latency",
            "throughput",
            "p95",
            "recall@10",
            "tokens/s",
            "ablation",
        ],
        opening: &[
            "experiment",
            "experiments",
            "results",
            "result",
            "measurement",
            "measure",
            "eval",
            "evaluation",
            "evaluated",
        ],
    },
    Cues {
        kind: Kind::Progress,
        anywhere: &[
            "session state",
            "state snapshot",
            "next steps",
            "next step",
            "in progress",
            "left to do",
            "still to do",
            "continuity",
            "not yet committed",
            "picking up",
            "session close",
            "final state",
        ],
        opening: &[
            "status",
            "state",
            "snapshot",
            "progress",
            "todo",
            "wip",
            "remaining",
            "blocked",
            "started",
            "done",
            "complete",
            "completed",
            "finished",
            "milestone",
            "phase",
        ],
    },
];

/// Every cue as one matcher, and what each of its patterns is: the kind it
/// is for and whether it counts in the body. `None` only if the table could
/// not be built, which a test rules out; reading then finds no kinds rather
/// than failing a listing.
struct Matcher {
    automaton: AhoCorasick,
    patterns: Vec<(Kind, bool)>,
}

static MATCHER: LazyLock<Option<Matcher>> = LazyLock::new(|| {
    let mut phrases = Vec::new();
    let mut patterns = Vec::new();
    for cues in CUES {
        for (list, anywhere) in [(cues.anywhere, true), (cues.opening, false)] {
            for phrase in list {
                phrases.push(*phrase);
                patterns.push((cues.kind, anywhere));
            }
        }
    }
    // A DFA: a few hundred short patterns make a small one, and a listing
    // reads every memory of a store through it.
    let automaton = AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .kind(Some(AhoCorasickKind::DFA))
        .build(&phrases)
        .ok()?;
    Some(Matcher {
        automaton,
        patterns,
    })
});

/// Words in a leading `[...]` that name a kind outright: `[feedback]`,
/// `[Decision] ...`, `[User preference pattern]`.
const BRACKETS: &[(&str, Kind)] = &[
    ("feedback", Kind::Convention),
    ("convention", Kind::Convention),
    ("correction", Kind::Convention),
    ("preference", Kind::Convention),
    ("rule", Kind::Convention),
    ("standing", Kind::Convention),
    ("directive", Kind::Convention),
    ("lesson", Kind::Convention),
    ("workflow", Kind::Convention),
    ("decision", Kind::Decision),
    ("design", Kind::Decision),
    ("adr", Kind::Decision),
    ("bug", Kind::Bug),
    ("incident", Kind::Bug),
    ("fix", Kind::Bug),
    ("release", Kind::Release),
    ("setup", Kind::Setup),
    ("config", Kind::Setup),
    ("configuration", Kind::Setup),
    ("deploy", Kind::Setup),
    ("result", Kind::Measurement),
    ("experiment", Kind::Measurement),
    ("benchmark", Kind::Measurement),
    ("status", Kind::Progress),
    ("progress", Kind::Progress),
    ("snapshot", Kind::Progress),
    ("continuity", Kind::Progress),
];

/// What a leading bracketed tag is worth to the kind it names: more than any
/// run of cues, since its writer said so.
const BRACKET_SCORE: u32 = 8;

/// What the network a memory was filed in adds to the kind it leans to.
/// Judgments are filed as opinions, and most of those say how to act.
const OPINION_LEAN: u32 = 2;

/// The words inside a memory's leading `[...]`, lowercased, when it opens
/// with one short enough to be a tag.
fn bracket(content: &str) -> Option<String> {
    let rest = content.trim_start().strip_prefix('[')?;
    let end = rest.find(']')?;
    (end <= 120).then(|| rest[..end].to_lowercase())
}

/// A record's kind: what it is by the marks the system put on it, read
/// exactly. `None` for prose.
pub fn record_kind(m: &Memory) -> Option<Kind> {
    if State::of(&m.evidence).is_some() {
        Some(Kind::Behavior)
    } else if Edge::of(m).is_some() {
        Some(Kind::Dependency)
    } else if HandoffState::of(&m.evidence).is_some()
        || m.compartment.as_ref().is_some_and(handoff::is_compartment)
    {
        Some(Kind::Handoff)
    } else if elevation::housekeeping(&m.content, None) {
        Some(Kind::Housekeeping)
    } else {
        None
    }
}

/// Each prose kind's score for `content` filed in `network`: the reading
/// [`kinds`] picks from, kept apart so a measurement can see it.
///
/// One pass of [`MATCHER`] over the body finds every cue; each counts once,
/// [`OPENING_WEIGHT`] in the opening and 1 past it (an opening-only cue,
/// only in the opening). A sentence in the opening that reads like a rule
/// counts as an opening cue for a convention. A leading `[...]` that names a
/// kind adds [`BRACKET_SCORE`], and an opinion leans to a convention.
pub fn scores(content: &str, network: MemoryNetwork) -> Vec<(Kind, u32)> {
    let body = first_chars(content, BODY_CHARS);
    let opening = first_chars(body, OPENING_CHARS);
    let mut score = [0u32; CUES.len()];
    let slot = |kind: Kind| CUES.iter().position(|c| c.kind == kind);
    if let Some(matcher) = MATCHER.as_ref() {
        // Where each pattern was found: 2 in the opening, 1 past it.
        let mut found = vec![0u8; matcher.patterns.len()];
        for hit in matcher.automaton.find_overlapping_iter(body) {
            let whole = body[..hit.start()]
                .chars()
                .next_back()
                .is_none_or(|c| !is_word(c))
                && body[hit.end()..].chars().next().is_none_or(|c| !is_word(c));
            if whole {
                let at = if hit.end() <= opening.len() { 2 } else { 1 };
                let seen = &mut found[hit.pattern().as_usize()];
                *seen = (*seen).max(at);
            }
        }
        for (&(kind, anywhere), &at) in matcher.patterns.iter().zip(&found) {
            let worth = match (at, anywhere) {
                (2, _) => OPENING_WEIGHT,
                (1, true) => 1,
                _ => 0,
            };
            if let Some(i) = slot(kind) {
                score[i] += worth;
            }
        }
    }
    if !candidate::rule_sentences(opening).is_empty() {
        if let Some(i) = slot(Kind::Convention) {
            score[i] += OPENING_WEIGHT;
        }
    }
    if let Some(words) = bracket(content) {
        let named: BTreeSet<Kind> = BRACKETS
            .iter()
            .filter(|(word, _)| has_phrase(&words, word))
            .map(|(_, kind)| *kind)
            .collect();
        for kind in named {
            if let Some(i) = slot(kind) {
                score[i] += BRACKET_SCORE;
            }
        }
    }
    if network == MemoryNetwork::Opinion {
        if let Some(i) = slot(Kind::Convention) {
            score[i] += OPINION_LEAN;
        }
    }
    CUES.iter().map(|c| c.kind).zip(score).collect()
}

/// What kind of note `m` is: its record kind alone when it is a record, else
/// up to two prose kinds that score at least [`MIN_SCORE`], the second only
/// when it scores [`SECOND_SHARE`] percent of the first. Ties go to the kind
/// listed first in [`Kind::ALL`].
pub fn kinds(m: &Memory) -> Vec<Kind> {
    if let Some(kind) = record_kind(m) {
        return vec![kind];
    }
    let mut scored = scores(&m.content, m.network);
    scored.retain(|(_, score)| *score >= MIN_SCORE);
    // Stable: equal scores keep the order of `CUES`.
    scored.sort_by_key(|(_, score)| std::cmp::Reverse(*score));
    let Some(&(first, best)) = scored.first() else {
        return Vec::new();
    };
    let mut out = vec![first];
    if let Some(&(second, score)) = scored.get(1) {
        if score * 100 >= best * SECOND_SHARE {
            out.push(second);
        }
    }
    out
}

/// The tags read off `m`: where it applies, what it was written through,
/// then what kind of note it is.
pub fn derived(m: &Memory) -> Vec<Tag> {
    let mut tags = Vec::new();
    // An anchored memory applies to its repository whichever machine wrote
    // it, so it is never tagged with the machine, even when its slug cannot
    // make a tag.
    match GitProvenance::from_evidence(&m.evidence) {
        Some(anchor) => {
            if let Some(repo) = repo_tag(&anchor.repo) {
                tags.push(Tag::derived(Facet::Repo, repo));
            }
        }
        None => {
            if let Some(device) = m.author_host.as_deref().and_then(device_tag) {
                tags.push(Tag::derived(Facet::Device, device));
            }
        }
    }
    if let Some(agent) = m.author_agent.as_deref().and_then(agent_tag) {
        tags.push(Tag::derived(Facet::Agent, agent));
    }
    tags.extend(
        kinds(m)
            .into_iter()
            .map(|k| Tag::derived(Facet::Kind, k.as_str())),
    );
    tags
}

/// Every tag `m` carries: those read off it that nobody took away, then its
/// stored ones, grouped by [`Facet`] (repository, machine, agent, kind, topic) and
/// otherwise in the order they came.
pub fn of(m: &Memory) -> Vec<Tag> {
    let taken: BTreeSet<&str> = m.tags.iter().filter_map(|t| t.strip_prefix(NOT)).collect();
    let mut out: Vec<Tag> = derived(m)
        .into_iter()
        .filter(|t| !taken.contains(t.name.as_str()))
        .collect();
    for name in m.tags.iter().filter(|t| !t.starts_with(NOT)) {
        if !out.iter().any(|t| t.name == *name) {
            out.push(Tag {
                facet: facet_of_stored(name),
                name: name.clone(),
                derived: false,
            });
        }
    }
    out.sort_by_key(|t| t.facet);
    out
}

/// The names of [`of`], for a view.
pub fn names(m: &Memory) -> Vec<String> {
    of(m).into_iter().map(|t| t.name).collect()
}

/// Whether `tags` holds every name in `wanted`. An empty `wanted` holds.
pub fn has_all(tags: &[Tag], wanted: &[String]) -> bool {
    wanted.iter().all(|w| tags.iter().any(|t| t.name == *w))
}

/// A caller's tags as tags are kept, deduplicated, in their order: what a
/// filter compares and what a writer's tags are stored as. What cannot be a
/// tag is passed over rather than refused, because an agent that wrote one
/// odd tag among good ones should not lose the memory or a turn to it.
pub fn given(raw: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for tag in raw.iter().filter_map(|t| normalize(t)) {
        if !out.contains(&tag) {
            out.push(tag);
        }
    }
    out
}

/// A caller's tags as a filter compares them: each as a tag is kept, and one
/// that cannot be a tag kept as it was typed, trimmed and lowercased, so it
/// matches no memory rather than being passed over and widening what comes
/// back. Blanks are no filter at all.
pub fn wanted(raw: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in raw.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
        let tag = normalize(raw).unwrap_or_else(|| raw.to_lowercase());
        if !out.contains(&tag) {
            out.push(tag);
        }
    }
    out
}

/// A writer's tags for a new memory: [`given`], without what the memory
/// would be tagged anyway, and at most [`MAX_STORED`].
pub fn for_new(m: &Memory, raw: &[String]) -> Vec<String> {
    let derived: Vec<String> = derived(m).into_iter().map(|t| t.name).collect();
    let mut out = given(raw);
    out.retain(|t| !derived.contains(t));
    out.truncate(MAX_STORED);
    out
}

/// The record kinds whose tags are not edited: each reads the time the
/// memory last changed as a clock (when a dependency claim was last seen,
/// when a skill was last used, how long a proposed behavior has waited), and
/// an edit is a change, so it would move the clock. A record's kind is its
/// tag. A handoff reads no such clock and is tagged like any memory.
const CLOCKED: [Kind; 3] = [Kind::Behavior, Kind::Dependency, Kind::Housekeeping];

/// `m`'s stored tags after adding `add` and taking away `remove`. Taking
/// away a derived tag stores its negation, so it stays away; adding it back
/// drops the negation. A tag in both lists is added. Refused when `m` is a
/// record whose changes are a clock ([`CLOCKED`]), when a tag is not one
/// ([`normalize`]), or when the memory would keep more than [`MAX_STORED`]
/// tags of its own (a negation, which takes one away, is not counted); `m`
/// itself is not changed.
pub fn edit(m: &Memory, add: &[String], remove: &[String]) -> Result<Vec<String>> {
    if let Some(kind) = record_kind(m).filter(|kind| CLOCKED.contains(kind)) {
        return Err(AntumbraError::Rejected(format!(
            "this memory is a {kind} record, whose last change is a clock (when it was last seen, used or recorded), so its tags are not edited; its kind is its tag"
        )));
    }
    let clean = |raw: &[String]| -> Result<Vec<String>> {
        raw.iter()
            .map(|t| {
                normalize(t).ok_or_else(|| {
                    AntumbraError::Rejected(format!(
                        "`{t}` is not a tag: a tag is letters, digits and `- _ . / :`, at most {MAX_TAG_CHARS} characters ({MAX_REPO_TAG_CHARS} for `org:name`), and not `{NONE}`"
                    ))
                })
            })
            .collect()
    };
    let (add, remove) = (clean(add)?, clean(remove)?);
    let derived: Vec<String> = derived(m).into_iter().map(|t| t.name).collect();
    let mut stored = m.tags.clone();
    for tag in remove.iter().filter(|t| !add.contains(t)) {
        stored.retain(|s| s != tag);
        let negated = format!("{NOT}{tag}");
        if derived.contains(tag) && !stored.contains(&negated) {
            stored.push(negated);
        }
    }
    for tag in &add {
        let negated = format!("{NOT}{tag}");
        stored.retain(|s| *s != negated);
        if !derived.contains(tag) && !stored.contains(tag) {
            stored.push(tag.clone());
        }
    }
    if stored.iter().filter(|s| !s.starts_with(NOT)).count() > MAX_STORED {
        return Err(AntumbraError::Rejected(format!(
            "a memory keeps at most {MAX_STORED} tags of its own (and the ones it is given for where it applies and what kind it is)"
        )));
    }
    Ok(stored)
}

#[cfg(test)]
mod tests;
