//! The coding agent a memory was written through: Claude Code, Codex,
//! Gemini CLI, Antigravity, and the rest.
//!
//! A memory already says who wrote it and on which machine. Two agents on
//! one machine, under one person, are told apart only by this: which of them
//! called the tool. It matters when a memory is wrong in a way one agent
//! tends to be, or when a person wants to see what a new agent has been
//! keeping.
//!
//! The name comes from the caller. A connection through `antumbra mcp
//! bridge` names its agent in the `X-Antumbra-Agent` header, from the
//! bridge's `--agent`, which `antumbra setup` writes into each agent's
//! config. A connection that names none is read from the client name its
//! MCP handshake gave (`clientInfo.name`), where the same agent goes by
//! another name: Codex calls itself `codex-mcp-client`, Claude Code
//! `claude-code`. [`normalize`] makes both one name.
//!
//! It is provenance and nothing more: a name that is not one is dropped and
//! the call goes on, unstamped.

/// The longest an agent's name may be, in characters.
pub const MAX_AGENT_CHARS: usize = 32;

/// What a client's own name ends with that is not the agent: `codex-mcp-client`
/// is Codex, `gemini-cli` is Gemini CLI. Taken off in this order, each once.
const NOT_THE_AGENT: [&str; 4] = ["-mcp-client", "-client", "-mcp", "-cli"];

/// Names that are one agent under another name, after [`NOT_THE_AGENT`] is
/// taken off.
const SAME_AGENT: [(&str, &str); 5] = [
    ("claude-code", "claude"),
    ("claudecode", "claude"),
    ("github-copilot", "copilot"),
    ("agy", "antigravity"),
    ("google-antigravity", "antigravity"),
];

/// An agent's name as memories are stamped with it: trimmed, lowercased,
/// spaces and underscores made dashes, a client's suffix taken off, and a
/// name an agent also goes by made the one it is known by (`Claude Code`,
/// `claude-code` and `claude` are all `claude`). `None` for nothing, for
/// anything but letters, digits, `.` and dashes, and for more than
/// [`MAX_AGENT_CHARS`] characters.
pub fn normalize(raw: &str) -> Option<String> {
    let lowered = raw.trim().to_lowercase();
    let mut name = String::with_capacity(lowered.len());
    for c in lowered.chars() {
        if c.is_whitespace() || c == '_' || c == '-' {
            if !name.is_empty() && !name.ends_with('-') {
                name.push('-');
            }
        } else if c.is_ascii_alphanumeric() || c == '.' {
            name.push(c);
        } else {
            return None;
        }
    }
    let mut name = name.trim_matches(|c| c == '-' || c == '.').to_string();
    for suffix in NOT_THE_AGENT {
        if let Some(rest) = name.strip_suffix(suffix) {
            if !rest.is_empty() {
                name = rest.to_string();
            }
        }
    }
    if let Some((_, known)) = SAME_AGENT.iter().find(|(alias, _)| *alias == name) {
        name = (*known).to_string();
    }
    let fits = !name.is_empty() && name.chars().count() <= MAX_AGENT_CHARS;
    fits.then_some(name)
}

/// What a person calls the agent `name` names, for a line a person reads; a
/// name this build does not know is shown as it is.
pub fn title(name: &str) -> &str {
    match name {
        "claude" => "Claude Code",
        "codex" => "Codex",
        "gemini" => "Gemini CLI",
        "antigravity" => "Antigravity",
        "copilot" => "Copilot CLI",
        "goose" => "goose",
        "opencode" => "OpenCode",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_setup_names_an_agent_is_kept_as_it_is() -> anyhow::Result<()> {
        for name in [
            "claude",
            "codex",
            "gemini",
            "antigravity",
            "copilot",
            "goose",
            "opencode",
        ] {
            assert_eq!(normalize(name).as_deref(), Some(name));
        }
        Ok(())
    }

    #[test]
    fn a_client_name_from_the_handshake_is_the_agent_it_is() -> anyhow::Result<()> {
        for (client, agent) in [
            ("claude-code", "claude"),
            ("Claude Code", "claude"),
            ("codex-mcp-client", "codex"),
            ("gemini-cli-mcp-client", "gemini"),
            ("gemini-cli", "gemini"),
            ("GitHub Copilot CLI", "copilot"),
            ("agy", "antigravity"),
            ("antigravity-cli", "antigravity"),
            (" Cursor ", "cursor"),
            ("my_agent", "my-agent"),
        ] {
            assert_eq!(normalize(client).as_deref(), Some(agent), "{client}");
        }
        Ok(())
    }

    #[test]
    fn what_is_not_a_name_stamps_nothing() -> anyhow::Result<()> {
        for raw in [
            "",
            "   ",
            "-",
            "--",
            "claude; rm -rf /",
            "agent\nX-Other: 1",
            "a/b",
            &"x".repeat(MAX_AGENT_CHARS + 1),
        ] {
            assert_eq!(normalize(raw), None, "{raw:?}");
        }
        // A suffix alone is a name: there is nothing else to call it.
        assert_eq!(normalize("mcp").as_deref(), Some("mcp"));
        Ok(())
    }

    #[test]
    fn a_known_agent_has_its_title_and_another_its_name() -> anyhow::Result<()> {
        assert_eq!(title("claude"), "Claude Code");
        assert_eq!(title("antigravity"), "Antigravity");
        assert_eq!(title("cursor"), "cursor");
        Ok(())
    }
}
