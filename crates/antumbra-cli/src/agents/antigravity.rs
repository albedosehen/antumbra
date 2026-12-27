//! Antigravity: a plugin of Antumbra's own.
//!
//! Antigravity (its CLI is `agy`) reads its user's customizations from
//! `~/.gemini/config`: MCP servers from `mcp_config.json`, hooks from
//! `hooks.json`, and plugins from `plugins/<name>/`. A plugin is a directory
//! with a `plugin.json` in it, and Antigravity loads what is beside that
//! manifest the moment it finds it: the servers in its `mcp_config.json` and
//! the hooks in its `hooks.json`, both at the plugin's root. One placed there
//! by hand is listed by `agy plugin list` like one `agy plugin install` put
//! there.
//!
//! So Antumbra is a plugin, and the user's own `mcp_config.json` and
//! `hooks.json` are never edited. The directory is Antumbra's own: connecting
//! again replaces it, and `agy plugin disable antumbra` turns it off.
//!
//! - **The server** is the bridge, `antumbra mcp bridge --agent antigravity`.
//! - **The hooks** run `antumbra hook antigravity <event>`: `SessionStart` for
//!   what a session opens with, `PreInvocation` for what is recalled for a
//!   prompt, `Stop` for how the turn ended and the reminder to store.
//!   `PreInvocation` runs before every call of the model, not once a prompt;
//!   the hook answers only the first of a turn's calls. A timeout here is in
//!   seconds, as Claude Code's is.
//!
//! Antigravity runs a hook's command with `sh -c`, or `cmd /s /c` on Windows,
//! in the plugin's directory; the agent's own working directory comes in the
//! hook's input. A quoted path to `antumbra` reads the same to both shells.
//!
//! Whether a plugin is on is Antigravity's to keep, in its `config.json`, and
//! setup leaves it so: a plugin its user turned off stays off.

use std::path::PathBuf;

use serde_json::json;

use super::hook::Event;
use super::{keep, kept, Agent, Finding, Ground, Kept, Report, Shell};

/// The plugin's name, which is also its directory's and its server's.
pub const PLUGIN: &str = "antumbra";

/// Where Antigravity keeps its config: `.gemini/config` in the user's home,
/// on every platform. Gemini CLI's `.gemini` is the directory above, and the
/// two do not read each other's files.
pub fn home(ground: &Ground<'_>) -> PathBuf {
    ground.home.join(".gemini").join("config")
}

/// Where its plugins are.
pub fn plugins_dir(ground: &Ground<'_>) -> PathBuf {
    home(ground).join("plugins")
}

/// The plugin's directory.
pub fn plugin(ground: &Ground<'_>) -> PathBuf {
    plugins_dir(ground).join(PLUGIN)
}

/// The hooks, each with the name Antigravity lists it under and how long it
/// waits for it, in seconds. Longer than the scripts' own budgets by what
/// starting this program and the script's shell costs.
const HOOKS: [(&str, Event, u32); 3] = [
    ("SessionStart", Event::SessionStart, 15),
    ("PreInvocation", Event::Prompt, 25),
    ("Stop", Event::Stop, 15),
];

/// The shell Antigravity runs a hook's command in.
const SHELL: Shell = if cfg!(windows) {
    Shell::Cmd
} else {
    Shell::Posix
};

/// The plugin's files, for an `antumbra` run as `ground` says.
pub fn files(ground: &Ground<'_>) -> Vec<Kept> {
    let manifest = json!({
        "name": PLUGIN,
        "version": env!("CARGO_PKG_VERSION"),
        "description": "Antumbra: a memory that carries across sessions, agents and machines. Written by `antumbra setup`; run it again to update.",
    });
    let servers = json!({
        "mcpServers": {
            PLUGIN: {
                "command": ground.antumbra.file(),
                "args": ["mcp", "bridge", "--agent", Agent::Antigravity.name()],
            }
        }
    });
    // Each of these events takes its handlers as a list, with no matcher.
    let mut events = serde_json::Map::new();
    for (theirs, event, timeout) in HOOKS {
        let command = format!(
            "{} hook {} {}",
            ground.antumbra.line(SHELL),
            Agent::Antigravity.name(),
            event.word()
        );
        events.insert(
            theirs.to_string(),
            json!([{ "type": "command", "command": command, "timeout": timeout }]),
        );
    }
    let pretty = |value: &serde_json::Value| {
        // A value built here is always printable; the fallback is its
        // compact form, which Antigravity reads as well.
        let mut text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
        text.push('\n');
        text
    };
    vec![
        Kept {
            path: "plugin.json",
            text: pretty(&manifest),
        },
        Kept {
            path: "mcp_config.json",
            text: pretty(&servers),
        },
        Kept {
            path: "hooks.json",
            text: pretty(&json!({ PLUGIN: events })),
        },
    ]
}

pub fn connect(ground: &Ground<'_>, report: &dyn Report) -> anyhow::Result<()> {
    keep(
        &plugin(ground),
        &files(ground),
        "Antigravity: the antumbra plugin (the MCP bridge and three hooks)",
        report,
    )?;
    report.info(
        "Antigravity asks before an Antumbra tool runs unless its permissions allow `mcp(antumbra_antumbra/*)` (a plugin's server is named `<plugin>_<server>`); `agy plugin list` shows the plugin.",
    );
    Ok(())
}

pub fn check(ground: &Ground<'_>) -> Vec<Finding> {
    kept(
        &plugin(ground),
        &files(ground),
        "Antigravity: the antumbra plugin",
    )
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;
    use crate::agents::scratch::Scratch;
    use crate::agents::tests::Told;
    use crate::agents::Program;

    fn nothing(_: &str) -> Option<String> {
        None
    }

    fn nowhere(_: &str) -> Option<PathBuf> {
        None
    }

    fn file<'a>(files: &'a [Kept], path: &str) -> anyhow::Result<&'a Kept> {
        files
            .iter()
            .find(|f| f.path == path)
            .ok_or_else(|| anyhow::anyhow!("no {path} among the plugin's files"))
    }

    #[test]
    fn the_plugin_carries_the_bridge_and_the_three_hooks() -> anyhow::Result<()> {
        let home = Scratch::new("antigravity-files")?;
        let ground = Ground {
            home: home.path(),
            antumbra: Program::Named,
            env: &nothing,
            find: &nowhere,
        };
        let files = files(&ground);
        assert_eq!(files.len(), 3);

        let manifest: Value = serde_json::from_str(&file(&files, "plugin.json")?.text)?;
        assert_eq!(manifest["name"], "antumbra");
        // Antigravity's own check warns of a plugin with no version.
        assert_eq!(manifest["version"], env!("CARGO_PKG_VERSION"));

        let servers: Value = serde_json::from_str(&file(&files, "mcp_config.json")?.text)?;
        assert_eq!(
            servers["mcpServers"]["antumbra"],
            json!({ "command": "antumbra", "args": ["mcp", "bridge", "--agent", "antigravity"] })
        );

        let hooks: Value = serde_json::from_str(&file(&files, "hooks.json")?.text)?;
        let Some(named) = hooks["antumbra"].as_object() else {
            anyhow::bail!("the hooks are not under the plugin's name: {hooks}");
        };
        assert_eq!(named.len(), 3, "{hooks}");
        for (event, word) in [
            ("SessionStart", "session-start"),
            ("PreInvocation", "prompt"),
            ("Stop", "stop"),
        ] {
            // A flat list of handlers: these events take no matcher.
            let hook = &hooks["antumbra"][event][0];
            assert!(hook.get("matcher").is_none() && hook.get("hooks").is_none());
            assert_eq!(hook["type"], "command");
            assert_eq!(hook["command"], format!("antumbra hook antigravity {word}"));
            // Seconds, and more than the script's own budget.
            assert!(hook["timeout"]
                .as_u64()
                .is_some_and(|s| (15..=30).contains(&s)));
        }
        Ok(())
    }

    #[test]
    fn an_antumbra_that_is_not_on_the_path_is_run_by_where_it_is() -> anyhow::Result<()> {
        let home = Scratch::new("antigravity-path")?;
        let at = home.path().join("my tools").join("antumbra");
        let ground = Ground {
            home: home.path(),
            antumbra: Program::At(at.clone()),
            env: &nothing,
            find: &nowhere,
        };
        let files = files(&ground);
        let servers: Value = serde_json::from_str(&file(&files, "mcp_config.json")?.text)?;
        // A program, taken apart from its arguments: no quoting.
        assert_eq!(
            servers["mcpServers"]["antumbra"]["command"],
            at.display().to_string()
        );
        let hooks: Value = serde_json::from_str(&file(&files, "hooks.json")?.text)?;
        // A command line, quoted, the same for `sh -c` and `cmd /s /c`.
        assert_eq!(
            hooks["antumbra"]["Stop"][0]["command"],
            format!("\"{}\" hook antigravity stop", at.display())
        );
        Ok(())
    }

    #[test]
    fn connecting_writes_the_directory_and_again_changes_nothing() -> anyhow::Result<()> {
        let home = Scratch::new("antigravity-connect")?;
        let ground = Ground {
            home: home.path(),
            antumbra: Program::Named,
            env: &nothing,
            find: &nowhere,
        };
        let dir = home
            .path()
            .join(".gemini")
            .join("config")
            .join("plugins")
            .join("antumbra");
        assert_eq!(plugin(&ground), dir);

        // A dry run says what it would do and does none of it.
        let dry = Told {
            dry_run: true,
            ..Told::default()
        };
        connect(&ground, &dry)?;
        assert!(
            dry.said.borrow()[0].starts_with("would write"),
            "{:?}",
            dry.said
        );
        assert!(!dir.exists());
        assert!(check(&ground)
            .iter()
            .any(|f| f.fix.is_some() && f.said.contains("missing")));

        let told = Told::default();
        connect(&ground, &told)?;
        assert!(
            told.said.borrow()[0].contains("written to"),
            "{:?}",
            told.said
        );
        for name in ["plugin.json", "mcp_config.json", "hooks.json"] {
            assert!(dir.join(name).is_file(), "{name}");
        }
        assert!(check(&ground).iter().all(|f| f.fix.is_none()));
        // The user's own files beside it are not written.
        assert!(!home.path().join(".gemini/config/mcp_config.json").exists());
        assert!(!home.path().join(".gemini/config/hooks.json").exists());

        let again = Told::default();
        connect(&ground, &again)?;
        assert!(
            again.said.borrow()[0].contains("already in"),
            "{:?}",
            again.said
        );

        // A file edited in place still works, and is said with what to do.
        std::fs::write(dir.join("hooks.json"), "{}")?;
        let found = check(&ground);
        assert!(
            found
                .iter()
                .any(|f| f.fix.is_some() && f.works && f.said.contains("hooks.json")),
            "{found:?}"
        );
        // One that is gone fails the check.
        std::fs::remove_file(dir.join("plugin.json"))?;
        let found = check(&ground);
        assert!(
            found
                .iter()
                .any(|f| !f.works && f.said.contains("plugin.json missing")),
            "{found:?}"
        );
        Ok(())
    }
}
