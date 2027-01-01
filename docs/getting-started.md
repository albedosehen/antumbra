# Getting started

Antumbra is a private memory and specialist substrate your coding agent plugs into over MCP. This guide stands it up end to end on macOS, Windows, or Linux. Where a step differs by OS, look for the platform note.

## Architecture in one line

A SurrealDB v3 database and the Antumbra MCP server run in Docker (hardened, non-root); the CLI (`antumbra`, which holds the operator console, `antumbra tui`) runs as a native binary; embeddings come from a local `ollama`. The server and the CLI reach one `ws://` database, and the console and your agent reach the server, so all of them can run at once.

## The quick way

With [Docker](https://docs.docker.com/get-docker/) and [ollama](https://ollama.com) running, install the CLI from a release (no Rust needed). The command names a release tag rather than `latest`, so what it runs is a published, unchanging asset; the installer downloads the archive for this machine and checks it against the sha256 built into the script before unpacking.

```bash
# macOS / Linux
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/albedosehen/antumbra/releases/download/v0.6.1/antumbra-cli-installer.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://github.com/albedosehen/antumbra/releases/download/v0.6.1/antumbra-cli-installer.ps1 | iex
```

To check the archive yourself before anything runs, download it and the `.sha256` the release carries beside it, compare, and unpack the binary onto your PATH (the installer does the same comparison, against the sums built into the pinned script):

```bash
v=v0.6.1; t=aarch64-apple-darwin   # or x86_64-apple-darwin, x86_64-unknown-linux-gnu, aarch64-unknown-linux-gnu
curl --proto '=https' --tlsv1.2 -LsSfO "https://github.com/albedosehen/antumbra/releases/download/$v/antumbra-cli-$t.tar.xz"{,.sha256}
shasum -a 256 -c "antumbra-cli-$t.tar.xz.sha256" && tar -xJf "antumbra-cli-$t.tar.xz"
```

Then, from any directory:

```bash
antumbra setup local
```

No clone is needed. Outside one, setup writes the stack's compose file to `~/.antumbra/stack/docker` and pulls the server image published for its own version, `ghcr.io/albedosehen/antumbra-mcp:<version>` (x86-64 and ARM). Inside a clone of the repository it builds the server from the source instead, which is what the GPU build (`--gpu`) always does. Upgrading is the same two steps: run the installer again, then `antumbra setup local`, which moves the stack to the new version's image and keeps the store and the token.

With [Rust](https://rustup.rs) you can build the CLI from a clone instead of using the installer: `cargo install --path crates/antumbra-cli --locked`.

`antumbra setup local` does every step in the next section for you: it checks Docker and ollama, pulls the embedding model, generates the secrets into `docker/.env` (`~/.antumbra/stack/docker/.env` without a clone), starts the stack, mints a token into `~/.antumbra/token.txt`, proves recall works with it, writes the hooks to `~/.antumbra/hooks`, wires them into Claude Code's `settings.json` (backed up, added to, never rewritten), and registers the MCP server. Run it again any time; it keeps what is already in place. `--dry-run` shows what it would change.

Somebody else runs the server? Connect to it instead, with the token or the sign-in link you were given:

```bash
antumbra setup hosted https://your-workspace.example --token-file ~/antumbra-token.txt
```

Then check every piece, with what to do about anything that is not right:

```bash
antumbra setup check
```

Want your agent to do it? Point it at **[agent-setup.md](agent-setup.md)** (also served at <https://antumbrahq.ai/setup.md>): "Set up Antumbra for me by following https://antumbrahq.ai/setup.md".

## By hand

What `antumbra setup local` automates, step by step, for when you want to see or change each piece.

### Prerequisites

- **git**
- **Rust** via [rustup](https://rustup.rs). The repo pins its toolchain, so rustup fetches the right version automatically.
- **Docker**: Docker Desktop on macOS/Windows, Docker Engine on Linux.
- **ollama**: <https://ollama.com>, the local embedder.

### 1. Clone and pull the embedding model

```bash
git clone https://github.com/albedosehen/antumbra.git
cd antumbra
ollama pull all-minilm
```

`all-minilm` is a 384-dimensional model that matches the store's vector dimension.

- **Windows:** `ollama` is a Windows app; run `ollama pull all-minilm` in PowerShell or CMD (it is often not on a Git-Bash PATH).
- **Linux:** so the Dockerized server can reach ollama, start it listening on all interfaces: `OLLAMA_HOST=0.0.0.0 ollama serve` (or set `OLLAMA_HOST=0.0.0.0` in its service unit). On macOS/Windows Docker Desktop this is automatic.
- **WSL with Docker Desktop:** containers run in Docker Desktop's VM, where `host.docker.internal` is the Windows host, not your WSL distro. If setup reports that the container cannot reach ollama, either run ollama on Windows (and stop the copy in WSL), or set `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`, run `wsl --shutdown`, and start ollama in WSL with `OLLAMA_HOST=0.0.0.0`.

### 2. Install the CLI

```bash
cargo install --path crates/antumbra-cli --locked   # the `antumbra` CLI, console included
```

If you have [`just`](https://github.com/casey/just), `just install` builds it and the MCP server instead. The first build compiles the whole dependency graph and is slow; it happens once. It lands in `~/.cargo/bin`, which rustup puts on your PATH.

### 3. Configure secrets

```bash
cp docker/.env.example docker/.env
```

Edit `docker/.env`:

- `SURREAL_PASS`: a strong password (the database root login).
- `ANTUMBRA_JWT_SECRET`: 32 random bytes, base64. Generate one:
  - macOS/Linux: `openssl rand -base64 32`
  - Windows (PowerShell): `[Convert]::ToBase64String((1..32 | % { Get-Random -Max 256 }))`
- `ANTUMBRA_SURREAL_DATA`: an absolute host directory for the database files, kept outside the repo. Create it first:
  - macOS/Linux: `mkdir -p ~/.antumbra/surrealdb`
  - Windows: use forward slashes, e.g. `C:/Users/<you>/.antumbra/surrealdb`
  - **Linux:** the container runs as uid 65532, so make the directory writable by it: `sudo chown -R 65532:65532 ~/.antumbra/surrealdb`. (Not needed on Docker Desktop, which maps permissions for you.)
- Leave the `ANTUMBRA_EMBEDDER_*` defaults (host ollama, `all-minilm`).

### 4. Start the stack

```bash
docker compose -f docker/docker-compose.yml up -d
```

The first run builds the `antumbra-mcp` image (a one-time, slow Rust build). Then check both services:

```bash
docker compose -f docker/docker-compose.yml ps
```

`antumbra-surrealdb` should be `healthy` and `antumbra-mcp` `Up`. The database listens on `ws://127.0.0.1:8000` and the MCP server on `http://127.0.0.1:8081`, both bound to localhost only.

### 5. Mint an access token

The MCP server verifies a signed token on every call. Mint a long-lived one (it reuses the secret from `docker/.env`):

```bash
docker compose -f docker/docker-compose.yml run --rm antumbra-mcp \
  --mint-token --operator --tenant ws:default --user user:default --token-ttl-days 365
```

Copy the printed JWT; it is your `ANTUMBRA_TOKEN`. `--operator` makes it this server's operator's: the console then also shows the substrate (shadows, boundaries, the loop) and may act on it. Leave it out for anyone else's token.

For a phone or an app, mint a limited token instead: `--mint-token --only recall_memories,store_memory --user user:my-phone`. It calls those tools and nothing else, and sees only what is stored with it or in compartments shared with `user:my-phone` (`share_compartment`).

A user id names one user in one workspace. The server refuses a token whose user already belongs to another workspace, so give each workspace's users their own ids (`user:default` here). The GitHub App's `user:github` is the one exception: it acts in every workspace it is installed in.

### 6. Open the console and CLI

The console reads the server. Save the token from step 5 to `~/.antumbra/token.txt` (where `antumbra setup` keeps it) and it needs nothing else, since this server is the default:

```bash
antumbra tui
```

Once Claude Code's settings name a server (step 7, or `antumbra setup`), `antumbra tui` reads that one. `--surface` and `--token` override what it finds. The CLI's store commands connect to the database over `ws://` with the root login from your `.env`:

```bash
# macOS/Linux
PASS=$(grep '^SURREAL_PASS=' docker/.env | cut -d= -f2-)
antumbra --url ws://127.0.0.1:8000/rpc --db-user root --db-pass "$PASS" status
```

```powershell
# Windows (PowerShell)
$PASS = (Get-Content docker/.env | ? { $_ -like 'SURREAL_PASS=*' }) -replace '^SURREAL_PASS=',''
antumbra --url ws://127.0.0.1:8000/rpc --db-user root --db-pass $PASS status
```

In the console, press `?` for the keymap and `c` for the "connect your agent" panel. It is empty until your agent (or `antumbra seed`) writes memories.

### 7. Connect your coding agent

This is the point of Antumbra: your agent reads and writes Antumbra over its lifecycle. `antumbra setup` does this step for Claude Code, Gemini CLI, Codex, GitHub Copilot CLI, goose, OpenCode and Antigravity, each in its own way; [Using Antumbra](integration.md#agents-other-than-claude-code) says what it writes for each. By hand, for Claude Code, set these in the agent's environment:

```
ANTUMBRA_URL=http://127.0.0.1:8081
ANTUMBRA_WORKSPACE_ID=ws:default
ANTUMBRA_TOKEN=<the token from step 5>
ANTUMBRA_HOST_ID=<this machine's name>
```

then add the lifecycle hooks. **[`scripts/hooks/README.md`](../scripts/hooks/README.md)** has copy-paste `settings.json` blocks: a `bash` / `.sh` set for macOS/Linux and a `pwsh` / `.ps1` set for Windows. (`antumbra setup` writes these for you.)

## Optional: answers from experts, and training your own

The stack above serves answers from trained experts (the `answer` tool) on its CPU: the published image is built with the `models` feature. The base model, about 3 GB, is downloaded into the stack's `antumbra-weights` volume the first time the server is asked to answer through an expert, so a server with none never fetches it. While it downloads, and then while the server loads it, `answer` escalates and says so, and your agent does the task as it would have anyway. `antumbra setup check` says whether the server serves experts, on what, and from which form.

What it does not do is train. Turning the behaviors you accept into your own standing expert takes a GPU, so the experts a server with no GPU serves are the ones a GPU server trained, which it fetches from that server (`--expert-source`) or reads back from the archive. `antumbra setup local --serve-from <the trainer's address>` sets that up, given the trainer's database and its signing secret.

On a machine with an NVIDIA card (Linux, or Windows via WSL2), the GPU build trains as well as serves:

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml up -d
```

See [Running the trainer → the GPU server](running-the-trainer.md#the-gpu-server-serving--standing-experts) for the build details, the native (non-Docker) recipe, standing experts, and serving on a CPU, which includes a server with no GPU serving the experts another one trained (`--expert-source`). With no expert to serve, `answer` escalates cleanly and everything else works as normal.

## Just kicking the tires?

You need none of the above to look around. With the CLI installed:

```bash
antumbra tui --demo
```

renders a seeded console against a throwaway in-memory store. From a clone, `cargo run -p antumbra-cli -- tui --demo` does the same.

## Troubleshooting

- **`antumbra: command not found`**: `~/.cargo/bin` is not on your PATH yet. Open a new shell after installing rustup, or run the binary from `target/release/`.
- **The console says it could not reach the server, or the server refused the token**: the stack is not up, or the token is for another server. Check `docker compose -f docker/docker-compose.yml ps`, and `antumbra setup check`.
- **The console is read-only**: its token is not an operator's. Mint one with `--operator` (step 5).
- **The CLI hangs or errors connecting to `ws://`**: the stack is not up. Check `docker compose -f docker/docker-compose.yml ps` and `... logs`.
- **Memories store but recall is nonsense**: the embedder is unreachable or mismatched. Confirm ollama is running and `ollama pull all-minilm` succeeded; on Linux confirm ollama is bound with `OLLAMA_HOST=0.0.0.0`.
- **`antumbra-surrealdb` keeps restarting on Linux**: the data directory is not writable by uid 65532. Run `sudo chown -R 65532:65532 <ANTUMBRA_SURREAL_DATA>`.
- **Windows: `ollama pull` is not found in Git Bash**: run it in PowerShell or CMD instead.

See **[`docker/README.md`](../docker/README.md)** for the stack's security model and **[Using Antumbra](integration.md)** for the agent integration in depth.
