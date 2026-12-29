# Antumbra local Docker stack

A hardened, **non-root** local stack: a SurrealDB v3 server (Antumbra speaks to it with the SurrealDB 4 SDK, which works with 3.x and 4.x servers; see [Moving the server to SurrealDB 4](#moving-the-server-to-surrealdb-4)) plus the `antumbra-mcp` server, with embeddings served by a host ollama, and an optional `antumbra-control-server` for hosted signup. Everything binds to `127.0.0.1` and every container runs as uid 65532 with capabilities dropped and `no-new-privileges`.

## Prerequisites

- Docker (Desktop or Engine).
- A host embeddings endpoint returning 384-dim vectors (matches the store's `EMBED_DIM`). With ollama: `ollama pull all-minilm`.

## Setup

```bash
cp docker/.env.example docker/.env     # fill in SURREAL_PASS, ANTUMBRA_JWT_SECRET, ANTUMBRA_SURREAL_DATA
docker compose -f docker/docker-compose.yml up -d
```

- **SurrealDB** comes up on `ws://127.0.0.1:8000/rpc` (namespace `antumbra`, database `main`, isolated from anything else on the server).
- **antumbra-mcp** comes up on `http://127.0.0.1:8081` once SurrealDB is healthy. `GET /healthz` there answers `200 ok` when the server can read its store and `503` when it cannot, with no token: that, and not the dashboard's page, is what to point a health check at.
- **The reranker** is opt-in: `antumbra setup local --rerank` starts it and points the server at it, and keeps it on in later runs. It reads each recalled memory against the prompt, so recall can order by relevance and can say nothing it found is relevant. A few hundred megabytes, about two minutes to be ready the first time, and slow on a CPU.

Because the database is a real `ws://` server, the MCP server and the CLI can both connect to it at the same time (the console, `antumbra tui`, and your coding agent reach it through the MCP server), unlike the single-writer embedded `surrealkv` file.

## Why these choices

- **Non-root, zero privilege.** The SurrealDB image already runs as uid 65532; the `antumbra-mcp` image ships on `distroless/cc:nonroot`. Both drop all capabilities and set `no-new-privileges`. `antumbra-mcp` runs with a read-only root (it talks to the DB over the wire); it writes only to its two named volumes, `antumbra-weights` (`/weights`, the base model it reads the first time it serves an expert) and `antumbra-adapters` (`/adapters`).
- **Host bind-mount for the data.** A named volume is created root-owned, which the non-root server cannot write. A host bind-mount is writable by the container on Docker Desktop. On a **Linux** host, `chown -R 65532:65532` the `ANTUMBRA_SURREAL_DATA` directory once.
- **rocksdb backend.** A standard server KV backend; the v3 client is agnostic to it over `ws://`.

## Migrating memories in

With the stack up, mint a token and import an export (see `scripts/kushtaka-export.ps1` / `scripts/kushtaka-import.ps1`):

```powershell
# point the import at the dockerized server
$env:ANTUMBRA_URL = 'http://127.0.0.1:8081'
$env:ANTUMBRA_TOKEN = '<token minted with the same ANTUMBRA_JWT_SECRET>'
pwsh scripts/kushtaka-import.ps1 -In kushtaka-export.json
```

## Hosted signup (optional)

`antumbra-control-server` is the control plane: invite-gated signup and magic-link login that mint RS256 tokens. Skip it entirely to stay on the offline HS256 `mint-token` flow.

One-time setup -- generate the RS256 issuer keypair into `docker/keys/` (gitignored) and set the control-plane variables in `docker/.env`:

```bash
openssl genrsa -out docker/keys/control-signing.pem 2048
openssl rsa -in docker/keys/control-signing.pem -pubout -out docker/keys/control-signing.pub.pem
# in docker/.env: ANTUMBRA_MAGIC_SECRET (openssl rand -base64 32), ANTUMBRA_CONTROL_BASE_URL
docker compose -f docker/docker-compose.yml --profile control up -d antumbra-control-server
```

The server refuses to start while `ANTUMBRA_MAGIC_SECRET` is the `.env.example` placeholder (or shorter than 32 chars) -- a copied example file must not ship forgeable links.

The flow: mint an invite (`antumbra-control-server mint-invite`, expires in 14 days by default; `--ttl-days 0` for non-expiring), `POST /signup {email, invite}`, follow the emailed magic link (`GET /magic/verify?token=...`), receive the RS256 JWT. Every magic link is **single-use** (a replayed link is refused even inside its 15-minute window) and link requests sit behind a per-address cooldown (default 60s; `--link-cooldown-secs`; an address's case, spacing and `+tag` count as one), a per-client budget (5 at once, 10 a minute) and a server-wide one (50 at once, 100 a minute). `list-invites` / `revoke-invite <code>` manage outstanding codes. Set `SMTP_HOST/PORT/USER/PASS/FROM` in `docker/.env` for real delivery. For development only, `ANTUMBRA_DEV_MAILER=1` in `docker/.env` logs each magic link to the container's stderr instead (`docker logs antumbra-control-server`), where anyone who reads the logs can sign in. The server refuses to start with neither, and with `SMTP_HOST` set but an SMTP configuration it cannot build; it never falls back to logging links. To make `antumbra-mcp` accept these tokens, run it with `--jwt-public-key /keys/control-signing.pub.pem --jwt-audience antumbra` (mount `./keys` into that container too).

### Least-privilege database access (recommended)

By default the control plane signs in as the SurrealDB instance root. Scope it to a **database-level** user instead, so a compromise of this internet-adjacent service is contained to the `antumbra/main` database:

```bash
# one-time DDL, as root (a ROLES OWNER database user can still run the schema DDL):
echo "DEFINE USER antumbra_control ON DATABASE PASSWORD '<generated>' ROLES OWNER;" \
  | docker exec -i antumbra-surrealdb /surreal sql \
      --endpoint http://localhost:8000 --user root --pass "$SURREAL_PASS" \
      --ns antumbra --db main --hide-welcome
# then in docker/.env:
#   ANTUMBRA_CONTROL_DB_USER=antumbra_control
#   ANTUMBRA_CONTROL_DB_PASS=<generated>
#   ANTUMBRA_CONTROL_DB_AUTH=database
docker compose -f docker/docker-compose.yml --profile control up -d antumbra-control-server
```

## Trace export (optional)

`antumbra-mcp` exports a span per HTTP request and per tool call over OTLP/HTTP once `OTEL_EXPORTER_OTLP_ENDPOINT` is set in `docker/.env`. Compose passes it and the three variables below through, empty when `docker/.env` leaves them out, and an empty one counts as unset, so the export stays off by default and the service is named `antumbra-mcp`. The exporter appends `/v1/traces` to the endpoint. For OpenObserve:

```dotenv
# in docker/.env:
OTEL_EXPORTER_OTLP_ENDPOINT=http://<host>:<port>/api/<org>
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64>,stream-name=default
OTEL_SERVICE_NAME=antumbra-mcp
OTEL_RESOURCE_ATTRIBUTES=deployment.environment=<env>,host.name=<host>
```

`<base64>` is the base64 of `user:password` for an OpenObserve user allowed to ingest. The headers carry that credential, so they ride the environment like the other secrets in `docker/.env`. Name the service with `OTEL_SERVICE_NAME`, not a `service.name` in the attributes. Spans carry no query, memory or document text, no token and no request body (see `crates/antumbra-mcp/src/telemetry.rs`). Recreate the container to pick up a change: `docker compose -f docker/docker-compose.yml up -d antumbra-mcp`.

## Host, container and database metrics (optional)

The spans say how each call went. They cannot say that the machine is short of memory, that a container keeps restarting, or that SurrealDB sits at full CPU, and a stack that stops answering shows only as spans that stop coming. The `telemetry` profile runs an OpenTelemetry Collector beside the stack that reports those, every minute, to the same endpoint:

| what | from |
|---|---|
| host CPU, memory, load, disk I/O, file systems, paging, process counts | `host_metrics`, the host's `/` mounted read-only |
| each container's CPU, memory, I/O, restarts, uptime | `docker_stats`, the Docker socket mounted read-only |
| SurrealDB process CPU, memory, uptime | `surrealdb:8000/metrics` |
| GPU use, memory, temperature, power; the reranker's queue and latency | `gpu-exporter` and `rerank:80/metrics`, with `docker-compose.gpu.yml` |

```dotenv
# in docker/.env, beside OTEL_EXPORTER_OTLP_ENDPOINT:
ANTUMBRA_TELEMETRY_AUTHORIZATION=Basic <base64>   # the Authorization value OTEL_EXPORTER_OTLP_HEADERS carries
```

Write it decoded, with a space after `Basic`. `OTEL_EXPORTER_OTLP_HEADERS` percent-encodes its values (`Basic%20<base64>`) and the tracing SDK decodes them; the collector sends this one as written, and OpenObserve answers an encoded one with 401.

```sh
docker compose -f docker/docker-compose.yml --profile telemetry up -d otel-collector
# on a GPU host, with the same files as the stack:
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml [-f docker/docker-compose.gpu-cdi.yml] \
  --profile telemetry up -d gpu-exporter otel-collector
```

Every metric carries `host.name` from `ANTUMBRA_HOST`. Whoever holds the Docker socket is root on the host, read-only mount or not, which is why the collector is opt-in; it runs as root with every capability dropped, a read-only root file system and no ports. `scripts/server-deploy.sh` recreates it on each deploy when `ANTUMBRA_TELEMETRY_AUTHORIZATION` is set.

## Document of record: copal (optional)

With `ANTUMBRA_COPAL_ADDR` set, `ingest_document` archives each document's original in [copal](https://github.com/Oneiriq/copal) before storing its chunks, and every chunk carries the copal file id and digest. Unset, ingest keeps only the chunks. The `copal` profile runs copal and its own SurrealDB beside the stack. Build the copal image from its repository (or pull the one you publish) and set `COPAL_IMAGE` to it, then:

```dotenv
# in docker/.env:
COPAL_IMAGE=<image>
COPAL_SURREAL_DATA=/path/for/copal-surrealdb     # mkdir -p $COPAL_SURREAL_DATA/db, writable by uid 65532
COPAL_SURREAL_PASS=<generated>
COPAL_BLOB_ENCRYPTION_KEY=<64 hex>                # openssl rand -hex 32; losing it loses every sealed original
COPAL_ADMIN_TOKEN=<generated>
COPAL_EMBEDDING_ADDR=<host:port>                  # an OpenAI-compatible /v1/embeddings, for copal's own search
COPAL_EMBEDDING_MODEL=all-MiniLM-L6-v2
ANTUMBRA_COPAL_ADDR=http://copal:8080
```

```sh
docker compose -f docker/docker-compose.yml --profile copal up -d copal
docker compose -f docker/docker-compose.yml up -d antumbra-mcp
```

copal answers on the compose network and on `127.0.0.1:8092` only: its default `header` auth trusts the caller to name its tenant, which is how antumbra presents each workspace as its own tenant, and why it never belongs on the LAN. For copal's `keys` auth mode, set `ANTUMBRA_COPAL_KEY` (or pass `--copal-keys`) instead.

### Moving copal's database to SurrealDB 4

copal's image has to be from 2026-11-08 or later (Oneiriq/copal `f541e98`), the first built on the SurrealDB 4 SDK. The database is small enough to export and import into an empty directory, so nothing is converted in place and the old directory stays as the way back. On a GPU host add the GPU compose files to each `docker compose` command.

1. **Stop copal and export its database.** Ingest fails until step 4.

   ```sh
   docker compose -f docker/docker-compose.yml --profile copal stop copal
   docker exec antumbra-copal-surrealdb /surreal export --endpoint http://localhost:8000 --user root --ns copal --db copal - > copal-3x.surql
   docker compose -f docker/docker-compose.yml --profile copal stop copal-surrealdb
   mv "$COPAL_SURREAL_DATA" "$COPAL_SURREAL_DATA-3x"
   mkdir -p "$COPAL_SURREAL_DATA/db"   # writable by uid 65532
   ```

2. **Name both images in `docker/.env`, and keep them there:**

   ```dotenv
   COPAL_SURREAL_IMAGE=surrealdb/surrealdb:v4.0.2
   COPAL_IMAGE=ghcr.io/oneiriq/copal:<commit>
   ```

3. **Import, and check the links.** The count must be 0, or the list empty. copal's sweep erases a stored file that nothing links to, so don't start copal otherwise.

   ```sh
   docker compose -f docker/docker-compose.yml --profile copal up -d copal-surrealdb
   docker exec -i antumbra-copal-surrealdb /surreal import --endpoint http://localhost:8000 --user root --ns copal --db copal /dev/stdin < copal-3x.surql
   echo 'SELECT count() AS unlinked FROM blob WHERE refcount > 0 AND array::len(inbound_files) + array::len(inbound_versions) = 0 GROUP ALL;' |
     docker exec -i antumbra-copal-surrealdb /surreal sql --endpoint ws://localhost:8000 --user root --ns copal --db copal --json --hide-welcome
   ```

4. **Start copal:** `docker compose -f docker/docker-compose.yml --profile copal up -d copal`.

To go back, stop both, put `$COPAL_SURREAL_DATA-3x` back and undo step 2; anything written since is lost. Don't import an export into SurrealDB 3.2.4 to 3.3.0: those versions leave the links out, and the sweep would erase every stored file.

## Moving the server to SurrealDB 4

Nothing requires it: Antumbra uses the SurrealDB 4 SDK, which connects to the `v3.2.4` server this stack runs. When you do move the `surrealdb` service to a `v4` image, know that SurrealDB 4.0's upgrade is one-way and, in 4.0, experimental:

- A 4.0 server refuses to start on the data a 3.x server wrote until it is started once with `SURREAL_EXPERIMENTAL_UPGRADE_FROM_3X=true`.
- 4.0 drops RocksDB, which this stack's server uses. On that first start it converts the directory to SurrealKV in place and keeps the RocksDB files in `_rocksdb_backup/` inside it, so it needs room for both. It answers neither `/health` nor `isready` until the conversion finishes.
- A 3.x server cannot read the directory afterwards: it finds no RocksDB data there and starts an empty database. That is why the image is named in `docker/.env` and not only on the command line: a deploy, or any `up` of `antumbra-mcp`, recreates `surrealdb` from the compose file, and without `ANTUMBRA_SURREAL_IMAGE` that is `v3.2.4` again.

The steps, from the repository root; on a GPU host add the GPU compose files to each `docker compose` command. `surreal sql` and `surreal export` read the root password from `SURREAL_PASS` in the container's environment, which compose sets.

1. **Back up with the 3.x server.** A logical export, over HTTP (the websocket endpoint refuses it), and a copy of the data directory with the server stopped:

   ```sh
   docker compose -f docker/docker-compose.yml stop antumbra-mcp
   docker exec antumbra-surrealdb /surreal export --endpoint http://localhost:8000 --user root --ns antumbra --db main - > antumbra-3x.surql
   docker compose -f docker/docker-compose.yml stop surrealdb
   cp -a "$ANTUMBRA_SURREAL_DATA" antumbra-3x-data   # on Linux the files are uid 65532's: copy as a user that can read them
   ```

2. **Name the new image in `docker/.env`, and keep it there:**

   ```dotenv
   ANTUMBRA_SURREAL_IMAGE=surrealdb/surrealdb:v4.0.2
   ```

3. **Convert, once,** in a one-off container on the same directory with the opt-in, removed once it answers:

   ```sh
   docker compose -f docker/docker-compose.yml run -d --name antumbra-surrealdb-upgrade \
     -e SURREAL_EXPERIMENTAL_UPGRADE_FROM_3X=true surrealdb
   until docker exec antumbra-surrealdb-upgrade /surreal isready --endpoint ws://localhost:8000; do sleep 2; done
   docker logs antumbra-surrealdb-upgrade 2>&1 | grep -i migrat
   docker stop antumbra-surrealdb-upgrade && docker rm antumbra-surrealdb-upgrade
   ```

4. **Start it and rebuild the indexes.** The upgrade rewrites no index. A full-text index on a table where a record was updated and later deleted scores too low until it is rebuilt, and an HNSW index built before 3.3.1 in which more than nine records hold one vector leaves records out of nearest-neighbour results; the rest only answer more slowly. Rebuilding all of them, each as its own statement, covers both:

   ```sh
   docker compose -f docker/docker-compose.yml up -d surrealdb
   q() { docker exec -i antumbra-surrealdb /surreal sql --endpoint ws://localhost:8000 --user root --ns antumbra --db main --json --hide-welcome; }
   for t in $(echo 'INFO FOR DB;' | q | jq -r '.[0].tables | keys[]'); do
     for i in $(echo "INFO FOR TABLE $t;" | q | jq -r '.[0].indexes | keys[]'); do
       echo "REBUILD INDEX $i ON $t;" | q
     done
   done
   docker compose -f docker/docker-compose.yml up -d antumbra-mcp
   ```

5. **Compare.** Count each table before step 1 and after step 4 (`SELECT count() FROM memory GROUP ALL;` and so on), and the memories of each workspace (`SELECT tenant_id, count() FROM memory GROUP BY tenant_id;`).

On a store of 10,014 memories and 54,339 memory chunks (533 MB of RocksDB), the conversion took 4 seconds and rebuilding every index 57, and the counts and a fingerprint of every memory's content came through unchanged.

To go back before step 3, remove `ANTUMBRA_SURREAL_IMAGE`. After it, stop the stack, put the copy from step 1 back as `ANTUMBRA_SURREAL_DATA`, and remove `ANTUMBRA_SURREAL_IMAGE`; anything written since is lost. SurrealDB's guide, "Upgrading from 3.x to 4.0", has the rest.

## Notes

- `docker/.env` holds secrets and is gitignored. Move these to a secret manager (Doppler) for anything beyond local use. Compose passes them as environment, never as command-line arguments; a deployment that mounts secrets as files (Docker secrets, Kubernetes, a Key Vault CSI mount) passes `--db-pass-file` and `--jwt-secret-file` to `antumbra-mcp`, and `--db-pass-file` and `--magic-secret-file` to `antumbra-control-server`, instead, so they appear in neither the process arguments nor the environment.
- The first image build of `antumbra-mcp` or `antumbra-control-server` compiles the workspace and is slow; rebuilds are cached.
- The RS256 private key never enters an image; it is bind-mounted read-only at runtime.

## GPU build on a CDI host

A Docker that hands out GPUs through the Container Device Interface (NixOS with `hardware.nvidia-container-toolkit`, or any daemon with CDI enabled and no named `nvidia` runtime) refuses the classic device request in `docker-compose.gpu.yml` with "could not select device driver nvidia". Layer `docker-compose.gpu-cdi.yml` last; it resets that block and asks for `nvidia.com/gpu=all` by CDI name:

```sh
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml -f docker/docker-compose.gpu-cdi.yml up -d surrealdb antumbra-mcp
```
