// The read-only dashboard. Everything on the page comes from
// `POST mcp/call` with the token its user pasted in, so the page sees what that
// token's (tenant, user) sees and no more. Stored text is written as text,
// never parsed as markup.
"use strict";

const TOKEN_KEY = "antumbra.dashboard.token";
const PAGE_SIZE = 25;
const DOCUMENTS_SHOWN = 8;
const RECALL_TOP_K = 20;
const PAIRS_SHOWN = 12;
const STATUS_ORDER = ["active", "dormant", "archived", "deleted"];
/** The page each total is about. */
const STAT_PAGES = { memories: "memory", documents: "knowledge", experts: "experts", boundaries: "experts", compartments: "knowledge" };
const STATS = [
  ["memories", "Memories"],
  ["documents", "Documents"],
  ["experts", "Experts"],
  ["boundaries", "Boundaries"],
  ["compartments", "Compartments"],
];
const REFUSED =
  "The server refused the token: it has expired, been revoked, or was signed with another key.";

const numbers = new Intl.NumberFormat();
const dates = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });
const stamps = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const clock = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });

const state = {
  token: null,
  memories: null,
  memory: { view: null, rows: [], shown: 0, more: false, ticket: 0 },
  // The tags the memory list is narrowed to (tags.js).
  tags: [],
  radius: 0,
  // Expert names by id, from the population, for naming a route.
  experts: new Map(),
  route: 0,
  // The blast radius showing, or null for every pair.
  dependencies: null,
  // Every pair and every service, for the drawn graph.
  graph: null,
};

/** Thrown when the server answers 401: the token no longer opens anything. */
class SignedOut extends Error {}

/** Thrown when an answer arrives for a request something newer replaced: a
 *  sign-out, or a later memory search. It is dropped, never shown. */
class Superseded extends Error {}

const byId = (id) => document.getElementById(id);

/** An element whose children are elements or strings; a string becomes a
 *  text node, so nothing passed here is ever parsed as markup. */
function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (name === "class") node.className = value;
    else node.setAttribute(name, value === true ? "" : String(value));
  }
  node.append(...children.filter((c) => c !== undefined && c !== null && c !== false));
  return node;
}

// Text an agent wrote often holds code between ``` fences. It is drawn as
// what it is: prose as prose, code in a block of its own in a fixed-width
// face, coloured by what each part is, and the fence marks themselves left
// out. Everything is built from text nodes; nothing stored is read as markup.

const CODE_WORDS = new Set(
  (
    "as async await break case catch class const continue def default do else enum export extends false fn for from " +
    "function if impl import in interface let loop match mod mut new nil none null pub return self static struct " +
    "super switch then this throw trait true try type use var where while with yield"
  ).split(" "),
);
/** A fence's label that means JSON, whatever it is called. */
const JSON_LABELS = new Set(["json", "jsonc", "behavior", "behaviour"]);

/** One run of code as spans: strings, numbers, words of the language,
 *  comments, and in JSON the keys apart from the values. */
function codeSpans(code, label) {
  const json = JSON_LABELS.has(label) || /^\s*[[{]/.test(code);
  const out = [];
  const token =
    /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)|(\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)/g;
  let at = 0;
  for (let found = token.exec(code); found; found = token.exec(code)) {
    const [text, comment, string, number, word] = found;
    // JSON has no comments: a `#` or `//` there is inside a value.
    let kind = null;
    if (comment && !json) kind = "com";
    else if (string) kind = json && /^\s*:/.test(code.slice(token.lastIndex)) ? "key" : "str";
    else if (number) kind = "num";
    else if (word && CODE_WORDS.has(word.toLowerCase())) kind = "kw";
    else if (comment) {
      // Not a comment after all: go on from just past its first character.
      token.lastIndex = found.index + 1;
      continue;
    }
    if (!kind) continue;
    if (found.index > at) out.push(code.slice(at, found.index));
    out.push(h("span", { class: `tok-${kind}` }, text));
    at = token.lastIndex;
  }
  if (at < code.length) out.push(code.slice(at));
  return out;
}

/** `text` cut where its ``` fences are: prose and code by turns. A fence
 *  that is never closed (a memory cut short) runs to the end. */
function fenced(text) {
  const parts = [];
  const fence = /```([A-Za-z0-9_+-]*)[ \t]*\n?([\s\S]*?)(?:\n?```|$)/g;
  let at = 0;
  for (let found = fence.exec(text); found; found = fence.exec(text)) {
    if (found.index > at) parts.push({ prose: text.slice(at, found.index) });
    parts.push({ code: found[2], label: found[1].toLowerCase() });
    at = fence.lastIndex;
    if (found[0].length === 0) break;
  }
  if (at < text.length) parts.push({ prose: text.slice(at) });
  return parts;
}

/** Prose with its `inline code` in a fixed-width face, the marks left out. */
function proseNodes(prose) {
  return prose.split(/(`[^`\n]+`)/).map((piece) =>
    piece.length > 2 && piece.startsWith("`") && piece.endsWith("`") ? h("code", {}, piece.slice(1, -1)) : piece,
  );
}

/** A memory's text, drawn: prose, and each fenced run of code as a block. */
function rich(text) {
  const box = h("div", { class: "content rich" });
  for (const part of fenced(String(text ?? ""))) {
    if (part.code !== undefined) {
      if (!part.code.trim()) continue;
      const block = h("pre", { class: "code" }, h("code", {}, ...codeSpans(part.code.replace(/\s+$/, ""), part.label)));
      if (part.label) block.dataset.lang = part.label;
      box.append(block);
    } else if (part.prose.trim()) {
      box.append(h("p", {}, ...proseNodes(part.prose.replace(/^\n+|\n+$/g, ""))));
    }
  }
  return box;
}

/** A memory's text on one line of prose: no fence marks, no backticks. For
 *  where a memory is only glanced at. */
function plain(text) {
  return String(text ?? "")
    .replace(/```[A-Za-z0-9_+-]*/g, " ")
    .replace(/`/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

// The token: kept in this tab's session storage, which the browser clears
// with the tab. Storage can be refused (a private window); then the token
// lasts this load only.

function storedToken() {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

function keepToken(token) {
  try {
    sessionStorage.setItem(TOKEN_KEY, token);
  } catch {
    // Refused: this load only.
  }
}

function forgetToken() {
  try {
    sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Nothing was kept.
  }
}

/** The token's claims, for display only: the server is what checks them. */
function claims(token) {
  const part = token.split(".")[1];
  if (!part) return null;
  try {
    const base64 = part.replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64 + "=".repeat((4 - (base64.length % 4)) % 4);
    const bytes = Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    return null;
  }
}

/** One tool call over the REST shim, as the signed-in identity. */
async function call(tool, args = {}) {
  const token = state.token;
  const res = await fetch("mcp/call", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ tool, arguments: args }),
    cache: "no-store",
    credentials: "omit",
  });
  if (res.status === 401) throw new SignedOut();
  if (!res.ok) {
    const text = await res.text();
    let message = text || `${res.status} ${res.statusText}`;
    try {
      message = JSON.parse(text).error || message;
    } catch {
      // Not JSON: the text is the message.
    }
    throw new Error(message);
  }
  const body = await res.json();
  // Signed out (or in as someone else) while this was in flight: what it
  // fetched belongs to no one on the page now.
  if (state.token !== token) throw new Superseded();
  return body;
}

// Signing in and out

function showGate(message) {
  byId("app").hidden = true;
  byId("gate").hidden = false;
  const error = byId("gate-error");
  error.textContent = message || "";
  error.hidden = !message;
  const input = byId("token");
  input.value = "";
  input.focus();
}

function signOut(message) {
  state.token = null;
  state.memories = null;
  state.memory = { view: null, rows: [], shown: 0, more: false, ticket: state.memory.ticket + 1 };
  state.tags = [];
  forgetTags();
  forgetToken();
  clearSections();
  showGate(message);
}

/** Empty every section, so nothing one token loaded is left in the page for
 *  the next sign-in to show. */
function clearSections() {
  for (const id of ["stats", "population-rows", "compartments", "documents", "behaviors", "memories", "tag-groups", "dependencies", "services", "routed"]) {
    byId(id).replaceChildren();
  }
  for (const id of ["who", "expires", "updated", "population-summary", "documents-summary", "behaviors-summary", "dependencies-summary", "memory-summary", "memory-note"]) {
    byId(id).textContent = "";
  }
  state.radius += 1;
  state.route += 1;
  state.experts = new Map();
  byId("route").reset();
  state.dependencies = null;
  state.graph = null;
  byId("dep-graph").hidden = true;
  byId("pairs-more").hidden = true;
  byId("all-pairs").hidden = true;
  byId("radius").reset();
  byId("memory-note").hidden = true;
  byId("more").hidden = true;
  byId("documents-more").hidden = true;
  byId("browse").textContent = "List all";
  byId("recall").reset();
  clearShell();
  clearManage();
  clearBring();
}

async function open(token) {
  const who = claims(token);
  if (who && typeof who.exp === "number" && who.exp * 1000 <= Date.now()) {
    signOut("That token has expired. Mint a new one.");
    return;
  }
  state.token = token;
  byId("gate").hidden = true;
  byId("app").hidden = false;
  showIdentity(who);
  if (await refresh()) keepToken(token);
}

function showIdentity(who) {
  const expires = byId("expires");
  if (who && typeof who.exp === "number") {
    const at = new Date(who.exp * 1000);
    expires.textContent = `Token expires ${stamps.format(at)}`;
  } else {
    expires.textContent = "";
  }
  // The bar, the menu, the sidebar and the Account page (shell.js).
  showAccount(who);
}

// Loading

/** Load every section. False when the token was refused. */
async function refresh() {
  const button = byId("refresh");
  button.disabled = true;
  try {
    const loads = [
      section(byId("stats"), loadStats),
      section(byId("population-rows"), loadPopulation),
      section(byId("compartments"), loadCompartments),
      section(byId("documents"), loadDocuments),
      section(byId("behaviors"), loadBehaviors),
      section(byId("dependencies"), () => {
        const view = state.dependencies;
        return view ? loadRadius(view.service, view.direction, view.depth) : loadPairs();
      }),
    ];
    if (state.memory.view) loads.push(section(byId("memories"), () => runMemory(state.memory.view)));
    // The tag counts read every memory, so only once the Memory page has
    // been opened (tags.js).
    if (tagsWanted()) loads.push(section(byId("tag-groups"), loadTags));
    // The user's own pages and the Overview's lists (shell.js).
    loads.push(...shellLoads());
    const results = await Promise.allSettled(loads);
    const failed = (kind) => results.some((r) => r.status === "rejected" && r.reason instanceof kind);
    if (failed(Superseded)) return false;
    if (failed(SignedOut)) {
      signOut(REFUSED);
      return false;
    }
    byId("updated").textContent = `Updated ${clock.format(new Date())}`;
    renderAttention();
    showAgentWhenAsked();
    showBringWhenAsked();
    return true;
  } finally {
    button.disabled = false;
  }
}

/** Run one section's load; a failure other than a refused token is shown in
 *  the section, so one tool the server does not offer leaves the rest. */
async function section(target, load) {
  try {
    await load();
  } catch (error) {
    if (error instanceof SignedOut || error instanceof Superseded) throw error;
    const failed = h("p", { class: "failed", role: "alert" }, `Could not load: ${error.message}`);
    target.replaceChildren(target.tagName === "TBODY" ? h("tr", {}, h("td", { colspan: 5 }, failed)) : failed);
  }
}

async function loadStats() {
  const stats = await call("workspace_stats");
  byId("stats").replaceChildren(
    ...STATS.map(([key, label]) =>
      h(
        "div",
        { class: "stat" },
        h("dt", {}, label),
        h("dd", {}, h("a", { href: `#/${STAT_PAGES[key] || "overview"}` }, numbers.format(stats[key] ?? 0))),
      ),
    ),
  );
  state.memories = stats.memories ?? null;
  byId("browse").textContent =
    state.memories === null ? "List all" : `List all ${numbers.format(state.memories)}`;
}

function statusRank(status) {
  const rank = STATUS_ORDER.indexOf(status);
  return rank < 0 ? STATUS_ORDER.length : rank;
}

async function loadPopulation() {
  const { experts } = await call("population");
  state.experts = new Map(experts.map((e) => [e.id, e.name]));
  const rows = byId("population-rows");
  const summary = byId("population-summary");
  if (!experts.length) {
    summary.textContent = "";
    rows.replaceChildren(
      h("tr", {}, h("td", { colspan: 5, class: "empty" }, "No experts yet: the population has not been seeded.")),
    );
    return;
  }
  const sorted = [...experts].sort(
    (a, b) =>
      statusRank(a.status) - statusRank(b.status) ||
      b.fitness - a.fitness ||
      a.name.localeCompare(b.name),
  );
  rows.replaceChildren(...sorted.map(expertRow));
  const tally = new Map();
  for (const e of sorted) tally.set(e.status, (tally.get(e.status) || 0) + 1);
  summary.textContent = [...tally].map(([status, n]) => `${numbers.format(n)} ${status}`).join(" · ");
}

function expertRow(e) {
  const fill = h("span");
  const fitness = typeof e.fitness === "number" ? Math.min(1, Math.max(0, e.fitness)) : 0;
  fill.style.setProperty("--value", String(fitness));
  const known = STATUS_ORDER.includes(e.status) ? e.status : "other";
  return h(
    "tr",
    {},
    h("td", {}, h("span", { class: "name" }, e.name), h("span", { class: "id" }, e.id)),
    h("td", { class: "num" }, String(e.generation)),
    h(
      "td",
      { class: "num" },
      h("span", { class: "fitness" }, h("span", { class: "meter", "aria-hidden": "true" }, fill), fixed(e.fitness, 3)),
    ),
    h("td", {}, h("span", { class: `status status-${known}` }, e.status)),
    h("td", {}, e.private ? "Private" : "Shared"),
  );
}

async function loadCompartments() {
  const { compartments } = await call("list_compartments");
  const list = byId("compartments");
  if (!compartments.length) {
    list.replaceChildren(h("li", { class: "empty" }, "None yet."));
    return;
  }
  list.replaceChildren(
    ...compartments.map((c) =>
      h(
        "li",
        {},
        h("div", {}, h("span", { class: "name" }, c.name), h("span", { class: "id" }, c.id)),
        h("span", { class: "muted small" }, c.origin),
      ),
    ),
  );
}

/** The knowledge documents, by title: the first few, and the rest on asking. */
async function loadDocuments() {
  const { documents } = await call("list_documents");
  const list = byId("documents");
  const more = byId("documents-more");
  byId("documents-summary").textContent = documents.length
    ? `${numbers.format(documents.length)} ingested`
    : "";
  more.hidden = true;
  if (!documents.length) {
    list.replaceChildren(h("li", { class: "empty" }, "None yet."));
    return;
  }
  const row = (d) =>
    h(
      "li",
      {},
      h("span", { class: "name" }, d.title),
      h(
        "span",
        { class: "muted small nowrap" },
        `${numbers.format(d.chunks)} ${d.chunks === 1 ? "chunk" : "chunks"}${d.archived ? " · archived" : ""}`,
      ),
    );
  list.replaceChildren(...documents.slice(0, DOCUMENTS_SHOWN).map(row));
  const rest = documents.slice(DOCUMENTS_SHOWN);
  if (rest.length) {
    more.textContent = `Show ${numbers.format(rest.length)} more`;
    more.hidden = false;
    more.onclick = () => {
      list.append(...rest.map(row));
      more.hidden = true;
    };
  }
}

// Routing a task: which expert would take it, by the same gate an agent's
// `route` goes through, and the answer through it where the server serves.
// Neither writes anything.

function routedNote(text) {
  return h("p", { class: "note small" }, text);
}

/** A scope as a name: a repository's by its last part, any other as it is. */
function scopeName(scope) {
  const parts = String(scope).split("/");
  return parts[parts.length - 1] || String(scope);
}

/** What a standing expert's reading for a task comes to. */
function standingSays(s) {
  if (s.answers) return "answers it";
  return s.in_scope ? "in scope, too far to answer alone" : "for its repository only";
}

/** Where a behavior near a task stands. */
function taughtSays(t) {
  if (t.learned === true) return "learned";
  if (t.learned === false) return "not learned at its last training";
  return t.status === "proposed" ? "proposed, waiting to be accepted" : "not trained yet";
}

/** One row of a reading: a name over its detail, and a tag beside a meter. */
function nearRow(name, detail, tag, similarity) {
  return h(
    "li",
    {},
    h("div", {}, h("span", { class: "name" }, name), h("span", { class: "id" }, detail)),
    h("span", { class: "nowrap" }, h("span", { class: "tag" }, tag), " ", weightCell(similarity)),
  );
}

/**
 * What a task is near, of the user's own: their standing experts, which are
 * never routed to, and the nearest of what they have taught. A workspace of
 * standing experts is routed to none of them for any task, so this is the
 * half of the answer it has. A server from before it read them sends neither.
 */
function nearPanels(out) {
  const panels = [];
  const standing = out.standing || [];
  if (standing.length) {
    panels.push(
      routedNote("Standing experts, the closest to this task first:"),
      h(
        "div",
        { class: "panel" },
        h(
          "ul",
          { class: "list" },
          ...standing.map((s) => nearRow(scopeName(s.scope), s.scope, standingSays(s), s.similarity)),
        ),
      ),
    );
  }
  const taught = out.taught || [];
  if (taught.length) {
    panels.push(
      routedNote("The nearest of what you have taught:"),
      h(
        "div",
        { class: "panel" },
        h(
          "ul",
          { class: "list" },
          ...taught.map((t) => nearRow(t.rule, `${t.scope} · ${t.status}`, taughtSays(t), t.similarity)),
        ),
      ),
    );
  }
  return panels;
}

async function runRoute(task) {
  const ticket = ++state.route;
  const out = await call("route", { task, top_k: 5 });
  if (ticket !== state.route) return;
  const target = byId("routed");
  if (out.escalate) {
    // With none routed, a standing expert answers a task in its scope that is
    // like what it was taught; failing one, the agent.
    const answers = (out.standing || []).find((s) => s.answers);
    const lead = answers
      ? `No expert is routed to it; your standing expert ${scopeName(answers.scope)} answers it.`
      : "No expert takes it; it goes to your agent.";
    target.replaceChildren(
      routedNote(`${lead} Why: ${out.reason || "nothing covers it"}.`),
      ...nearPanels(out),
    );
    return;
  }
  target.replaceChildren(
    h(
      "div",
      { class: "panel" },
      h(
        "ul",
        { class: "list" },
        ...out.routes.map((r) =>
          h(
            "li",
            {},
            h(
              "div",
              {},
              h("span", { class: "name" }, state.experts.get(r.expert_id) || r.expert_id),
              h("span", { class: "id" }, r.expert_id),
            ),
            h(
              "span",
              { class: "nowrap" },
              r.private && h("span", { class: "tag" }, "private"),
              " ",
              weightCell(r.probability),
            ),
          ),
        ),
      ),
    ),
    ...nearPanels(out),
  );
}

async function runAnswer(task) {
  const ticket = ++state.route;
  byId("routed").replaceChildren(routedNote("Answering"));
  const out = await call("answer", { task });
  if (ticket !== state.route) return;
  const target = byId("routed");
  if (out.escalate) {
    target.replaceChildren(routedNote(`Not answered here; it goes to your agent. ${out.note || ""}`.trim()));
    return;
  }
  const by = out.expert_id ? state.experts.get(out.expert_id) || out.expert_id : "an expert";
  target.replaceChildren(
    routedNote(`Answered by ${by}.`),
    h("div", { class: "panel" }, h("p", { class: "answer" }, out.answer)),
  );
}

/** Run a route or an answer from the form, showing a failure under it. */
async function routeAction(run) {
  const task = byId("route").elements.task.value.trim();
  if (!task) {
    byId("task").focus();
    return;
  }
  try {
    await section(byId("routed"), () => run(task));
  } catch (error) {
    if (error instanceof SignedOut) signOut(REFUSED);
  }
}

// Dependencies: every pair, strongest first, and a service's blast radius on
// asking. Each edge shows its source and what says so, so the graph is read
// as evidence, not taken on trust.

/** One edge's evidence: its source, what it is, its weight now, the file. */
function edgeItem(e) {
  return h(
    "li",
    {},
    h(
      "div",
      { class: "meta" },
      h("span", { class: "tag" }, e.source),
      e.detail && h("span", {}, e.detail),
      h("span", {}, `weight ${fixed(e.weight, 2)}`),
      e.reinforcement > 0 && h("span", {}, `seen ${numbers.format(e.reinforcement + 1)}×`),
      h("span", {}, "last seen ", when(e.last_seen)),
      e.anchor && anchor(e.anchor),
    ),
  );
}

/** A service name that opens its blast radius. */
function serviceButton(name) {
  const button = h("button", { type: "button", class: "link pair-service" }, name);
  button.addEventListener("click", () => {
    byId("service").value = name;
    radiusAction();
  });
  return button;
}

// The graph, drawn. Services are in columns, a service before what it
// depends on, so the picture reads left to right as a chain of "depends on".

const SVG = "http://www.w3.org/2000/svg";
/** The drawing's width in its own units, a row's height, a box's, and the
 *  most services drawn at once: past that only a walk's own are. */
const GRAPH = { width: 960, row: 40, box: 28, most: 48 };
/** The weakest pair a walk follows: the server's default floor. */
const WALKED_FROM = 0.4;

/** An SVG element. Like `h`: a string child becomes a text node. */
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    node.setAttribute(name, String(value));
  }
  node.append(...children.filter((c) => c !== undefined && c !== null && c !== false));
  return node;
}

/**
 * Where each service goes: its column, the longest run of pairs that ends at
 * it, and its place down the column, ordered by where its neighbors sit,
 * which is what uncrosses most lines. Every pair is relaxed once a service at
 * most, so a cycle settles with one of its pairs pointing backward.
 */
function graphLayout(names, pairs) {
  const at = new Map(names.map((name, i) => [name, i]));
  const edges = pairs
    .map((p) => [at.get(p.from), at.get(p.to)])
    .filter(([from, to]) => from !== undefined && to !== undefined && from !== to);
  const layer = names.map(() => 0);
  for (let pass = 0; pass < names.length; pass += 1) {
    let moved = false;
    for (const [from, to] of edges) {
      const next = layer[from] + 1;
      if (layer[to] < next && next < names.length) {
        layer[to] = next;
        moved = true;
      }
    }
    if (!moved) break;
  }
  const columns = Array.from({ length: Math.max(0, ...layer) + 1 }, () => []);
  names.forEach((_, i) => columns[layer[i]].push(i));
  const shares = () => {
    const share = names.map(() => 0);
    for (const column of columns) column.forEach((n, i) => (share[n] = (i + 0.5) / column.length));
    return share;
  };
  for (let sweep = 0; sweep < 4; sweep += 1) {
    const down = sweep % 2 === 0;
    const order = [...columns.keys()];
    if (!down) order.reverse();
    for (const c of order) {
      const share = shares();
      const key = (n) => {
        const near = edges
          .filter(([from, to]) => (down ? to === n && layer[from] < c : from === n && layer[to] > c))
          .map(([from, to]) => share[down ? from : to]);
        return near.length ? near.reduce((a, b) => a + b, 0) / near.length : share[n];
      };
      columns[c] = columns[c]
        .map((n) => [key(n), n])
        .sort((a, b) => a[0] - b[0])
        .map(([, n]) => n);
    }
  }
  return columns;
}

/**
 * Draw the graph: every service, or, in a workspace with more than can be
 * read at once, the service a walk starts from and what it reached. `origin`
 * and `reached` are the blast radius showing, when one is.
 */
function drawGraph(origin, reached) {
  const figure = byId("dep-graph");
  const note = byId("dep-graph-note");
  const data = state.graph;
  note.textContent = "";
  if (!data || !data.pairs.length) {
    figure.hidden = true;
    return;
  }
  const within = new Set(reached.map((r) => r.service));
  const walked = new Set(reached.flatMap((r) => r.path.map((p) => `${p.from}\n${p.to}`)));
  let names = data.services;
  if (names.length > GRAPH.most) {
    if (!origin) {
      figure.hidden = true;
      return;
    }
    names = [origin, ...within];
    note.textContent = `Showing ${numbers.format(names.length)} of ${numbers.format(data.services.length)} services: the one picked and what the walk reached.`;
  }
  const drawn = new Set(names);
  const pairs = data.pairs.filter((p) => drawn.has(p.from) && drawn.has(p.to));
  const columns = graphLayout(names, pairs);
  const column = GRAPH.width / columns.length;
  const tallest = Math.max(...columns.map((c) => c.length));
  const height = tallest * GRAPH.row + 24;
  const box = Math.max(60, Math.min(200, column - 56));
  const at = new Map();
  columns.forEach((services, c) => {
    const top = (height - services.length * GRAPH.row) / 2;
    services.forEach((n, i) => {
      at.set(names[n], { x: c * column + 10, y: top + i * GRAPH.row + (GRAPH.row - GRAPH.box) / 2 });
    });
  });
  // About 6.6 units a letter at this size; a name that does not fit is cut,
  // and its whole slug is the box's title.
  const letters = Math.max(4, Math.floor((box - 16) / 6.6));
  const label = (name) => {
    const short = scopeName(name);
    return short.length > letters ? `${short.slice(0, letters - 1)}…` : short;
  };
  const arrow = (id, lit) =>
    svg(
      "marker",
      { id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto" },
      svg("path", { d: "M0 0L8 4L0 8z", class: lit ? "dep-arrowhead lit" : "dep-arrowhead" }),
    );
  const lines = pairs.map((p) => {
    const from = at.get(p.from);
    const to = at.get(p.to);
    const lit = walked.has(`${p.from}\n${p.to}`);
    const [x1, y1] = [from.x + box, from.y + GRAPH.box / 2];
    const [x2, y2] = [to.x - 3, to.y + GRAPH.box / 2];
    const mid = (x1 + x2) / 2;
    return svg("path", {
      d: `M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`,
      class: ["dep-edge", lit && "lit", p.weight < WALKED_FROM && "weak"].filter(Boolean).join(" "),
      "data-src": p.evidence.length ? p.evidence[0].source : "claimed",
      "marker-end": `url(#${lit ? "dep-arrow-lit" : "dep-arrow"})`,
    });
  });
  // The lines a walk took go over the rest.
  lines.sort((a, b) => Number(a.classList.contains("lit")) - Number(b.classList.contains("lit")));
  const boxes = names.map((name) => {
    const { x, y } = at.get(name);
    const kind = name === origin ? "origin" : within.has(name) ? "reached" : "";
    const node = svg(
      "g",
      {
        class: `dep-node ${kind}`.trim(),
        role: "button",
        tabindex: 0,
        "aria-label": `${name}: show its blast radius`,
      },
      svg("title", {}, name),
      svg("rect", { x, y, width: box, height: GRAPH.box, rx: 6 }),
      svg("text", { x: x + 8, y: y + GRAPH.box / 2 + 4 }, label(name)),
    );
    const pick = () => {
      byId("service").value = name;
      radiusAction();
    };
    node.addEventListener("click", pick);
    node.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        pick();
      }
    });
    return node;
  });
  const drawing = byId("dep-svg");
  drawing.setAttribute("viewBox", `0 0 ${GRAPH.width} ${height}`);
  drawing.replaceChildren(
    svg("defs", {}, arrow("dep-arrow", false), arrow("dep-arrow-lit", true)),
    svg("g", {}, ...lines),
    svg("g", {}, ...boxes),
  );
  figure.hidden = false;
}

function weightCell(weight) {
  const fill = h("span");
  fill.style.setProperty("--value", String(Math.min(1, Math.max(0, weight || 0))));
  return h(
    "span",
    { class: "fitness" },
    h("span", { class: "meter", "aria-hidden": "true" }, fill),
    fixed(weight, 2),
  );
}

/** Every pair in the workspace: the strongest few, and the rest on asking. */
async function loadPairs() {
  const ticket = ++state.radius;
  const out = await call("list_dependencies", { limit: 200 });
  if (ticket !== state.radius) return;
  state.dependencies = null;
  state.graph = out;
  drawGraph(null, []);
  byId("services").replaceChildren(...out.services.map((s) => h("option", { value: s })));
  byId("all-pairs").hidden = true;
  const summary = byId("dependencies-summary");
  const panel = byId("dependencies");
  const more = byId("pairs-more");
  more.hidden = true;
  if (!out.pairs.length) {
    summary.textContent = "";
    panel.replaceChildren(
      h(
        "p",
        { class: "empty" },
        "No dependencies recorded. `antumbra claude dependencies` reads them from your repositories' manifests, and the GitHub App keeps them current.",
      ),
    );
    return;
  }
  summary.textContent =
    `${numbers.format(out.total)} ${out.total === 1 ? "pair" : "pairs"} among ` +
    `${numbers.format(out.services.length)} services, strongest first`;
  const body = h("tbody");
  const row = (p) =>
    h(
      "tr",
      {},
      h("td", {}, serviceButton(p.from)),
      h("td", {}, serviceButton(p.to)),
      h("td", { class: "num" }, weightCell(p.weight)),
      h("td", {}, h("ul", { class: "evidence" }, ...p.evidence.map(edgeItem))),
    );
  body.append(...out.pairs.slice(0, PAIRS_SHOWN).map(row));
  panel.replaceChildren(
    h(
      "div",
      { class: "table-wrap" },
      h(
        "table",
        {},
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            h("th", { scope: "col" }, "Service"),
            h("th", { scope: "col" }, "Depends on"),
            h("th", { scope: "col", class: "num" }, "Weight"),
            h("th", { scope: "col" }, "Evidence"),
          ),
        ),
        body,
      ),
    ),
  );
  const rest = out.pairs.slice(PAIRS_SHOWN);
  if (rest.length) {
    more.textContent = `Show ${numbers.format(rest.length)} more`;
    more.hidden = false;
    more.onclick = () => {
      body.append(...rest.map(row));
      more.hidden = true;
    };
  }
}

/** What a change to a service reaches, or what it needs, each by its
 *  strongest path with every hop's evidence. */
async function loadRadius(service, direction, depth) {
  const ticket = ++state.radius;
  const summary = byId("dependencies-summary");
  summary.textContent = "Loading";
  // The graph is drawn from every pair, which a page opened on a radius has
  // not read yet.
  const [out, pairs] = await Promise.all([
    call("blast_radius", { service, direction, depth }),
    state.graph ? state.graph : call("list_dependencies", { limit: 200 }),
  ]);
  if (ticket !== state.radius) return;
  state.dependencies = { service, direction, depth };
  state.graph = pairs;
  drawGraph(out.service, out.reached);
  byId("pairs-more").hidden = true;
  byId("all-pairs").hidden = false;
  const panel = byId("dependencies");
  const dependents = out.direction === "dependents";
  const n = out.reached.length;
  const far = `within ${numbers.format(depth)} ${depth === 1 ? "hop" : "hops"}`;
  summary.textContent = dependents
    ? `${numbers.format(n)} ${n === 1 ? "service depends" : "services depend"} on ${out.service} ${far}, strongest path first`
    : `${out.service} depends on ${numbers.format(n)} ${n === 1 ? "service" : "services"} ${far}, strongest path first`;
  if (!n) {
    panel.replaceChildren(
      h(
        "p",
        { class: "empty" },
        out.edges
          ? "Nothing this way above the weight floor: no edge, or only ones too weak or too faded to walk."
          : "No dependencies recorded in this workspace yet.",
      ),
    );
    return;
  }
  const hop = (p) =>
    h(
      "div",
      { class: "hop" },
      h("p", {}, `${p.from} → ${p.to} · weight ${fixed(p.weight, 2)}`),
      h("ul", { class: "evidence" }, ...p.evidence.map(edgeItem)),
    );
  panel.replaceChildren(
    h(
      "ul",
      { class: "list" },
      ...out.reached.map((r) => {
        const chain = dependents
          ? [...r.path].reverse().map((p) => p.from).concat(out.service)
          : [out.service, ...r.path.map((p) => p.to)];
        // The hop that joins this service to the path is its own evidence;
        // the hops nearer the start are shown with the services they reach,
        // and here on asking.
        const own = r.path[r.path.length - 1];
        const nearer = r.path.slice(0, -1);
        const rest = h("div", { hidden: true }, ...nearer.map(hop));
        const toggle =
          nearer.length > 0 &&
          h("button", { type: "button", class: "link", "aria-expanded": "false" }, "The whole path");
        if (toggle) {
          toggle.addEventListener("click", () => {
            rest.hidden = !rest.hidden;
            toggle.setAttribute("aria-expanded", String(!rest.hidden));
            toggle.textContent = rest.hidden ? "The whole path" : "Only its own hop";
          });
        }
        return h(
          "li",
          {},
          h(
            "div",
            { class: "reached" },
            serviceButton(r.service),
            h("span", { class: "path" }, chain.join(" → ")),
            hop(own),
            rest,
            toggle && h("div", { class: "actions-row" }, toggle),
          ),
          h(
            "span",
            { class: "muted small nowrap" },
            `${numbers.format(r.depth)} ${r.depth === 1 ? "hop" : "hops"} · ${fixed(r.weight, 2)}`,
          ),
        );
      }),
    ),
  );
}

/** Run a blast radius from the form, showing a failure in the section. */
async function radiusAction() {
  const form = byId("radius");
  const service = form.elements.service.value.trim();
  if (!service) {
    byId("service").focus();
    return;
  }
  try {
    await section(byId("dependencies"), () =>
      loadRadius(service, form.elements.direction.value, Number(form.elements.depth.value) || 3),
    );
  } catch (error) {
    if (error instanceof SignedOut) signOut(REFUSED);
  }
}

// Memory: recalled by meaning, or listed most recently updated first. A list
// comes from the server a page at a time, so a large store costs one page per
// "Show more"; a recall is one answer, shown a page at a time.

function memoryForm() {
  const form = byId("recall");
  return { query: form.elements.query.value.trim(), network: form.elements.network.value, tags: state.tags.slice() };
}

/** What a view narrows by, as the memory tools take it. */
function memoryFilter(view) {
  const filter = {};
  if (view.network) filter.network = view.network;
  if (view.tags && view.tags.length) filter.tags = view.tags;
  return filter;
}

/** Where a view looks, said after a count: " in bank, tagged hooks". */
function memoryWhere(view) {
  const parts = [];
  if (view.network) parts.push(` in ${view.network}`);
  if (view.tags && view.tags.length) parts.push(` tagged ${view.tags.join(" and ")}`);
  return parts.join(",");
}

async function runMemory(view) {
  const ticket = ++state.memory.ticket;
  state.memory.view = view;
  const summary = byId("memory-summary");
  const note = byId("memory-note");
  const list = byId("memories");
  summary.textContent = "Loading";
  const filter = memoryFilter(view);
  const where = memoryWhere(view);
  const request =
    view.mode === "recall"
      ? call("recall_memories", { ...filter, query: view.query, top_k: RECALL_TOP_K })
      : call("list_memories", { ...filter, limit: PAGE_SIZE });
  // A later search started while this one was in flight; it owns the list,
  // whether this one answered or failed.
  const out = await request.finally(() => {
    if (ticket !== state.memory.ticket) throw new Superseded();
  });
  const rows = out.memories;
  note.hidden = true;
  byId("more").hidden = true;
  if (view.mode === "recall") {
    summary.textContent = `${numbers.format(rows.length)} recalled${where}, nearest first`;
    if (out.nothing_cleared_the_floor) {
      note.textContent = "Nothing recalled cleared the relevance floor: no stored memory answers this.";
      note.hidden = false;
    }
  }
  state.memory.rows = rows;
  state.memory.more = Boolean(out.more);
  state.memory.shown = 0;
  list.replaceChildren();
  if (!rows.length && note.hidden) {
    list.replaceChildren(h("li", { class: "empty" }, "Nothing here."));
  }
  showMore();
}

/** Show the next page: the rest of what is loaded, or, in a list with every
 *  loaded row shown, the server's next page. */
async function showMore() {
  const memory = state.memory;
  const more = byId("more");
  if (memory.shown >= memory.rows.length && memory.more) {
    const ticket = memory.ticket;
    const filter = memoryFilter(memory.view);
    more.disabled = true;
    try {
      const out = await call("list_memories", { ...filter, limit: PAGE_SIZE, offset: memory.rows.length });
      // A newer search owns the list now.
      if (ticket !== state.memory.ticket) return;
      memory.rows.push(...out.memories);
      memory.more = Boolean(out.more);
    } catch (error) {
      if (error instanceof SignedOut) signOut(REFUSED);
      if (!(error instanceof SignedOut || error instanceof Superseded)) {
        const note = byId("memory-note");
        note.textContent = `Could not load more: ${error.message}`;
        note.hidden = false;
      }
      return;
    } finally {
      more.disabled = false;
    }
  }
  const next = memory.rows.slice(memory.shown, memory.shown + PAGE_SIZE);
  byId("memories").append(...next.map(memoryItem));
  memory.shown += next.length;
  const left = memory.rows.length - memory.shown;
  more.hidden = left <= 0 && !memory.more;
  more.textContent =
    left > 0 ? `Show ${numbers.format(Math.min(PAGE_SIZE, left))} more of ${numbers.format(left)}` : "Show more";
  if (memory.view && memory.view.mode === "list") byId("memory-summary").textContent = listSummary();
  // Only a memory long enough to be clamped gets a toggle, which takes layout
  // to know.
  requestAnimationFrame(offerToggles);
}

/** How much of a list is showing: of how many, when the count is known. */
function listSummary() {
  const { view, shown, more } = state.memory;
  const narrowed = Boolean(view.network || (view.tags && view.tags.length));
  const total = !narrowed && state.memories !== null ? state.memories : null;
  const where = memoryWhere(view);
  const count =
    total !== null
      ? `${numbers.format(shown)} of ${numbers.format(total)}`
      : `${numbers.format(shown)}${more ? " so far" : ""}${where}`;
  return `${count}, most recently updated first`;
}

function offerToggles() {
  for (const item of byId("memories").querySelectorAll(".memory:not([data-measured])")) {
    item.dataset.measured = "";
    const content = item.querySelector(".content");
    if (content.scrollHeight > content.clientHeight + 1) item.querySelector(".toggle").hidden = false;
  }
}

function memoryItem(m) {
  const toggle = h("button", { type: "button", class: "link toggle", "aria-expanded": "false", hidden: true }, "Show all");
  const [relate, relations] = relationsOf(m);
  // Its tags, which narrow the list, and what gives or takes them (tags.js).
  const [tags, retag, editor] = memoryTags(m);
  const item = h(
    "li",
    { class: "memory" },
    rich(m.content),
    tags,
    memoryMeta(m),
    // Reinforce, penalize, forget (manage.js).
    h("div", { class: "actions-row" }, toggle, relate, retag, ...memoryActions(m)),
    editor,
    relations,
  );
  toggle.addEventListener("click", () => {
    const open = item.classList.toggle("open");
    toggle.setAttribute("aria-expanded", String(open));
    toggle.textContent = open ? "Show less" : "Show all";
  });
  return item;
}

/** A number to `digits` places, or "unknown" when the value is not one. */
function fixed(value, digits) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "unknown";
}

/** A date, with the full time on hover. */
function when(iso) {
  const at = new Date(iso);
  if (Number.isNaN(at.getTime())) return iso;
  return h("time", { datetime: iso, title: stamps.format(at) }, dates.format(at));
}

function anchor(p) {
  const text = `${p.repo} @ ${p.commit.slice(0, 7)}${p.branch ? ` on ${p.branch}` : ""}${p.path ? ` · ${p.path}` : ""}`;
  return h("span", { class: "mono", title: p.commit }, text);
}

function memoryMeta(m) {
  return h(
    "div",
    { class: "meta" },
    h("span", { class: "tag" }, m.network),
    h("span", {}, `confidence ${fixed(m.confidence, 2)}`),
    m.reinforcement > 0 && h("span", {}, `reinforced ${numbers.format(m.reinforcement)}×`),
    h("span", {}, "updated ", when(m.updated_at)),
    m.provenance && anchor(m.provenance),
    m.truncated && h("span", {}, `the start of ${numbers.format(m.content_chars)} characters`),
    m.orphaned_at && h("span", { class: "flag" }, "orphaned ", when(m.orphaned_at)),
    h("span", { class: "id" }, m.id),
  );
}

/** A memory's relations to others (the `memory_edge` graph, one step out):
 *  a toggle, and the panel it opens, fetched the first time it opens. */
function relationsOf(m) {
  const button = h("button", { type: "button", class: "link", "aria-expanded": "false" }, "Relations");
  const panel = h("div", { class: "relations", hidden: true });
  let loaded = false;
  button.addEventListener("click", async () => {
    const open = panel.hidden;
    panel.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (!open || loaded) return;
    loaded = true;
    panel.replaceChildren(h("p", { class: "empty" }, "Loading"));
    try {
      const { neighbors } = await call("get_neighbors", { memory_id: m.id });
      panel.replaceChildren(
        neighbors.length
          ? h("ul", { class: "relation-list" }, ...neighbors.map(relationRow))
          : h("p", { class: "empty" }, "No relations from this memory."),
      );
    } catch (error) {
      if (error instanceof SignedOut) signOut(REFUSED);
      if (error instanceof SignedOut || error instanceof Superseded) return;
      loaded = false;
      panel.replaceChildren(h("p", { class: "failed", role: "alert" }, `Could not load: ${error.message}`));
    }
  });
  return [button, panel];
}

/** One relation: its type and weight, then the memory it leads to. */
function relationRow(n) {
  return h(
    "li",
    {},
    h(
      "div",
      { class: "meta" },
      h("span", { class: "tag" }, n.edge_type),
      h("span", {}, `weight ${fixed(n.weight, 2)}`),
      h("span", {}, n.memory.network),
      h("span", { class: "id" }, n.memory.id),
    ),
    h("p", { class: "relation-content" }, n.memory.content),
  );
}

/** Run a memory load from a control, showing a failure in the section. */
async function memoryAction(view) {
  try {
    await section(byId("memories"), () => runMemory(view));
  } catch (error) {
    if (error instanceof SignedOut) signOut(REFUSED);
  }
}

function start() {
  startShell();
  startManage();
  startBring();
  startTags();
  byId("gate-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const token = byId("token").value.trim().replace(/^Bearer\s+/i, "");
    if (token) open(token);
  });
  byId("signout").addEventListener("click", () => signOut(""));
  byId("refresh").addEventListener("click", () => refresh());
  byId("recall").addEventListener("submit", (event) => {
    event.preventDefault();
    const { query, network, tags } = memoryForm();
    if (!query) {
      byId("query").focus();
      return;
    }
    memoryAction({ mode: "recall", query, network, tags });
  });
  byId("browse").addEventListener("click", () => {
    const { network, tags } = memoryForm();
    memoryAction({ mode: "list", network, tags });
  });
  // A different network re-runs what is showing, under the new filter.
  byId("recall").addEventListener("change", (event) => {
    if (event.target.name === "network" && state.memory.view) {
      memoryAction({ ...state.memory.view, network: event.target.value });
    }
  });
  byId("more").addEventListener("click", showMore);
  byId("route").addEventListener("submit", (event) => {
    event.preventDefault();
    routeAction(runRoute);
  });
  byId("answer").addEventListener("click", () => routeAction(runAnswer));
  byId("radius").addEventListener("submit", (event) => {
    event.preventDefault();
    radiusAction();
  });
  // A different direction, or a different distance, re-runs what is showing.
  byId("radius").addEventListener("change", (event) => {
    const walk = event.target.name === "direction" || event.target.name === "depth";
    if (walk && !byId("all-pairs").hidden) radiusAction();
  });
  byId("all-pairs").addEventListener("click", async () => {
    try {
      await section(byId("dependencies"), loadPairs);
    } catch (error) {
      if (error instanceof SignedOut) signOut(REFUSED);
    }
  });

  const token = storedToken();
  if (token) open(token);
  else showGate("");
}

// After every deferred script has run: the sections in their own files
// (behaviors.js) define loaders the first refresh calls.
document.addEventListener("DOMContentLoaded", start);
