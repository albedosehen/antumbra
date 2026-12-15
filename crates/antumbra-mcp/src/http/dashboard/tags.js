// Tags on the Memory page: browse memories by the tags they carry, narrow a
// step at a time, and give a memory a tag or take one away. A memory's tags
// say where it applies (a repository as org:name, else the machine it was
// written on), what kind of note it is, and what it is about. The counts come
// from the server (`memory_tags`), which reads every memory to make them, so
// they are loaded the first time the page is opened, and again when what
// narrows them changes.
//
// Loaded after app.js and manage.js and sharing their helpers (h, byId, call,
// section, attempt, signOut, numbers, memoryAction, memoryForm) and their
// errors. A tag is written with `textContent` through `h`, never as markup.

/** The groups of tags, in the order the page lays them out. */
const TAG_GROUPS = [
  ["repo", "Repositories"],
  ["device", "Machines"],
  ["agent", "Agents"],
  ["kind", "Kinds"],
  ["topic", "Topics"],
];
/** How many tags a group shows before it is opened: fewer on a narrow
 *  screen, where the groups stack above the list and a finger-sized chip
 *  takes a line of its own. */
const TAGS_SHOWN = 12;
const TAGS_SHOWN_NARROW = 6;
const NARROW = window.matchMedia("(max-width: 640px)");
/** The most tags one load asks for. */
const TAGS_ASKED = 300;

const tagState = { loaded: false, ticket: 0, open: new Set(), last: null };

/** Whether the counts are worth loading: once the Memory page has been
 *  opened, and from then on. */
function tagsWanted() {
  const page = byId("tag-groups").closest("[data-view]");
  return Boolean(state.token) && (tagState.loaded || (page && !page.hidden));
}

/** Forget what a token loaded (app.js calls it on signing out). */
function forgetTags() {
  tagState.loaded = false;
  tagState.ticket += 1;
  tagState.last = null;
  byId("tag-summary").textContent = "";
  byId("tag-clear").hidden = true;
}

/** Tags typed into a field, separated by commas. */
function typedTags(text) {
  return String(text ?? "")
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}

/** The counts, narrowed by the chosen tags and the network. */
async function loadTags() {
  const ticket = ++tagState.ticket;
  byId("tag-summary").textContent = "Loading";
  const { network, tags } = memoryForm();
  const args = { limit: TAGS_ASKED };
  if (network) args.network = network;
  if (tags.length) args.tags = tags;
  const out = await call("memory_tags", args);
  // Something newer asked since: its answer owns the panel.
  if (ticket !== tagState.ticket) return;
  tagState.loaded = true;
  tagState.last = out;
  drawTags(out);
}

/** Load the counts from a control, showing a failure in the panel. */
async function tagsAction() {
  try {
    await section(byId("tag-groups"), loadTags);
  } catch (error) {
    if (error instanceof SignedOut) signOut(REFUSED);
  }
}

/** A tag as a button that narrows the list to it, or stops narrowing. */
function tagChip(tag, count) {
  const chosen = state.tags.includes(tag);
  const chip = h(
    "button",
    {
      type: "button",
      class: "chip",
      "aria-pressed": String(chosen),
      title: chosen ? `Stop narrowing to ${tag}` : `Only the memories tagged ${tag}`,
    },
    h("span", { class: "chip-name" }, tag),
    count !== undefined && h("span", { class: "chip-count" }, numbers.format(count)),
  );
  chip.addEventListener("click", () => {
    narrowTo(chosen ? state.tags.filter((t) => t !== tag) : [...state.tags, tag]);
  });
  return chip;
}

/** Narrow the list and the counts to `tags`: what is showing is shown again
 *  under them, and with nothing showing yet, the list is. */
function narrowTo(tags) {
  state.tags = tags;
  const view = state.memory.view ? { ...state.memory.view } : { mode: "list", network: memoryForm().network };
  view.tags = tags.slice();
  memoryAction(view);
  tagsAction();
}

function drawTags(out) {
  const chosen = state.tags;
  const summary = byId("tag-summary");
  const memories = numbers.format(out.memories);
  summary.textContent = chosen.length
    ? `${memories} ${out.memories === 1 ? "memory" : "memories"} tagged ${chosen.join(" and ")}, and what else they carry`
    : `${numbers.format(out.distinct)} ${out.distinct === 1 ? "tag" : "tags"} across ${memories} ${out.memories === 1 ? "memory" : "memories"}`;
  byId("tag-clear").hidden = !chosen.length;
  const groups = [];
  for (const [facet, label] of TAG_GROUPS) {
    const tags = out.tags.filter((t) => t.facet === facet);
    // What is chosen stays in sight, whatever its count.
    tags.sort((a, b) => Number(chosen.includes(b.tag)) - Number(chosen.includes(a.tag)));
    if (!tags.length) continue;
    const open = tagState.open.has(facet);
    const most = NARROW.matches ? TAGS_SHOWN_NARROW : TAGS_SHOWN;
    const shown = open ? tags : tags.slice(0, most);
    const group = h(
      "div",
      { class: "tag-group" },
      h("h5", { class: "tag-group-title" }, label),
      h("div", { class: "chips" }, ...shown.map((t) => tagChip(t.tag, t.count))),
    );
    if (tags.length > most) {
      const more = h(
        "button",
        { type: "button", class: "link small", "aria-expanded": String(open) },
        open ? "Fewer" : `${numbers.format(tags.length - shown.length)} more`,
      );
      more.addEventListener("click", () => {
        if (open) tagState.open.delete(facet);
        else tagState.open.add(facet);
        drawTags(out);
      });
      group.append(more);
    }
    groups.push(group);
  }
  byId("tag-groups").replaceChildren(
    ...(groups.length ? groups : [h("p", { class: "empty" }, "No memory here carries a tag.")]),
  );
}

/** A memory's tags as chips that narrow the list, the button that opens
 *  their editor, and the editor: [row, button, editor]. */
function memoryTags(m) {
  m.tags = m.tags || [];
  const row = h("div", { class: "memory-tags" });
  const drawRow = () => {
    row.replaceChildren(...m.tags.map((t) => tagChip(t)));
    row.hidden = !m.tags.length;
  };
  drawRow();

  const button = h("button", { type: "button", class: "link", "aria-expanded": "false" }, "Tags");
  const editor = h("div", { class: "tag-editor", hidden: true });
  const status = h("span", { class: "small muted", role: "status" });
  const input = h("input", {
    type: "text",
    autocomplete: "off",
    placeholder: "Add tags, separated by commas",
    "aria-label": `Add tags to ${m.id}`,
  });
  const form = h("form", { class: "tag-add" }, input, h("button", { type: "submit", class: "quiet" }, "Add"), status);
  const list = h("ul", { class: "chips tag-list" });

  const change = async (args, doing, done) => {
    const ok = await attempt(status, doing, done, async () => {
      const out = await call("tag_memory", { memory_id: m.id, ...args });
      m.tags = out.tags || [];
    });
    if (!ok) return false;
    drawRow();
    drawList();
    if (tagState.loaded) tagsAction();
    return true;
  };
  const drawList = () => {
    list.replaceChildren(
      ...m.tags.map((tag) => {
        const remove = h("button", { type: "button", class: "chip-remove", "aria-label": `Take away ${tag}` }, "×");
        remove.addEventListener("click", async () => {
          remove.disabled = true;
          if (!(await change({ remove: [tag] }, "Taking it away", `Took away ${tag}.`))) remove.disabled = false;
        });
        return h("li", { class: "chip static" }, h("span", { class: "chip-name" }, tag), remove);
      }),
    );
  };
  drawList();
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const add = typedTags(input.value);
    if (!add.length) {
      input.focus();
      return;
    }
    if (await change({ add }, "Adding", "Added.")) input.value = "";
  });
  editor.append(
    list,
    form,
    h(
      "p",
      { class: "small muted" },
      "Where it applies and what kind of note it is are read off the memory. Take one away and it stays away; add it back to undo.",
    ),
  );
  button.addEventListener("click", () => {
    editor.hidden = !editor.hidden;
    button.setAttribute("aria-expanded", String(!editor.hidden));
    if (!editor.hidden) input.focus();
  });
  return [row, button, editor];
}

function startTags() {
  byId("tag-clear").addEventListener("click", () => narrowTo([]));
  // Turned, or resized past the narrow width: the groups are cut again.
  NARROW.addEventListener("change", () => {
    if (tagState.last) drawTags(tagState.last);
  });
  // A different network narrows the counts as it narrows the list.
  byId("recall").addEventListener("change", (event) => {
    if (event.target.name === "network" && tagState.loaded) tagsAction();
  });
  // The counts load the first time the Memory page is opened.
  window.addEventListener("hashchange", () => {
    if (!tagState.loaded && tagsWanted()) tagsAction();
  });
}
