// The two tabs of app.html. "Sign -> text" mounts the sign-to-text page when it is selected and destroys it (camera, worker, MediaPipe, model
// released) when another tab is selected. "Text -> sign" is a hook: the module js/text2sign.js (provided separately) exports
// mountTextToSign(container, { apiBase }) and is mounted and destroyed the same way. If the module is missing, fails to load or throws, the tab
// shows a plain message and the other tab keeps working. Everything the tabs need is passed in, so that tests can use fakes.
export function createTabs({ panel, buttons, createElement, mountSignToText, loadTextModule, apiBase = "/api" }) {
  let current = null;               // the selected tab
  let mounted = null;               // { destroy } of the mounted page, while its tab is selected
  let ticket = 0;                   // counts the selections: a mount that was waiting gives up if another selection came
  let closing = Promise.resolve();  // the page that was destroyed last: the next mount waits until it has let go of everything

  function message(text, kind = "div") {
    const box = createElement(kind);
    box.className = "placeholder";
    box.textContent = text;
    panel.replaceChildren(box);
  }

  async function mountText(mine) {
    let module;
    try {
      module = await loadTextModule();
    } catch {
      if (mine !== ticket) return;                       // the user has left the tab: the message would land on another tab's panel
      return message("Text -> sign is not available: its module js/text2sign.js could not be loaded.");
    }
    if (mine !== ticket) return;
    try {
      const page = await module.mountTextToSign(panel, { apiBase });
      const handle = { destroy: () => page?.destroy?.() };
      if (mine !== ticket) return handle.destroy();      // another tab was selected while it started
      mounted = handle;
    } catch (error) {
      if (mine === ticket) message(`Text -> sign could not start: ${error.message}`);
    }
  }

  async function select(name) {
    if (name === current) return;
    current = name;
    const mine = ++ticket;
    for (const [key, tab] of Object.entries(buttons)) tab.setAttribute("aria-selected", String(key === name));
    if (mounted) {
      closing = mounted.destroy();
      mounted = null;
    }
    panel.replaceChildren();
    await closing;                                        // a new mount waits until the old page has released everything
    if (mine !== ticket) return;                          // another tab was selected while the old page was letting go
    if (name === "text") return mountText(mine);
    try {
      mounted = mountSignToText(panel);
    } catch (error) {
      message(`STOPPED: ${error.message}`, "pre");
    }
  }

  for (const [name, tab] of Object.entries(buttons)) tab.addEventListener("click", () => select(name));
  return { select };
}
