// app.html: two tabs. "Sign -> text" mounts the sign-to-text page when it is selected and destroys it (camera, worker,
// MediaPipe, model released) when another tab is selected. "Text -> sign" is a placeholder: it is provided separately.
import { mountSignToText } from "./live.js";

const panel = document.getElementById("panel");
const tabs = { sign: document.getElementById("tab-sign"), text: document.getElementById("tab-text") };
let current = null;               // the selected tab
let mounted = null;               // { destroy } of the sign-to-text page, while its tab is selected
let ticket = 0;                   // counts the selections: a mount that was waiting for a destroy gives up if another selection came
let closing = Promise.resolve();  // the page that was destroyed last: the next mount waits until it has let go of the camera

function placeholder() {
  const box = document.createElement("div");
  box.className = "placeholder";
  box.textContent = "Text -> sign is provided separately and is not integrated yet.";
  return box;
}

async function select(name) {
  if (name === current) return;
  current = name;
  const mine = ++ticket;
  for (const [key, tab] of Object.entries(tabs)) tab.setAttribute("aria-selected", String(key === name));
  if (mounted) {
    closing = mounted.destroy();
    mounted = null;
  }
  panel.replaceChildren();
  if (name === "text") {
    panel.append(placeholder());
    return;
  }
  await closing;
  if (mine !== ticket) return;                          // another tab was selected while the old page was letting go
  try {
    mounted = mountSignToText(panel);
  } catch (error) {
    const box = document.createElement("pre");
    box.textContent = `STOPPED: ${error.message}`;
    panel.replaceChildren(box);
  }
}

for (const [name, tab] of Object.entries(tabs)) tab.addEventListener("click", () => select(name));
select("sign");
