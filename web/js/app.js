// app.html: the two tabs (js/tabs.js). "Sign -> text" is js/live.js; "Text -> sign" is js/text2sign.js when it exists (see WEB_INTEGRATION.md).
import { mountSignToText } from "./live.js";
import { createTabs } from "./tabs.js";

const tabs = createTabs({
  panel: document.getElementById("panel"),
  buttons: { sign: document.getElementById("tab-sign"), text: document.getElementById("tab-text") },
  createElement: (tag) => document.createElement(tag),
  mountSignToText,
  loadTextModule: () => import("./text2sign.js"),
  apiBase: "/api",
});
tabs.select("sign");
