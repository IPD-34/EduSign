// PLACEHOLDER FOR TESTS ONLY. This is NOT the text-to-sign tab (that is js/text2sign.js, provided separately, and it does not exist yet).
// It only shows that a module with the contract mountTextToSign(container, { apiBase }) -> { destroy() } is mounted and destroyed by js/tabs.js.
export const stats = { mounted: 0, destroyed: 0, lastApiBase: null };

export function mountTextToSign(container, options = {}) {
  stats.mounted += 1;
  stats.lastApiBase = options.apiBase;
  const box = container.ownerDocument.createElement("div");
  box.textContent = `(test stub) Text -> sign would use ${options.apiBase}`;
  container.append(box);
  return { destroy() { stats.destroyed += 1; box.remove(); } };
}
