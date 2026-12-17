// extract.html: one picked video, one download. The extraction is in holistic_extract.js.
import { extract } from "./holistic_extract.js";

const element = (id) => document.getElementById(id);
const input = element("file");
const video = element("video");
const status = element("status");
const progress = element("progress");

input.addEventListener("change", async () => {
  const file = input.files[0];
  if (!file) return;
  input.disabled = true;
  try {
    const data = await extract(file, video, {
      onStatus: (text) => { status.textContent = text; },
      onProgress: (fraction) => { progress.value = fraction; },
    });
    const name = `${file.name.replace(/\.[^.]*$/, "")}.json`;
    const link = element("download");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
    link.download = name;
    link.textContent = `download ${name}`;
    link.hidden = false;
    const seen = (from, to) => data.raw.filter((f) => f.slice(from, to).some(([x, y]) => x !== 0 || y !== 0)).length;
    status.textContent = `done: ${data.T} frames, ${data.width}x${data.height}, ${data.fps.toFixed(2)} fps\n` +
      `frames with pose ${seen(0, 33)}, right hand ${seen(33, 54)}, left hand ${seen(54, 75)}`;
  } catch (error) {
    status.textContent = `STOPPED: ${error.message}`;
  }
});
