// batch.html: every .mp4 of a picked folder, one after another, one json per video. Extraction: holistic_extract.js.
import { extract } from "./holistic_extract.js";

const element = (id) => document.getElementById(id);
const status = element("status");
const progress = element("progress");
const useFolders = typeof window.showDirectoryPicker === "function";
const STALL_MS = 60000;          // no new frame for this long: the video counts as failed
const STOP_AFTER = 5;            // failures in a row: the page itself is broken, reload and resume

let videos = [];                 // [{ name, file: () => Promise<File> }]
let videoFolder = null;
let outputFolder = null;
let running = false;

element("mode").textContent = useFolders
  ? "Output: the folder you pick (File System Access API)."
  : "This browser has no folder picker: output is normal downloads, and nothing can be skipped on a second run.";

const ready = () => {
  const ok = videos.length > 0 && (!useFolders || outputFolder) && !running;
  element("start").disabled = !ok;
  if (!running) {
    status.textContent = `videos: ${videos.length}` + (useFolders ? `, output folder: ${outputFolder ? outputFolder.name : "not picked"}` : "");
  }
};
const sortByName = (list) => list.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
const isVideo = (name) => name.toLowerCase().endsWith(".mp4");
const show = (error) => { if (error.name !== "AbortError") status.textContent = `STOPPED: ${error.message}`; };

element("pick-videos").addEventListener("click", async () => {
  if (!useFolders) return element("files").click();
  try {
    videoFolder = await window.showDirectoryPicker({ id: "videos", mode: "read" });
    const found = [];
    for await (const [name, handle] of videoFolder.entries()) {
      if (handle.kind === "file" && isVideo(name)) found.push({ name, file: () => handle.getFile() });
    }
    videos = sortByName(found);
    ready();
  } catch (error) { show(error); }
});

element("files").addEventListener("change", () => {
  videos = sortByName([...element("files").files].filter((f) => isVideo(f.name)).map((f) => ({ name: f.name, file: async () => f })));
  ready();
});

element("pick-output").hidden = !useFolders;
element("pick-output").addEventListener("click", async () => {
  try {
    const picked = await window.showDirectoryPicker({ id: "output", mode: "readwrite" });
    if (videoFolder && picked.isSameEntry && await picked.isSameEntry(videoFolder)) throw new Error("the output folder is the videos folder");
    outputFolder = picked;
    ready();
  } catch (error) { show(error); }
});

// an empty file is what an interrupted write leaves behind: it is written again
async function alreadyDone(name) {
  if (!useFolders) return false;
  try {
    return (await (await outputFolder.getFileHandle(name)).getFile()).size > 0;
  } catch (error) {
    if (error.name === "NotFoundError") return false;
    throw error;
  }
}

async function save(name, text) {
  if (useFolders) {
    const writable = await (await outputFolder.getFileHandle(name, { create: true })).createWritable();
    await writable.write(text);
    await writable.close();
    return;
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

async function one(entry, report) {
  const video = document.createElement("video");
  Object.assign(video, { muted: true, playsInline: true, preload: "auto", width: 480 });
  element("stage").replaceChildren(video);
  let timer;
  let restart;
  const stalled = new Promise((_, fail) => {
    restart = () => {
      clearTimeout(timer);
      timer = setTimeout(() => fail(new Error(`no progress for ${STALL_MS / 1000} s`)), STALL_MS);
    };
  });
  restart();
  try {
    return await Promise.race([
      extract(await entry.file(), video, { onStatus: (text) => { restart(); report(text); }, close: true }),
      stalled,
    ]);
  } finally {
    clearTimeout(timer);
    if (video.src) URL.revokeObjectURL(video.src);
    video.removeAttribute("src");
    video.load();
    video.remove();
  }
}

const clock = (ms) => new Date(ms).toISOString().slice(11, 19);

element("start").addEventListener("click", async () => {
  running = true;
  for (const id of ["start", "pick-videos", "pick-output"]) element(id).disabled = true;
  element("failures").replaceChildren();
  const began = Date.now();
  let done = 0;
  let written = 0;
  let skipped = 0;
  let failed = 0;
  let inARow = 0;
  const line = (name, detail) => {
    status.textContent = `${done}/${videos.length} done (written ${written}, skipped ${skipped}, failed ${failed})\n` +
      `current: ${name}  ${detail}\nelapsed: ${clock(Date.now() - began)}`;
  };
  for (const entry of videos) {
    const name = `${entry.name.replace(/\.[^.]*$/, "")}.json`;
    try {
      if (await alreadyDone(name)) {
        skipped += 1;
      } else {
        const data = await one(entry, (detail) => line(entry.name, detail));
        await save(name, JSON.stringify(data));
        written += 1;
        inARow = 0;
      }
    } catch (error) {
      failed += 1;
      inARow += 1;
      const item = document.createElement("li");
      item.textContent = `${entry.name}: ${error.message || error}`;
      element("failures").append(item);
      element("failed-title").textContent = `Failures: ${failed}`;
    }
    done += 1;
    progress.value = done / videos.length;
    line(entry.name, "");
    if (inARow >= STOP_AFTER) break;
  }
  const stopped = inARow >= STOP_AFTER ? `STOPPED after ${STOP_AFTER} failures in a row: reload the page and start again (finished videos are skipped)` : "FINISHED";
  status.textContent = `${stopped}\n${done}/${videos.length} done (written ${written}, skipped ${skipped}, failed ${failed})\nelapsed: ${clock(Date.now() - began)}`;
  running = false;
  for (const id of ["pick-videos", "pick-output"]) element(id).disabled = false;
  element("start").disabled = false;
});
