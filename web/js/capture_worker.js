// Reads camera frames in a worker thread, so that MediaPipe on the main thread cannot block capture. The frames come from a camera
// track transferred here (path a, "init") or from the readable stream of a MediaStreamTrackProcessor made on the page and
// transferred here (path b, "init-readable"). For every camera frame
// of a recording: the same 4:3 centre crop as live_v2.py (centerCrop), an ImageBitmap copy, the VideoFrame closed at once, the
// bitmap transferred to the page in order. A recording ends at the 234th frame. Nothing is stored or sent anywhere.
import { CaptureGate, centerCrop } from "./live_logic.js";

const gate = new CaptureGate();
let id = 0;                       // the recording the page asked for; echoed in every message
let current = Promise.resolve();  // the frame being handled; a stop waits for it, so its bitmap comes before the "stopped" message

async function handle(frame) {
  try {
    const { send, full } = gate.onFrame();
    if (!send) return;
    const crop = centerCrop(frame.displayWidth, frame.displayHeight);
    const bitmap = await createImageBitmap(frame, crop.x, crop.y, crop.width, crop.height);
    self.postMessage({ type: "frame", id, bitmap }, [bitmap]);
    if (full) self.postMessage({ type: "full", id });
  } finally {
    frame.close();
  }
}

async function pump(reader) {
  self.postMessage({ type: "reading" });
  for (;;) {                       // frames are read all the time (and closed when no recording runs), so the camera never stalls
    const { value: frame, done } = await reader.read();
    if (done) break;
    current = handle(frame);
    await current;
  }
}

const failed = (error) => self.postMessage({
  type: "error", name: String(error && error.name || "Error"), message: String(error && error.message || error),
});

self.onmessage = async ({ data }) => {
  if (data.type === "init") {
    try {
      pump(new MediaStreamTrackProcessor({ track: data.track }).readable.getReader()).catch(failed);
    } catch (error) {
      failed(error);
    }
  } else if (data.type === "init-readable") {
    try {
      pump(data.readable.getReader()).catch(failed);
    } catch (error) {
      failed(error);
    }
  } else if (data.type === "start") {
    id = data.id;
    gate.start();
  } else if (data.type === "stop") {
    gate.stop();
    await current;
    self.postMessage({ type: "stopped", id });
  }
};

self.postMessage({ type: "ready", processor: typeof MediaStreamTrackProcessor });
