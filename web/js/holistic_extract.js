// Frame by frame Holistic on one local video, for extract.html and batch.html. Options and layout as demo/extract_poses.py.
import { frameTimes } from "./mp4.js";
import { frameFromResults } from "./layout.js";

// Python: Holistic(static_image_mode=False, min_detection_confidence=0.5), everything else at its default.
// This package has no static_image_mode option; it always tracks across frames, as False does.
const OPTIONS = {
  selfieMode: false,              // the camera image is not flipped
  modelComplexity: 1,
  smoothLandmarks: true,
  enableSegmentation: false,
  smoothSegmentation: true,
  refineFaceLandmarks: false,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
};

const once = (target, name) => new Promise((done, fail) => {
  const timer = setTimeout(() => fail(new Error(`no "${name}" event within 20 s`)), 20000);
  target.addEventListener(name, () => { clearTimeout(timer); done(); }, { once: true });
  target.addEventListener("error", () => { clearTimeout(timer); fail(new Error("the browser cannot play this video")); }, { once: true });
});

// video: a <video> element of the page. onStatus(text) and onProgress(fraction) report on the way. close: free the
// Holistic instance at the end, for a page that goes on to another video.
export async function extract(file, video, { onStatus = () => {}, onProgress = () => {}, close = false } = {}) {
  const { count, starts, ends, fps } = frameTimes(await file.arrayBuffer());
  const loaded = once(video, "loadeddata");
  video.src = URL.createObjectURL(file);
  await loaded;

  onStatus("loading MediaPipe...");
  const holistic = new window.Holistic({ locateFile: (name) => `mediapipe/${name}` });
  holistic.setOptions(OPTIONS);
  let latest = null;
  holistic.onResults((results) => { latest = results; });
  await holistic.initialize();

  const raw = [];
  for (let i = 0; i < count; i++) {
    const seeked = once(video, "seeked");
    video.currentTime = (starts[i] + ends[i]) / 2;       // the middle of frame i
    await seeked;
    latest = null;
    await holistic.send({ image: video });
    if (!latest) throw new Error(`no result for frame ${i}`);
    raw.push(frameFromResults(latest));
    onProgress((i + 1) / count);
    onStatus(`frame ${i + 1} of ${count}`);
  }
  if (close) await holistic.close();
  return { T: count, fps, width: video.videoWidth, height: video.videoHeight, raw };
}
