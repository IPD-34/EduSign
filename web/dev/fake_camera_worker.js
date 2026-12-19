// TEST ONLY, not used by any page: writes synthetic 640x480 frames (a moving circle) at a steady rate into the writable of a
// MediaStreamTrackGenerator, as a stand-in camera that is not slowed down by a busy main thread. Used from the browser console.
self.onmessage = async ({ data: { writable, fps, seconds } }) => {
  const writer = writable.getWriter();
  const canvas = new OffscreenCanvas(640, 480);
  const g = canvas.getContext("2d");
  const total = Math.round(fps * seconds);
  const began = performance.now();
  for (let n = 0; n < total; n++) {
    g.fillStyle = "#335";
    g.fillRect(0, 0, 640, 480);
    g.fillStyle = "#ccc";
    g.beginPath();
    g.arc(100 + ((n * 7) % 440), 240, 60, 0, 7);
    g.fill();
    const frame = new VideoFrame(canvas, { timestamp: Math.round((n * 1e6) / fps) });
    await writer.write(frame);
    frame.close();
    const wait = began + ((n + 1) * 1000) / fps - performance.now();
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
  self.postMessage({ produced: total, seconds: (performance.now() - began) / 1000 });
};
