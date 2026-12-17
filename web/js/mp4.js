// Frame count and frame times of a local MP4, read from its sample tables (no decoding).
// frameTimes(arrayBuffer) -> { count, starts, ends, fps }; times in seconds, presentation order, first frame at 0.

function boxes(view, from, to) {
  const found = [];
  let at = from;
  while (at + 8 <= to) {
    let size = view.getUint32(at);
    const type = String.fromCharCode(...new Uint8Array(view.buffer, view.byteOffset + at + 4, 4));
    let header = 8;
    if (size === 1) {
      size = Number(view.getBigUint64(at + 8));
      header = 16;
    } else if (size === 0) {
      size = to - at;
    }
    if (size < header || at + size > to) break;
    found.push({ type, start: at + header, end: at + size });
    at += size;
  }
  return found;
}

const child = (view, box, type) => boxes(view, box.start, box.end).find((b) => b.type === type);
const need = (box, name) => {
  if (!box) throw new Error(`not a readable MP4: no ${name} box`);
  return box;
};

export function frameTimes(buffer) {
  const view = new DataView(buffer);
  const moov = need(boxes(view, 0, view.byteLength).find((b) => b.type === "moov"), "moov");
  for (const trak of boxes(view, moov.start, moov.end).filter((b) => b.type === "trak")) {
    const mdia = need(child(view, trak, "mdia"), "mdia");
    const hdlr = need(child(view, mdia, "hdlr"), "hdlr");
    if (view.getUint32(hdlr.start + 8) !== 0x76696465) continue;          // "vide"
    const mdhd = need(child(view, mdia, "mdhd"), "mdhd");
    const timescale = view.getUint32(mdhd.start + (view.getUint8(mdhd.start) === 1 ? 20 : 12));
    const stbl = need(child(view, need(child(view, mdia, "minf"), "minf"), "stbl"), "stbl");
    const stsz = need(child(view, stbl, "stsz"), "stsz");
    const count = view.getUint32(stsz.start + 8);
    if (!count) throw new Error("no frames in the sample table (fragmented MP4 is not supported)");
    // run-length tables: (number of samples, value)
    const expand = (box, signed) => {
      const values = [];
      for (let e = 0; e < view.getUint32(box.start + 4); e++) {
        const n = view.getUint32(box.start + 8 + 8 * e);
        const at = box.start + 12 + 8 * e;
        const value = signed ? view.getInt32(at) : view.getUint32(at);
        for (let i = 0; i < n; i++) values.push(value);
      }
      return values;
    };
    const durations = expand(need(child(view, stbl, "stts"), "stts"), false);
    const ctts = child(view, stbl, "ctts");
    const offsets = ctts ? expand(ctts, true) : [];
    let decode = 0;
    const samples = [];
    for (let i = 0; i < count; i++) {
      samples.push({ pts: decode + (offsets[i] ?? 0), duration: durations[i] });
      decode += durations[i];
    }
    samples.sort((a, b) => a.pts - b.pts);
    const first = samples[0].pts;
    const starts = samples.map((s) => (s.pts - first) / timescale);
    const last = samples[count - 1];
    const ends = [...starts.slice(1), (last.pts - first + last.duration) / timescale];
    return { count, starts, ends, fps: count / ends[count - 1] };
  }
  throw new Error("no video track");
}
