"""Local dictionary player for stored pose landmarks."""

import argparse
import csv
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import mediapipe as mp
import numpy as np

from lookup import load_index, text_to_sign


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign dictionary</title><style>
body{font:16px system-ui,sans-serif;background:#f4f6fa;color:#182333;margin:2rem auto;padding:0 1rem;max-width:850px}
button,input{font:inherit;padding:.55rem;margin:.2rem}button{cursor:pointer}canvas{background:white;border:1px solid #cad3df;max-width:100%;height:auto}
.controls{margin:.7rem 0}#suggestions button{background:none;border:0;color:#174ea6;text-decoration:underline}
</style></head><body><h1>Sign dictionary</h1><p>Reference sign retrieved from a dictionary; not generated.</p>
<form id="search"><label for="word">Word</label> <input id="word" autocomplete="off"><button>Search</button></form>
<p id="message" role="status"></p><div id="suggestions"></div><h2 id="title"></h2>
<canvas id="canvas" height="480" width="480"></canvas><p id="counter"></p>
<div class="controls"><button id="play" type="button">Pause</button><button id="half" type="button">0.5x</button><button id="normal" type="button">1x</button>
<label><input id="loop" type="checkbox" checked> Loop</label><label><input id="mirror" type="checkbox"> Mirror</label></div>
<button id="review-all" type="button">Review all</button><div id="review" hidden><p id="review-count"></p><button id="right" type="button">Looks right</button><button id="wrong" type="button">Looks wrong</button><button id="unsure" type="button">Unsure</button><button id="back" type="button">Back</button><button id="skip" type="button">Skip</button></div>
<script>
const $=id=>document.getElementById(id), canvas=$('canvas'),ctx=canvas.getContext('2d');
let data=null,frame=0,playing=true,speed=1,last=null,acc=0;
function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);if(!data)return;
const flip=$('mirror').checked,v=data.view,next=frame+1<data.n_frames?frame+1:($('loop').checked?0:frame),alpha=playing?acc:0;
function interpolate(block){let a=data[block][frame],b=data[block][next];if(!a)return null;if(!b)return a;return a.map((p,i)=>p&&b[i]?[p[0]*(1-alpha)+b[i][0]*alpha,p[1]*(1-alpha)+b[i][1]*alpha]:p)}
function pt(p){let x=(p[0]-v.minx)/(v.maxx-v.minx);return [(flip?1-x:x)*canvas.width,(p[1]-v.miny)/(v.maxy-v.miny)*canvas.height]}
ctx.lineCap='round';ctx.lineJoin='round';const width=canvas.height*.006;
function segment(a,b,color,w=width){if(!a||!b)return;let x=pt(a),y=pt(b);ctx.strokeStyle=color;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(...x);ctx.lineTo(...y);ctx.stroke()}
function lines(block,edges,color){if(!block)return;for(const [a,b] of edges)segment(block[a],block[b],color)}
let face=data.face_center[frame],nextFace=data.face_center[next];if(face&&nextFace)face=[face[0]*(1-alpha)+nextFace[0]*alpha,face[1]*(1-alpha)+nextFace[1]*alpha];
const pose=interpolate('pose'),right=interpolate('right'),left=interpolate('left'),ink='#334155';
if(face&&data.face_radius!==null){let p=pt(face);ctx.strokeStyle=ink;ctx.lineWidth=width;ctx.beginPath();ctx.arc(p[0],p[1],data.face_radius*canvas.height/(v.maxy-v.miny),0,Math.PI*2);ctx.stroke()}
if(pose){let s=pose[11],t=pose[12];segment(s,t,ink);if(s&&t){let bottom=face&&data.face_radius!==null?[face[0],face[1]+data.face_radius]:null,mid=[(s[0]+t[0])/2,(s[1]+t[1])/2];if(bottom&&bottom[1]<mid[1])segment(bottom,mid,ink);
let shoulder=Math.hypot(s[0]-t[0],s[1]-t[1]);function end(a,h){if(!h)return null;let dx=h[0]-a[0],dy=h[1]-a[1],dist=Math.hypot(dx,dy);if(!dist)return a;let k=Math.min(1,1.3*shoulder/dist);return [a[0]+dx*k,a[1]+dy*k]};let a=end(s,pose[23]),b=end(t,pose[24]);segment(s,a,ink);segment(t,b,ink);segment(a,b,ink)}
for(const [a,b] of [[11,13],[13,15],[12,14],[14,16]])segment(pose[a],pose[b],ink)}
function hand(block,color){if(!block)return;for(const [a,b] of data.hand_connections){let palm=(a===0&&[5,17].includes(b))||([5,9,13,17].includes(a)&&[5,9,13,17].includes(b));segment(block[a],block[b],color,palm?width*1.4:width)}ctx.fillStyle=color;for(const p of block){if(!p)continue;let q=pt(p);ctx.beginPath();ctx.arc(q[0],q[1],width*.65,0,Math.PI*2);ctx.fill()}}
hand(right,'#d14b48');hand(left,'#266cb8');$('counter').textContent=`Frame ${frame+1} / ${data.n_frames}`;}
async function search(word){$('message').textContent='';$('suggestions').replaceChildren();$('title').textContent='';data=null;frame=0;ctx.clearRect(0,0,canvas.width,canvas.height);$('counter').textContent='';
try{const response=await fetch('/api/sign?word='+encodeURIComponent(word));const result=await response.json();$('message').textContent=result.message;
if(result.status!=='ok'){if(result.status==='not_available'&&result.suggestions.length){let label=document.createElement('span');label.textContent='did you mean: ';$('suggestions').append(label);for(const s of result.suggestions){let word=s.replace(/^did you mean\s+/,'');let b=document.createElement('button');b.type='button';b.textContent=word;b.onclick=()=>{$('word').value=word;search(word)};$('suggestions').append(b)}}return}
data=result;let dpr=window.devicePixelRatio||1;canvas.style.width=`${480*data.aspect}px`;canvas.height=Math.round(480*dpr);canvas.width=Math.max(1,Math.round(480*data.aspect*dpr));$('title').textContent=word;playing=true;$('play').textContent='Pause';last=null;acc=0;draw();}catch(e){$('message').textContent='Unable to load the sign.'}}
$('search').onsubmit=e=>{e.preventDefault();search($('word').value)};$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';last=null};$('half').onclick=()=>speed=.5;$('normal').onclick=()=>speed=1;$('mirror').onchange=draw;
let reviewWords=[],reviewIndex=0;
function showReview(){if(reviewIndex>=reviewWords.length){$('review-count').textContent='Review complete';return}let word=reviewWords[reviewIndex];$('review-count').textContent=`${reviewIndex+1} / ${reviewWords.length}`;$('word').value=word;$('loop').checked=true;search(word)}
$('review-all').onclick=async()=>{try{let response=await fetch('/api/review-status');let state=await response.json();reviewWords=state.words;reviewIndex=state.next;$('review').hidden=false;showReview()}catch(e){$('message').textContent='Unable to start review.'}};
for(const verdict of ['right','wrong','unsure'])$(verdict).onclick=async()=>{if(reviewIndex>=reviewWords.length)return;try{let response=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({word:reviewWords[reviewIndex],verdict})});if(!response.ok)throw Error();reviewIndex++;showReview()}catch(e){$('message').textContent='Unable to save review.'}};
$('back').onclick=()=>{reviewIndex=Math.max(0,reviewIndex-1);showReview()};$('skip').onclick=()=>{reviewIndex=Math.min(reviewWords.length,reviewIndex+1);showReview()};
function tick(t){if(data&&playing){if(last!==null)acc+=(t-last)*data.fps*speed/1000;while(acc>=1){acc--;if(frame+1<data.n_frames)frame++;else if($('loop').checked)frame=0;else{playing=false;$('play').textContent='Play';break}}draw()}last=t;requestAnimationFrame(tick)}requestAnimationFrame(tick);
</script></body></html>'''


FACE_OVAL = sorted({point for edge in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for point in edge})


def _blocks(points, present=None):
    valid = np.any(points != 0, axis=2)
    block_present = np.any(valid, axis=1) if present is None else present
    smoothed = points.copy()
    if len(points) > 2:
        mask = valid[:-2] & valid[1:-1] & valid[2:]
        mask &= (block_present[:-2] & block_present[1:-1] & block_present[2:])[:, None]
        means = (points[:-2] + points[1:-1] + points[2:]) / 3
        smoothed[1:-1][mask] = means[mask]
    result = []
    for i, frame in enumerate(smoothed):
        result.append([point.tolist() if valid[i, j] else None for j, point in enumerate(frame)]
                      if block_present[i] else None)
    return result


def _view(blocks, aspect, centers, radius):
    points = []
    for frames, limit in blocks:
        for frame in frames:
            if frame is not None:
                points.extend(point for point in frame[:limit] if point is not None)
    if radius is not None:
        for center in centers:
            if center is not None:
                points.extend(([center[0] - radius, center[1] - radius],
                               [center[0] + radius, center[1] + radius]))
    if not points:
        raise ValueError("No drawn landmarks available")
    coords = np.asarray(points)
    minimum = coords.min(axis=0)
    maximum = coords.max(axis=0)
    span = np.maximum(maximum - minimum, 1e-6) * 1.16
    if span[0] / span[1] < aspect:
        span[0] = span[1] * aspect
    else:
        span[1] = span[0] / aspect
    center = (minimum + maximum) / 2
    return {"minx": float(center[0] - span[0] / 2), "miny": float(center[1] - span[1] / 2),
            "maxx": float(center[0] + span[0] / 2), "maxy": float(center[1] + span[1] / 2)}


def get_sign_payload(word, index):
    result = text_to_sign(word, index)
    if result["status"] != "ok":
        return {key: result[key] for key in ("status", "message", "suggestions")}
    pose = np.load(result["landmark_path"], allow_pickle=False)
    if pose.ndim != 3 or pose.shape[1:] != (543, 2) or not len(pose):
        raise ValueError(f"Invalid landmark shape: {pose.shape}")
    capture = cv2.VideoCapture(result["clip_path"])
    try:
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("Video metadata is unavailable")
    poses = _blocks(pose[:, :33])
    right = _blocks(pose[:, 33:54])
    left = _blocks(pose[:, 54:75])
    present = np.any(pose[:, 75:543] != 0, axis=(1, 2))
    oval = pose[:, np.array(FACE_OVAL) + 75]
    minimum = oval.min(axis=1)
    maximum = oval.max(axis=1)
    centers = (minimum + maximum) / 2
    if len(centers) > 2:
        mask = present[:-2] & present[1:-1] & present[2:]
        centers[1:-1][mask] = ((centers[:-2] + centers[1:-1] + centers[2:]) / 3)[mask]
    face_center = [center.tolist() if present[i] else None for i, center in enumerate(centers)]
    radii = ((maximum - minimum).sum(axis=1) / 4)[present]
    face_radius = float(np.median(radii)) if len(radii) else None
    aspect = width / height
    return {**result, "n_frames": len(pose), "aspect": aspect, "fps": fps,
            "pose": poses, "right": right, "left": left, "face_center": face_center, "face_radius": face_radius,
            "view": _view(((poses, 23), (right, 21), (left, 21)), aspect, face_center, face_radius),
            "pose_connections": sorted(mp.solutions.pose.POSE_CONNECTIONS),
            "hand_connections": sorted(mp.solutions.hands.HAND_CONNECTIONS)}


def make_server(index, port=8000, review_log=None):
    review_log = Path(review_log) if review_log is not None else Path(__file__).resolve().parent / "data" / "review_log.csv"
    review_lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                body = PAGE.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif url.path == "/api/review-status":
                with review_lock:
                    reviewed = set()
                    if review_log.is_file():
                        with review_log.open(newline="", encoding="utf-8") as source:
                            reviewed = {row["word"] for row in csv.DictReader(source) if row.get("verdict") in {"right", "wrong", "unsure"}}
                    words = sorted(index)
                    next_word = next((i for i, word in enumerate(words) if word not in reviewed), len(words))
                body = json.dumps({"words": words, "next": next_word}).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            elif url.path == "/api/sign":
                try:
                    word = parse_qs(url.query, keep_blank_values=True).get("word", [""])[0]
                    body = json.dumps(get_sign_payload(word, index), allow_nan=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                except (OSError, ValueError) as error:
                    body = json.dumps({"status": "error", "message": str(error), "suggestions": []}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if urlsplit(self.path).path != "/api/review":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4096:
                    raise ValueError("Invalid body length")
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict) or set(value) != {"word", "verdict"} or not isinstance(value["word"], str) or value["word"] not in index or value["verdict"] not in ("right", "wrong", "unsure"):
                    raise ValueError("Invalid review")
            except (ValueError, UnicodeDecodeError, TypeError):
                self.send_error(400)
                return
            with review_lock:
                exists = review_log.exists() and review_log.stat().st_size > 0
                with review_log.open("a", newline="", encoding="utf-8") as output:
                    writer = csv.writer(output)
                    if not exists:
                        writer.writerow(("word", "verdict", "timestamp"))
                    writer.writerow((value["word"], value["verdict"], datetime.now(timezone.utc).isoformat()))
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(index_csv, port=8000, review_log=None):
    server = make_server(load_index(index_csv), port, review_log)
    print(f"Listening on 127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parent / "data" / "sign_index.csv")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--review-log", type=Path, default=Path(__file__).resolve().parent / "data" / "review_log.csv")
    args = parser.parse_args()
    serve(args.index, args.port, args.review_log)
