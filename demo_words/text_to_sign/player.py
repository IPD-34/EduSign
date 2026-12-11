"""Local dictionary player for stored pose landmarks."""

import argparse
import json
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
<script>
const $=id=>document.getElementById(id), canvas=$('canvas'),ctx=canvas.getContext('2d');
let data=null,frame=0,playing=true,speed=1,last=null,acc=0;
function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);if(!data)return;
const flip=$('mirror').checked;
function pt(p){return [(flip?1-p[0]:p[0])*canvas.width,p[1]*canvas.height]}
function lines(block,edges,color){if(!block)return;ctx.strokeStyle=color;ctx.lineWidth=3;for(const [a,b] of edges){if(!block[a]||!block[b])continue;let x=pt(block[a]),y=pt(block[b]);ctx.beginPath();ctx.moveTo(...x);ctx.lineTo(...y);ctx.stroke()}}
let pose=data.pose[frame];lines(pose,data.pose_connections,'#334155');if(pose){ctx.fillStyle='#334155';for(let i=0;i<=10;i++){if(!pose[i])continue;let p=pt(pose[i]);ctx.beginPath();ctx.arc(p[0],p[1],3,0,Math.PI*2);ctx.fill()}}
lines(data.right[frame],data.hand_connections,'#d14b48');lines(data.left[frame],data.hand_connections,'#266cb8');$('counter').textContent=`Frame ${frame+1} / ${data.n_frames}`;}
async function search(word){$('message').textContent='';$('suggestions').replaceChildren();$('title').textContent='';data=null;frame=0;ctx.clearRect(0,0,canvas.width,canvas.height);$('counter').textContent='';
try{const response=await fetch('/api/sign?word='+encodeURIComponent(word));const result=await response.json();$('message').textContent=result.message;
if(result.status!=='ok'){if(result.status==='not_available'&&result.suggestions.length){let label=document.createElement('span');label.textContent='did you mean: ';$('suggestions').append(label);for(const s of result.suggestions){let word=s.replace(/^did you mean\s+/,'');let b=document.createElement('button');b.type='button';b.textContent=word;b.onclick=()=>{$('word').value=word;search(word)};$('suggestions').append(b)}}return}
data=result;canvas.height=480;canvas.width=Math.max(1,Math.round(480*data.aspect));$('title').textContent=word;playing=true;$('play').textContent='Pause';last=null;acc=0;draw();}catch(e){$('message').textContent='Unable to load the sign.'}}
$('search').onsubmit=e=>{e.preventDefault();search($('word').value)};$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';last=null};$('half').onclick=()=>speed=.5;$('normal').onclick=()=>speed=1;$('mirror').onchange=draw;
function tick(t){if(data&&playing){if(last!==null)acc+=(t-last)*data.fps*speed/1000;while(acc>=1){acc--;if(frame+1<data.n_frames)frame++;else if($('loop').checked)frame=0;else{playing=false;$('play').textContent='Play';break}}draw()}last=t;requestAnimationFrame(tick)}requestAnimationFrame(tick);
</script></body></html>'''


def _block(frame, start, end):
    points = frame[start:end]
    if not np.any(points):
        return None
    return [None if not np.any(point) else [float(point[0]), float(point[1])] for point in points]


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
    return {**result, "n_frames": len(pose), "aspect": width / height, "fps": fps,
            "pose": [_block(frame, 0, 33) for frame in pose],
            "right": [_block(frame, 33, 54) for frame in pose],
            "left": [_block(frame, 54, 75) for frame in pose],
            "pose_connections": sorted(mp.solutions.pose.POSE_CONNECTIONS),
            "hand_connections": sorted(mp.solutions.hands.HAND_CONNECTIONS)}


def make_server(index, port=8000):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                body = PAGE.encode("utf-8")
                content_type = "text/html; charset=utf-8"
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
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(index_csv, port=8000):
    server = make_server(load_index(index_csv), port)
    print(f"Listening on 127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=Path(__file__).resolve().parent / "data" / "sign_index.csv")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(args.index, args.port)
