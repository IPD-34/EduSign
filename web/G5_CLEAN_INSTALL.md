# G5: clean install of the web demo on a second Windows laptop

Goal: show that the demo runs on a laptop with nothing installed, CPU only, from the repository plus two private files. Everything below is PowerShell. Do the steps in
order; if a step does not give the result written under it, stop and read "If something fails" at the end.

## 0. Rules (read first; they apply to the whole G5 session)

- Files derived from the ASL Citizen dataset stay on the two laptops. This includes the ONNX model and the gloss list. They never go to a cloud drive, a chat, an email, a
  shared folder or a public link. The only transfer is the USB stick in step 3.
- No skeleton replay of dataset participants in front of an audience until the guide and the IPR cell have answered.
- Do not run the shipped extension or any hosted build of the app. Only the local server of step 5, started from this clone.
- When G5 is over, delete the private files from the second laptop (step 8).

## 1. One-time setup (internet needed only here)

Open PowerShell (not as administrator).

```powershell
winget install --id Git.Git -e --source winget
```

```powershell
winget install --id Google.Chrome -e --source winget
```

Node must be exactly 24.18.0. First check that winget offers it:

```powershell
winget show OpenJS.NodeJS --versions
```

If `24.18.0` is in the list, install it:

```powershell
winget install --id OpenJS.NodeJS --version 24.18.0 -e --source winget
```

If `24.18.0` is NOT in the list: stop. Do not install another version and do not install another major version. Copy the 24.x lines that the command printed and report them to the main laptop's owner.

Close PowerShell and open a new one (so that the new programs are on the PATH), then check:

```powershell
git --version
```

```powershell
node --version
```

`node --version` must print `v24.18.0`.

## 2. Get the code and the packages

```powershell
cd $HOME
git clone --branch krupa-asl-citizen-code --single-branch https://github.com/IPD-34/EduSign.git EduSign
cd $HOME\EduSign\web
npm ci
```

`npm ci` is the command the repository supports: `web\package-lock.json` is lock file version 3, and `npm ci` installs exactly the versions in it (`onnxruntime-web` 1.31.1 and
`@mediapipe/holistic` 0.5.1675471629) into `web\node_modules`. Do not use `npm install`.

Exclude the file of step 4 from git on this laptop (run from the repository root, once):

```powershell
cd $HOME\EduSign
Add-Content .git\info\exclude "web/selfcheck_expected.json"
cd $HOME\EduSign\web
```

Never commit `web\selfcheck_expected.json`, and never use `git add -A` or `git add .` on this laptop.

## 3. The private files (copy by USB from the main laptop; nothing else)

Only these two files, nothing else from the project, the data folder or the weights folder:

| file | bytes | SHA256 |
|---|---|---|
| `web\models\stgcn_v1.onnx` | 15179801 | `f3e961b0b2c9267ec2662efcf39a977718d768a5868e5dd95b18fc850cb0d6d0` |
| `web\models\gloss_list.txt` | 23337 | `ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6` |

On the MAIN laptop, with the USB stick plugged in:

```powershell
$usb = (Get-Volume | Where-Object DriveType -eq 'Removable' | Select-Object -First 1).DriveLetter + ':'
$usb
```

`$usb` must print one drive letter such as `E:`. If it prints only `:` there is no removable drive; if it is not the stick you meant, stop and use the drive letter shown by `Get-Volume` instead of the first line. Then:

```powershell
New-Item -ItemType Directory -Force "$usb\g5_private" | Out-Null
```

```powershell
Copy-Item 'D:\College\Projects - Resume\ASL-citizen-code\web\models\stgcn_v1.onnx' "$usb\g5_private\"
```

```powershell
Copy-Item 'D:\College\Projects - Resume\ASL-citizen-code\web\models\gloss_list.txt' "$usb\g5_private\"
```

On the SECOND laptop, with the stick plugged in:

```powershell
$usb = (Get-Volume | Where-Object DriveType -eq 'Removable' | Select-Object -First 1).DriveLetter + ':'
$usb
```

```powershell
cd $HOME\EduSign\web
New-Item -ItemType Directory -Force models | Out-Null
Copy-Item "$usb\g5_private\stgcn_v1.onnx" models\
Copy-Item "$usb\g5_private\gloss_list.txt" models\
```

Check the copies (each command must print `True`):

```powershell
(Get-FileHash -Algorithm SHA256 models\stgcn_v1.onnx).Hash -ieq 'f3e961b0b2c9267ec2662efcf39a977718d768a5868e5dd95b18fc850cb0d6d0'
```

```powershell
(Get-FileHash -Algorithm SHA256 models\gloss_list.txt).Hash -ieq 'ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6'
```

## 4. The self-check

Give the self-check the two expected hashes through the local file (it is excluded from git in step 2):

```powershell
Set-Content -Encoding ascii selfcheck_expected.json '{"model_sha256": "f3e961b0b2c9267ec2662efcf39a977718d768a5868e5dd95b18fc850cb0d6d0", "gloss_sha256": "ba5f46a586b16d23ee74f344a011135b7185f1257ae8d00d756bf8fb685ae1f6"}'
```

Run it:

```powershell
node selfcheck.mjs
```

It makes no network request and writes nothing. It starts the demo's own server on a free port, asks it for the app page and the model, and stops it again. Every line starts with PASS, WARN or FAIL. The last lines are
`SELFCHECK: <n> PASS, <n> WARN, <n> FAIL` and what to do next. Continue only with 0 FAIL. A WARN (a Node 24 version other than 24.18.0) does not stop the demo but goes into the G5 record.
Without the file, pass the hashes as `node selfcheck.mjs --model-sha256 <64 hex characters> --gloss-sha256 <64 hex characters>`.

## 5. Start the demo

```powershell
node serve.mjs
```

It prints `listening on port 8137` (add a port number after `serve.mjs` if 8137 is taken). Leave this window open. Open Chrome and go to:

```
http://127.0.0.1:8137/app.html
```

What you should see: the title "Sign language app" with two tabs, "Sign -> text" (selected) and "Text -> sign", and the status line "Press Start camera". Click "Start camera" and allow the camera for 127.0.0.1 when Chrome asks. The status goes through "Loading the model...", "Loading hand tracking..." and "Warming up the camera...". When it says
"Ready: press Record or SPACE", press "Record" (or SPACE), sign, and press "Stop" (or SPACE). The answer appears as a list of the five best words, and a line under it ends with "stop to answer <seconds> s". The "Text -> sign" tab shows
"Text -> sign is not available: its module js/text2sign.js could not be loaded." as long as that module is not part of the clone; that is not a failure of the sign-to-text demo.
The camera picture is never stored or sent anywhere; tick "skeleton only (hide the camera picture)" if faces must not be visible on the screen.

Stop the server with Ctrl+C in its window.

## 6. How to confirm it runs on the CPU only

- The self-check line `CPU backend: js/model.js configures executionProviders [wasm] ...` is read from the code of this clone: the model runs with ONNX Runtime Web's WebAssembly backend, which is the CPU.
- No GPU driver, CUDA or GPU program is installed in step 1; the demo needs none. To record what the laptop has: `Get-CimInstance Win32_VideoController | Select-Object Name`.
- While you record and wait for the answer, Task Manager (Performance tab) shows the CPU busy. This is an observation to note, not a measurement.

## 7. What to record for G5 (aggregate only)

- Setup time: minutes from the first `winget` command of step 1 to a `SELFCHECK` line with 0 FAIL (use a clock).
- Chrome version: the first line of `chrome://version` (for example `Google Chrome 1xx.x.xxxx.xx`).
- Time to first result: from pressing "Stop" on the first recording to the answer, as printed in "stop to answer <seconds> s".
- The `SELFCHECK` output of step 4 as text (PASS/WARN/FAIL per line). It holds no names and no participant data.
- Not recorded: screenshots or video of faces, and any participant clip or skeleton of a dataset participant.

## 8. After G5: delete the private files

```powershell
Remove-Item -Recurse -Force $HOME\EduSign\web\models
Remove-Item -Force $HOME\EduSign\web\selfcheck_expected.json
```

Plug in the stick and remove its copy too (the same `$usb` line as in step 3 first):

```powershell
Remove-Item -Recurse -Force "$usb\g5_private"
```

## If something fails

Only the checks that `node selfcheck.mjs` really makes are listed.

| the line says | what it means | what to do |
|---|---|---|
| `FAIL node version: v… the major version must be 24` | wrong Node major version | step 1: install exactly 24.18.0 with winget; do not use another major version |
| `WARN node version: v24.x…` | Node 24, but not 24.18.0 | works, but put it in the G5 record; or reinstall 24.18.0 |
| `FAIL packages: … is not installed (run npm ci in web\)` | `node_modules` is missing | `cd $HOME\EduSign\web`, then `npm ci` |
| `FAIL packages: … is installed, the lock file pins …` | other package versions than the lock file | `npm ci` again (not `npm install`) |
| `FAIL packages: package-lock.json is missing` | the clone is incomplete | clone again as in step 2 |
| `FAIL model file: models/stgcn_v1.onnx is missing` | the private file was not copied | step 3 on the second laptop |
| `FAIL model file: … is not the expected …` | a different or damaged file | copy it again from the main laptop; check the hash with the commands of step 3 |
| `FAIL model file: … no expected hash is given …` | no `selfcheck_expected.json` and no flag | step 4: create the file, or pass `--model-sha256` |
| `FAIL gloss list: …` | the same three causes for `models/gloss_list.txt` | same fixes, with `--gloss-sha256` |
| `FAIL server: serve.mjs did not start …` | the server printed an error or did not answer in 30 seconds | read the output the line shows; close other programs and run it again; a security program may be blocking node |
| `FAIL app page: GET /app.html answered …` | the clone does not have the page | clone again as in step 2 |
| `FAIL headers: … is missing` | the server's security headers are not there | do not use the demo; report it (it means `serve.mjs` is not the one of the repository) |
| `FAIL model served: … differ` or `answered 404` | the server does not serve the model file | repeat step 3; make sure the file is in `web\models\` |
| `FAIL no outside address: …` | a page file mentions an address that is not 127.0.0.1 | do not use the demo; report the file name the line shows |
| `FAIL CPU backend: …` | `js/model.js` does not configure only the WebAssembly backend | do not use the demo; report it |
