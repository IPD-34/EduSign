"""Kaggle-only preflight. Local tests mock probes; no checkpoints are loaded."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yaml
from core.extraction_process import subprocess_environment
from notebooks import kaggle_run as kr

# The child imports modules/tokenizer only. It never calls a model constructor.
TRAIN_PROBE = r'''
import contextlib,csv,importlib,io,json,os,sys,tempfile
from importlib import metadata
from pathlib import Path
p=json.load(sys.stdin)
sys.path.insert(0,p['repo'])
sys.path.insert(0,p['cfg']['kaggle_inputs']['unisign_dir'])
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
r={'python':sys.version.split()[0],'versions':{},'imports':{}}
for name in p['expected']['training']:
 try: r['versions'][name]=metadata.version(name)
 except metadata.PackageNotFoundError: r['versions'][name]='MISSING'
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
 try:
  import torch
  r['cuda_available']=bool(torch.cuda.is_available())
 except Exception as e: r['cuda_available']=False
 for name in ['eval.reporting','eval.run_eval','core.runtime','core.adapters','core.infer','train.train_lora','notebooks.kaggle_run','run_batch_unisign']:
  try:
   importlib.import_module(name)
   r['imports'][name]='PASS'
  except Exception as e: r['imports'][name]=type(e).__name__
 try:
  from transformers import T5Tokenizer
  tokenizer=T5Tokenizer.from_pretrained(str(Path(p['cfg']['kaggle_inputs']['unisign_dir'])/'pretrained_weight'/'mt5-base'),legacy=False,local_files_only=True)
  r['tokenizer_length']=len(tokenizer)
 except Exception as e: r['tokenizer_error']=type(e).__name__
 try:
  from core.training_imports import TrainingOnlyFinder
  r['guard_returns_none']=all(TrainingOnlyFinder().find_spec(n) is None for n in ['onnxruntime','cv2','rtmlib.sub'])
 except Exception: r['guard_returns_none']=False
 try:
  from notebooks import kaggle_run as kr
  cfg=dict(p['cfg'])
  work=Path(cfg['working_root'])
  work.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(prefix='preflight-',dir=work) as temp:
   cfg['cache_root']=str(Path(temp)/'cache')
   cfg['reference_temp_dir']=str(Path(temp)/'cache'/'references')
   cfg['references_path']=None
   kr.safe_layout(cfg['working_root'],cfg['cache_root'],cfg['output_root'],cfg['kaggle_input_root'])
   b=object.__new__(kr.RealBackend)
   b.cfg=cfg
   b.cache_root=Path(cfg['cache_root'])
   b.reference_temp=kr.reference_temp_dir(cfg,b.cache_root)
   b.output=Path(cfg['output_root'])
   b.inputs={k:str((Path(cfg['kaggle_input_root'])/v).resolve()) for k,v in cfg['kaggle_inputs'].items()}
   def references(ids):
    target=b.reference_temp/'references.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='',encoding='utf-8') as f:
     w=csv.writer(f)
     w.writerow(['clip_id','reference'])
     w.writerows((cid,'SYNTHETIC_PLACEHOLDER') for cid in ids)
    return str(target)
   b.ensure_references=references
   ids=b.prepare()
   if cfg['mode']=='eval':
    from eval.run_eval import validate_config
    validate_config(b.run_cfg)
   r['prepare']={'status':'PASS','n_clips':len(ids)}
 except Exception as e: r['prepare']={'status':'FAIL','reason':type(e).__name__}
print(json.dumps(r))
'''

GPU_COUNT_PROBE = r'''
import os,re,subprocess
try:
 visible=os.environ.get('CUDA_VISIBLE_DEVICES')
 devices=[]
 if visible is None: devices=[None]
 else:
  prefix='GPU-' if visible.startswith('GPU-') else 'MIG-' if visible.startswith('MIG-') else None
  for value in visible.split(','):
   if prefix:
    if not value.startswith(prefix): break
    devices.append(value)
   else:
    match=re.match(r'^[+-]?\d+',value.strip())
    if match is None or int(match.group())<0: break
    devices.append(str(int(match.group())))
 count=0
 seen=set()
 for device in devices:
  if device in seen:
   count=0
   break
  seen.add(device)
  command=['nvidia-smi']+(['-i',device] if device is not None else [])+['--query-gpu=name','--format=csv,noheader']
  result=subprocess.run(command,capture_output=True,text=True,check=False)
  rows=[row for row in result.stdout.splitlines() if row.strip()]
  if result.returncode or (device is not None and len(rows)!=1):
   raise RuntimeError('GPU visibility query failed')
  count+=len(rows)
 r['gpu_count']=count
except Exception as e: r['gpu_count_error']=type(e).__name__
'''

EXTRACTION_PROBE = r'''
import contextlib,io,json,sys
from importlib import metadata
p=json.load(sys.stdin)
r={'python':sys.version.split()[0],'versions':{}}
''' + GPU_COUNT_PROBE + r'''
for name in p['expected']['extraction']:
 try: r['versions'][name]=metadata.version(name)
 except metadata.PackageNotFoundError: r['versions'][name]='MISSING'
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
 try:
  import onnxruntime,cv2,rtmlib,remotezip,pandas
  session=onnxruntime.InferenceSession(p['cfg']['kaggle_inputs']['pose_model'],providers=['CUDAExecutionProvider','CPUExecutionProvider'])
  r['providers']=session.get_providers()
 except Exception as e: r['error']=type(e).__name__
print(json.dumps(r))
'''


def probe(interpreter, source, payload, *, runner=subprocess.run, env=None):
    result = runner([str(interpreter), '-B', '-c', source], input=json.dumps(payload),
                    env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f'subprocess exit {result.returncode}; output suppressed')
    return json.loads(result.stdout)


def run(config, *, runner=subprocess.run, disk_usage=shutil.disk_usage):
    checks = []
    def check(name, passed, reason):
        checks.append((name, bool(passed), reason))
        print(('PASS' if passed else 'FAIL') + f' {name}: {reason}')
    path = Path(config)
    raw = path.read_text()
    missing = sorted(n for n in set(re.findall(r'\$\{([^}]+)\}', raw)) if not os.environ.get(n))
    check('environment variables', not missing, 'all YAML variables set' if not missing else ', '.join(missing))
    if missing:
        return checks
    try:
        cfg = kr.load_config(path)
        expected = yaml.safe_load((REPO / 'experiments/kaggle_expected.yaml').read_text())
    except Exception as exc:
        check('configuration', False, type(exc).__name__)
        return checks
    if cfg.get('prebuilt_pose_dir'):
        directory = Path(cfg['prebuilt_pose_dir'])
        for name in ('files.sha256', 'ids.sha256'):
            exists = (directory / name).is_file()
            check('prebuilt ' + name, exists, 'exists' if exists else 'missing')
    inputs = {k: Path(cfg['kaggle_input_root']) / v for k,v in cfg['kaggle_inputs'].items()}
    cfg['kaggle_inputs'] = {k: str(v.resolve()) for k,v in inputs.items()}
    for name, value in inputs.items():
        check('input ' + name, value.exists(), 'exists' if value.exists() else 'missing configured path')
    sizes = {k: inputs[k] for k in ('checkpoint','det_model','pose_model')}
    sizes['mt5'] = inputs['unisign_dir'] / 'pretrained_weight/mt5-base/pytorch_model.bin'
    for name, value in sizes.items():
        actual = value.stat().st_size if value.is_file() else None
        check('size ' + name, actual == expected['sizes'][name], f"bytes={actual}, expected={expected['sizes'][name]}")
    payload = {'repo': str(REPO), 'cfg': cfg, 'expected': expected}
    train_venv = os.environ.get('EDUSIGN_TRAIN_VENV')
    check('training interpreter variable', bool(train_venv), 'set' if train_venv else 'EDUSIGN_TRAIN_VENV missing')
    if train_venv:
        try:
            report = probe(Path(train_venv) / 'bin/python', TRAIN_PROBE, payload, runner=runner)
            check('training Python', report.get('python') == expected['training_python'],
                  f"installed={report.get('python')}, expected={expected['training_python']}")
            for name, version in expected['training'].items():
                actual = report.get('versions', {}).get(name)
                check('training ' + name, actual == version, f'installed={actual}, expected={version}')
            check('torch CUDA', report.get('cuda_available') is True, str(report.get('cuda_available')))
            for name in ('eval.reporting','eval.run_eval','core.runtime','core.adapters','core.infer',
                         'train.train_lora','notebooks.kaggle_run','run_batch_unisign'):
                status = report.get('imports', {}).get(name, 'MISSING')
                check('import ' + name, status == 'PASS', status)
            check('tokenizer legacy=False', report.get('tokenizer_length') == expected['tokenizer_size'],
                  f"length={report.get('tokenizer_length')}, expected={expected['tokenizer_size']}; error={report.get('tokenizer_error', 'none')}")
            check('find_spec guard', report.get('guard_returns_none') is True, str(report.get('guard_returns_none')))
            preparation = report.get('prepare', {})
            check('prepare with temporary synthetic references', preparation.get('status') == 'PASS',
                  preparation.get('reason', 'n_clips=' + str(preparation.get('n_clips'))))
        except Exception as exc:
            check('training subprocess', False, type(exc).__name__)
    pose_python = os.environ.get('EDUSIGN_POSE_PYTHON')
    check('extraction interpreter variable', bool(pose_python), 'set' if pose_python else 'EDUSIGN_POSE_PYTHON missing')
    if pose_python:
        try:
            env = subprocess_environment(pose_python, runner=runner)
            report = probe(pose_python, EXTRACTION_PROBE, payload, runner=runner, env=env)
            requested = kr.extraction_gpu_count(cfg)
            visible = report.get('gpu_count')
            known = isinstance(visible, int) and not isinstance(visible, bool) and visible >= 0
            check('extraction GPU count', known and requested <= visible,
                  f"visible={visible if known else 'UNKNOWN'}, requested={requested}; "
                  f"error={report.get('gpu_count_error', 'none')}")
            check('extraction Python', report.get('python') == expected['extraction_python'],
                  f"installed={report.get('python')}, expected={expected['extraction_python']}")
            for name, version in expected['extraction'].items():
                actual = report.get('versions', {}).get(name)
                check('extraction ' + name, actual == version, f'installed={actual}, expected={version}')
            providers = report.get('providers', [])
            check('active pose CUDA provider', bool(providers) and providers[0] == 'CUDAExecutionProvider',
                  str(providers) + '; error=' + report.get('error', 'none'))
        except Exception as exc:
            check('extraction subprocess', False, type(exc).__name__)
    for name, folder in [('working root', cfg['working_root']), ('Kaggle working', '/kaggle/working')]:
        try:
            free = disk_usage(folder).free
            check('disk ' + name, True, f'free_bytes={free}')
        except OSError as exc:
            check('disk ' + name, False, type(exc).__name__)
    print(f"limit_seconds={cfg['limit_seconds']} reserve_seconds={cfg['reserve_seconds']}")
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    return any(not passed for _,passed,_ in run(args.config))


if __name__ == '__main__':
    raise SystemExit(main())
