"""Real CPU fake children; metadata JSON stands in for poses, never pickle data."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from core.session import Session, SessionStop
from notebooks import kaggle_run as kr
from scripts import kaggle_preflight as pf


FAKE = r'''
import csv,json,os,subprocess,sys,time
from pathlib import Path
if sys.argv[1]=='-c':
 if 'site.getsitepackages()' in sys.argv[2]:
  print(json.dumps([os.environ['FAKE_SITE']]))
 else:
  payload=json.load(sys.stdin)
  expected=payload['expected']
  r={'python':expected['extraction_python'],'versions':expected['extraction'],
     'providers':['CUDAExecutionProvider','CPUExecutionProvider']}
  def smi(command,**kwargs):
   assert command[0]=='nvidia-smi'
   count=int(os.environ.get('FAKE_GPUS','2'))
   if '-i' in command:
    device=command[command.index('-i')+1]
    ok=device.isdigit() and int(device)<count
    return subprocess.CompletedProcess(command,0 if ok else 1,stdout='T4\n' if ok else '',stderr='')
   return subprocess.CompletedProcess(command,0,stdout='T4\n'*count,stderr='')
  subprocess.run=smi
  exec(os.environ['FAKE_GPU_PROBE'],{'r':r})
  print(json.dumps(r))
 raise SystemExit(0)
args=sys.argv[2:]
def arg(name): return args[args.index(name)+1]
i,n=map(int,arg('--shard').split('/')) if '--shard' in args else (0,1)
out=Path(arg('--out'))
out.mkdir(parents=True,exist_ok=True)
started=Path(os.environ['FAKE_LOG'])/('start_'+str(i)+'.json')
started.write_text(json.dumps({'args':args,'cuda':os.environ.get('CUDA_VISIBLE_DEVICES'),
                              'ld':os.environ.get('LD_LIBRARY_PATH'),'pid':os.getpid()}))
limit=time.monotonic()+10
while n>1 and len(list(started.parent.glob('start_*.json')))<n:
 if time.monotonic()>limit: raise SystemExit(11)
 time.sleep(0.01)
mode=os.environ.get('FAKE_MODE','success')
if mode=='fail' and i==0: raise SystemExit(7)
if mode=='fail':
 while True: time.sleep(0.1)
with open(arg('--manifest'),newline='') as f:
 ids=sorted(row['clip_id'] for row in csv.DictReader(f))[i::n]
if not ids: raise SystemExit(0)  # P1's empty-shard path has no model/timing report.
clips=[]
for cid in ids:
 if mode=='stop' and clips: break
 start=time.monotonic()
 if mode!='missing': (out/(cid+'.json')).write_text(json.dumps({'clip_id':cid,'process':i}))
 clips.append({'clip_id':cid,'seconds':time.monotonic()-start})
provider='CPUExecutionProvider' if mode=='cpu' else 'CUDAExecutionProvider'
Path(arg('--timing-json')).write_text(json.dumps({'providers':{'pose':[provider],'detector':[provider]},
                                                'clips':clips,'stopped':mode=='stop'}))
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / 'fake_extractor.py'
    script.write_text(FAKE)
    interpreter = tmp_path / 'env/bin/python'
    site = tmp_path / 'env/lib/python3.10/site-packages'
    (site / 'nvidia/cudnn/lib').mkdir(parents=True)
    logs = tmp_path / 'logs'
    logs.mkdir()
    monkeypatch.setenv('FAKE_SITE', str(site))
    monkeypatch.setenv('FAKE_LOG', str(logs))
    monkeypatch.setenv('FAKE_GPU_PROBE', pf.GPU_COUNT_PROBE)
    monkeypatch.setenv('LD_LIBRARY_PATH', 'INHERITED_LIBS')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    original_popen = subprocess.Popen
    children = []
    def launch(command, **kwargs):
        if str(command[0]) == str(interpreter):
            original_command = list(command)
            arguments = list(command[1:])
            if arguments[:1] == ['-B']:
                arguments = arguments[1:]
            command = [sys.executable, '-B', str(script), *arguments]
            process = original_popen(command, **kwargs)
            if '--manifest' in original_command:
                children.append(process)
            return process
        return original_popen(command, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    # Keep the real hash-receipt logic, using JSON metadata instead of pose files.
    class MetadataCache(kr.Cache):
        def path(self, kind, cid):
            path = super().path(kind, cid)
            return path.with_suffix('.json') if kind == 'pose' else path
    backend = object.__new__(kr.RealBackend)
    backend.cfg = {'extractor_python': str(interpreter)}
    backend.cache_root = tmp_path / 'cache'
    backend.cache = MetadataCache(backend.cache_root, 'fixture')
    backend.inputs = {'det_model': 'configured-detector', 'pose_model': 'configured-pose'}
    backend.child_env = None
    original_extract = kr.extract_subprocess
    def extract(*args, **kwargs):
        kwargs['exists'] = lambda p: p.with_suffix('.json').is_file()
        return original_extract(*args, **kwargs)
    monkeypatch.setattr(kr, 'extract_subprocess', extract)
    return backend, logs, site, children


def session():
    return Session(60, 5)


@pytest.mark.parametrize('explicit', [False, True])
def test_one_gpu_preserves_original_launch(fake, explicit):
    backend, logs, site, children = fake
    if explicit:
        backend.cfg['extraction_gpus'] = 1
    timing = session()
    backend.extract_many(['c2', 'c1'], timing)
    launch = json.loads((logs / 'start_0.json').read_text())
    assert len(children) == 1 and '--shard' not in launch['args']
    assert launch['cuda'] == '1'
    assert launch['ld'] == str(site / 'nvidia/cudnn/lib') + os.pathsep + 'INHERITED_LIBS'
    assert all(backend.cache.complete('pose', cid) for cid in ('c1', 'c2'))
    assert not (backend.cache_root / 'extraction.lock').exists()
    assert [e['kind'] for e in timing.events] == ['extraction', 'extraction', 'extraction_batch']
    assert timing.events[-1]['processes'] == [{'process': 0, 'n_clips': 2}]


def test_two_shards_run_concurrently_and_verify_all_clips(fake):
    backend, logs, site, children = fake
    backend.cfg['extraction_gpus'] = 2
    timing = session()
    backend.extract_many(['c3', 'c1', 'c2', 'c0'], timing)
    assert len(children) == 2 and all(p.returncode == 0 for p in children)
    for i in range(2):
        launch = json.loads((logs / f'start_{i}.json').read_text())
        assert launch['cuda'] == str(i)
        assert launch['args'][launch['args'].index('--shard') + 1] == f'{i}/2'
        assert launch['ld'].startswith(str(site / 'nvidia/cudnn/lib') + os.pathsep)
    assert all(backend.cache.complete('pose', f'c{i}') for i in range(4))
    assert [e['kind'] for e in timing.events] == ['extraction_batch']
    batch = timing.events[0]
    assert batch['extraction_gpus'] == 2 and batch['complete'] and batch['seconds'] >= 0
    assert batch['processes'] == [{'process': 0, 'n_clips': 2}, {'process': 1, 'n_clips': 2}]
    assert not (backend.cache_root / 'extraction.lock').exists()
    assert not list(backend.cache_root.rglob('*.pkl'))


def test_failed_shard_terminates_the_other_and_removes_lock(fake, monkeypatch):
    backend, _, _, children = fake
    backend.cfg['extraction_gpus'] = 2
    monkeypatch.setenv('FAKE_MODE', 'fail')
    with pytest.raises(RuntimeError, match='shard 0/2 failed.*exit 7'):
        backend.extract_many(['c0', 'c1'], session())
    assert len(children) == 2 and all(p.poll() is not None for p in children)
    assert children[1].returncode != 0
    assert not (backend.cache_root / 'extraction.lock').exists()


@pytest.mark.parametrize('mode', ['missing', 'cpu'])
def test_existing_file_and_cuda_guards_still_fail(fake, monkeypatch, mode):
    backend, _, _, children = fake
    backend.cfg['extraction_gpus'] = 2
    monkeypatch.setenv('FAKE_MODE', mode)
    with pytest.raises(RuntimeError, match='final pose file missing|CPU-only'):
        backend.extract_many(['c0', 'c1'], session())
    assert all(p.poll() is not None for p in children)
    assert not (backend.cache_root / 'extraction.lock').exists()


def test_incomplete_hash_cache_after_success_raises(fake, monkeypatch):
    backend, _, _, _ = fake
    backend.cfg['extraction_gpus'] = 2
    monkeypatch.setattr(backend.cache, 'complete', lambda kind, cid: False)
    with pytest.raises(RuntimeError, match='cache incomplete'):
        backend.extract_many(['c0', 'c1'], session())
    assert not (backend.cache_root / 'extraction.lock').exists()


def test_existing_lock_refuses_without_launch_or_removal(fake):
    backend, _, _, children = fake
    backend.cache_root.mkdir()
    lock = backend.cache_root / 'extraction.lock'
    lock.write_text('')
    with pytest.raises(RuntimeError, match='lock exists'):
        backend.extract_many(['c0'], session())
    assert children == [] and lock.exists()


@pytest.mark.parametrize('value', [0, -1, True, False, None, 1.0, '2', []])
def test_invalid_extraction_gpus_rejected(fake, value):
    backend, _, _, children = fake
    backend.cfg['extraction_gpus'] = value
    with pytest.raises(ValueError, match='integer >= 1'):
        backend.extract_many(['c0'], session())
    config = backend.cache_root.parent / 'invalid.json'
    config.write_text(json.dumps({'extraction_gpus': value}))
    with pytest.raises(ValueError, match='integer >= 1'):
        kr.load_config(config)
    assert children == []


def test_empty_shard_keeps_zero_count_without_fabricating_a_provider_report(fake):
    backend, _, _, _ = fake
    backend.cfg['extraction_gpus'] = 2
    timing = session()
    backend.extract_many(['c0'], timing)
    assert timing.events[-1]['processes'] == [{'process': 0, 'n_clips': 1}, {'process': 1, 'n_clips': 0}]


def test_stopped_shards_keep_receipts_and_remove_lock(fake, monkeypatch):
    backend, _, _, _ = fake
    backend.cfg['extraction_gpus'] = 2
    monkeypatch.setenv('FAKE_MODE', 'stop')
    timing = session()
    with pytest.raises(SessionStop):
        backend.extract_many(['c0', 'c1', 'c2', 'c3'], timing)
    assert backend.cache.complete('pose', 'c0') and backend.cache.complete('pose', 'c1')
    assert not backend.cache.complete('pose', 'c2')
    assert not (backend.cache_root / 'extraction.lock').exists()


@pytest.mark.parametrize('mask,requested,visible,passed', [(None, 2, 2, True), (None, 3, 2, False),
    ('0,1', 2, 2, True), ('0', 2, 1, False),
    ('-1', 1, 0, False), ('', 1, 0, False), ('0,0', 1, 0, False), ('0,,1', 2, 1, False)])
def test_preflight_gpu_visibility_uses_fake_interpreter(fake, tmp_path, monkeypatch, mask, requested, visible, passed):
    backend, _, _, _ = fake
    if mask is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    monkeypatch.setenv('EDUSIGN_POSE_PYTHON', backend.cfg['extractor_python'])
    monkeypatch.delenv('EDUSIGN_TRAIN_VENV', raising=False)
    numeric = tmp_path / 'numeric.json'
    numeric.write_text('{}')
    cfg = {'extraction_gpus': requested, 'kaggle_input_root': str(tmp_path / 'inputs'),
           'kaggle_inputs': {k: str(numeric) for k in ('checkpoint', 'det_model', 'pose_model')},
           'working_root': str(tmp_path), 'output_root': str(tmp_path / 'saved'),
           'limit_seconds': 60, 'reserve_seconds': 5}
    cfg['kaggle_inputs']['unisign_dir'] = str(tmp_path / 'uni')
    config = tmp_path / 'preflight.json'
    config.write_text(json.dumps(cfg))
    checks = pf.run(config)
    result = next(row for row in checks if row[0] == 'extraction GPU count')
    assert result[1] is passed and f'visible={visible}, requested={requested}' in result[2]
