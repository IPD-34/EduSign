from scripts.audit_imports import audit, main


def source(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_transitive_imports_stubs_and_optional_imports(tmp_path):
    repo, uni = tmp_path / 'repo', tmp_path / 'uni'
    source(repo, 'core/x.py', 'from scripts.helper import f\nimport yaml\n')
    source(repo, 'scripts/helper.py', 'def f():\n import onnxruntime\n')
    source(uni, 'run_batch_unisign.py', "import sys\nsys.modules.update({'deepspeed': None})\nimport models\n")
    source(uni, 'models.py', 'import deepspeed\ntry:\n import absent\nexcept ImportError:\n pass\ndef go():\n import numpy\n')
    source(uni, 'unreachable.py', 'import unused_unknown\n')
    rows = audit(repo, uni)
    blocked = next(r for r in rows if r['module'] == 'onnxruntime')
    assert blocked['failure'] and blocked['process'] == 'IN-PROCESS' and blocked['scope'] == 'f'
    assert next(r for r in rows if r['module'] == 'deepspeed')['classification'] == 'STUBBED'
    optional = next(r for r in rows if r['module'] == 'absent')
    assert optional['in_try'] and optional['handles_import_error'] and not optional['failure']
    assert not next(r for r in rows if r['module'] == 'unused_unknown')['failure']
    assert next(r for r in rows if r['module'] == 'yaml')['distribution'] == 'pyyaml'
    assert main(['--repo', str(repo), '--unisign-dir', str(uni)]) == 1


def test_relative_imports_and_non_importerror_handlers(tmp_path):
    source(tmp_path, 'repo/core/x.py', 'from . import child\n')
    source(tmp_path, 'repo/core/child.py', 'try:\n import cv2\nexcept ValueError:\n pass\n')
    source(tmp_path, 'uni/run_batch_unisign.py', 'import os\n')
    rows = audit(tmp_path / 'repo', tmp_path / 'uni')
    assert next(r for r in rows if r['module'] == 'cv2')['failure']


def test_no_scanned_code_is_executed_and_success_exit(tmp_path):
    source(tmp_path, 'repo/core/x.py', "raise RuntimeError('DO NOT EXECUTE')\nimport json\nimport torch\n")
    source(tmp_path, 'uni/run_batch_unisign.py', 'import sys\n')
    assert main(['--repo', str(tmp_path / 'repo'), '--unisign-dir', str(tmp_path / 'uni')]) == 0


def test_function_import_not_protected_by_definition_try(tmp_path):
    source(tmp_path, 'repo/core/x.py', 'try:\n def later():\n  import missing\nexcept ImportError:\n pass\n')
    source(tmp_path, 'uni/run_batch_unisign.py', 'import sys\n')
    row = next(r for r in audit(tmp_path / 'repo', tmp_path / 'uni') if r['module'] == 'missing')
    assert row['failure']
