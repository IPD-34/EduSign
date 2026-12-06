"""AST-only training import inventory. Never imports the scanned source."""
import argparse
import ast
from collections import deque
from pathlib import Path
import sys

# Module roots to distributions in the operator's verified training environment.
OK = {name.replace('-', '_'): name for name in (
    "torch", "torchvision", "transformers", "tokenizers", "peft", "numpy", "sacrebleu",
    "sentencepiece", "einops", "pandas", "accelerate", "safetensors", "nltk", "tqdm",
    "regex", "requests", "six", "joblib", "psutil", "packaging", "filelock", "fsspec",
    "tabulate", "portalocker", "lxml", "colorama", "defusedxml", "cloudpickle", "click",
    "pytz", "tzdata", "jinja2", "markupsafe", "sympy", "mpmath", "networkx", "triton",
    "iniconfig", "pluggy", "cuda-bindings", "cuda-pathfinder", "cuda-toolkit", "setuptools",
    "pytest", "huggingface-hub", "typing-extensions")}
OK.update(yaml="pyyaml", PIL="pillow", rouge_score="rouge-score", google="protobuf",
          absl="absl-py", dateutil="python-dateutil", cuda="cuda-bindings/cuda-pathfinder/cuda-toolkit",
          nvidia="nvidia-* (operator-supplied dependencies)")
BLOCKED = {"cv2", "rtmlib", "onnxruntime"}


def catches_import_error(node):
    if node is None:
        return True
    if isinstance(node, ast.Tuple):
        return any(catches_import_error(n) for n in node.elts)
    return isinstance(node, ast.Name) and node.id in {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


class Imports(ast.NodeVisitor):
    def __init__(self):
        self.rows, self.scope, self.tried, self.handled = [], [], False, False

    def record(self, node, module, candidates):
        self.rows.append(dict(line=node.lineno, module=module, candidates=candidates,
                              scope=".".join(self.scope) or "<module>",
                              in_try=self.tried, handles_import_error=self.handled))

    def visit_Import(self, node):
        for alias in node.names:
            self.record(node, alias.name, [alias.name])

    def visit_ImportFrom(self, node):
        base = "." * node.level + (node.module or "")
        self.record(node, base, [base, *[base + ("." if node.module else "") + a.name for a in node.names]])

    def visit_FunctionDef(self, node):
        old = self.tried, self.handled
        self.scope.append(node.name)
        self.tried = self.handled = False  # an enclosing try doesn't catch a later function call
        for child in node.body:
            self.visit(child)
        self.scope.pop()
        self.tried, self.handled = old

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Try(self, node):
        old = self.tried, self.handled
        self.tried = True
        self.handled = self.handled or any(catches_import_error(h.type) for h in node.handlers)
        for child in node.body:
            self.visit(child)
        self.tried, self.handled = old
        for child in [*node.handlers, *node.orelse, *node.finalbody]:
            self.visit(child)


def stub_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and ast.unparse(target.value) == "sys.modules":
                    if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                        names.add(target.slice.value.split('.')[0])
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "sys.modules.update":
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    names.update(k.value.split('.')[0] for k in arg.keys
                                 if isinstance(k, ast.Constant) and isinstance(k.value, str))
    return names


def resolve(module, source, repo, unisign):
    if module.startswith('.'):
        level = len(module) - len(module.lstrip('.'))
        base = source.parent
        for _ in range(level - 1):
            base = base.parent
        bases = [base / module[level:].replace('.', '/')]
    else:
        roots = [unisign, repo] if source.is_relative_to(unisign) else [repo, unisign]
        bases = [root / module.replace('.', '/') for root in roots]
    found = []
    for base in bases:
        for path in (base.with_suffix('.py'), base / '__init__.py'):
            if path.is_file():
                found.append(path.resolve())
        if found:
            break
    return found


def audit(repo, unisign):
    repo, unisign = Path(repo).resolve(), Path(unisign).resolve()
    entry = unisign / 'run_batch_unisign.py'
    if not entry.is_file():
        raise ValueError("UNKNOWN: Uni-Sign run_batch_unisign.py missing")
    trees, records = {}, {}
    def scan(path):
        if path not in records:
            tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
            trees[path] = tree
            visitor = Imports()
            visitor.visit(tree)
            records[path] = visitor.rows
        return records[path]
    seeds = [p.resolve() for folder in ('core', 'eval', 'train', 'notebooks') for p in (repo / folder).rglob('*.py')]
    for path in [*seeds, *unisign.rglob('*.py')]:
        scan(path.resolve())
    stubs = stub_names(trees[entry])
    reachable, queue = set(), deque([*seeds, entry])
    local_edges = {}
    while queue:
        path = queue.popleft()
        if path in reachable:
            continue
        reachable.add(path)
        for row in scan(path):
            targets = set(p for mod in row['candidates'] for p in resolve(mod, path, repo, unisign))
            local_edges[path, row['line'], row['module']] = targets
            queue.extend(targets - reachable)
    output = []
    for path, rows in sorted(records.items()):
        for row in rows:
            root = row['module'].lstrip('.').split('.')[0]
            local = local_edges.get((path, row['line'], row['module']))
            if local is None:
                local = [p for mod in row['candidates'] for p in resolve(mod, path, repo, unisign)]
            if local:
                kind, dist = 'LOCAL', '-'
            elif root in stubs:
                kind, dist = 'STUBBED', root
            elif root in sys.stdlib_module_names:
                kind, dist = 'STDLIB', '-'
            elif root in BLOCKED:
                kind, dist = 'BLOCKED', root
            elif root in OK:
                kind, dist = 'OK', OK[root]
            else:
                kind, dist = 'UNKNOWN', root
            in_process = path in reachable
            output.append(dict(file=str(path), **{k:v for k,v in row.items() if k != 'candidates'},
                               classification=kind, distribution=dist,
                               process='IN-PROCESS' if in_process else 'NOT-REACHABLE',
                               failure=in_process and kind in ('UNKNOWN', 'BLOCKED') and not row['handles_import_error']))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unisign-dir', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    rows = audit(args.repo, args.unisign_dir)
    print('FILE:LINE | SCOPE | PROCESS | IMPORT | CLASS | DISTRIBUTION | TRY | HANDLES_IMPORTERROR')
    for row in rows:
        print(f"{row['file']}:{row['line']} | {row['scope']} | {row['process']} | {row['module']} | "
              f"{row['classification']} | {row['distribution']} | {row['in_try']} | {row['handles_import_error']}")
    failures = [r for r in rows if r['failure']]
    print(f"imports={len(rows)} failures={len(failures)}")
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
