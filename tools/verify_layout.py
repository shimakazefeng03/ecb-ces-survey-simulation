"""Validate repository structure without executing notebooks or model calls."""
import ast
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ('01_macro_indicators', '02_baselines_correlation',
         '03_history_windows_ei', '04_regime_distribution')


def main():
    errors=[];counts={'python_files':0,'notebooks':0,'csv_files':0,'local_links':0}
    for part in PARTS:
        if not (ROOT/'studies'/part/'README.md').is_file():errors.append('Missing module README: '+part)
    for p in ROOT.rglob('*'):
        if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:continue
        rel=str(p.relative_to(ROOT))
        if p.suffix=='.py':
            counts['python_files']+=1
            try:ast.parse(p.read_text())
            except SyntaxError as e:errors.append(f'{rel}: {e}')
        if p.suffix=='.ipynb':
            counts['notebooks']+=1
            try:
                nb=json.loads(p.read_text());assert nb['nbformat']==4
                for i,c in enumerate(nb['cells']):
                    if c['cell_type']=='code' and (c.get('outputs') or c.get('execution_count') is not None):
                        errors.append(f'{rel}: saved output/count in cell {i}')
            except (ValueError,KeyError,AssertionError) as e:errors.append(f'{rel}: invalid notebook: {e}')
        if p.suffix=='.csv':
            counts['csv_files']+=1
            with p.open(newline='') as f:columns=next(csv.reader(f),[])
            blocked=set(columns)&{'a0010','row_id','respondent_id','request_id','prompt','response_text'}
            if blocked:errors.append(f'{rel}: respondent/request columns {sorted(blocked)}')
        if p.suffix=='.md':
            for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if re.match(r'^[a-z]+:|^#',target):continue
                dest=target.split('#')[0]
                counts['local_links']+=1
                if dest and not (p.parent/dest).exists():errors.append(f'{rel}: broken link {target}')
    print(json.dumps(dict(counts=counts,errors=errors),indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
