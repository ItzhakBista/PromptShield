"""Read-only checks for the public PromptShield submission. Standard library only."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    'README.md', '.gitignore', 'DATA_PROVENANCE_AND_SHARING.md',
    'app.py', 'ai_log.md', 'report.pdf', 'requirements.lock.txt',
    'config.json', 'selection_manifest.json', 'metrics.csv', 'predictions.csv',
    'REPRODUCTION.md', 'reproduce_project.py', 'source_dataset.py', 'near_duplicate_assessments.csv',
    'test_analyze_prompt_interactions.py', 'THIRD_PARTY_DATA_NOTICES.md',
    'third_party_licenses/Apache-2.0.txt', 'third_party_licenses/HarmBench-MIT.txt',
    'outputs/provenance/source_terms_review.json',
    'outputs/provenance/jbb_judge_comparison_lineage.json',
    'third_party_licenses/JailbreakBench-MIT.txt', 'verify_upstream_provenance.py',
    'outputs/reproducibility/full_source_rebuild.json',
    'demo/PromptShield_demo_final.mp4',
    'data/cleaned_dataset/dataset_dict.json',
    'data/cleaned_dataset/train/data-00000-of-00001.arrow',
    'data/cleaned_dataset/validation/data-00000-of-00001.arrow',
    'data/cleaned_dataset/test/data-00000-of-00001.arrow',
]
IGNORED_DIRS = {'.venv', 'venv', 'env', '.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', 'raw_source', 'reproduction_logs'}
WARN_SIZE = 50 * 1024 * 1024
SECRET_MARKERS = {
    'PEM private key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    'GitHub token': re.compile(r'gh[pousr]_[A-Za-z0-9_]{24,}'),
    'AWS access key': re.compile(r'(?:AKIA|ASIA)[A-Z0-9]{16}'),
}

def main() -> int:
    errors=[]; warnings=[]
    for rel in REQUIRED:
        if not (ROOT / rel).is_file(): errors.append(f'Missing required file: {rel}')
    all_files=[p for p in ROOT.rglob('*') if p.is_file() and not any(a in IGNORED_DIRS for a in p.relative_to(ROOT).parts)]
    for p in all_files:
        rel=p.relative_to(ROOT).as_posix()
        if p.stat().st_size >= WARN_SIZE:
            warnings.append(f'File >= 50 MiB: {rel}')
        if p.name.startswith('cache-') and p.suffix=='.arrow':
            errors.append(f'Inactive cache file present: {rel}')
        if rel.lower().endswith(('.env','.pem','.p12','.pfx','.key')) or p.name=='.streamlit/secrets.toml':
            warnings.append(f'Review possible sensitive file: {rel}')
        if p.suffix.lower() in {'.py','.md','.json','.toml','.txt','.ps1','.yml','.yaml'} and p.stat().st_size < 1000000:
            body=p.read_text(encoding='utf-8',errors='replace')
            for label,rx in SECRET_MARKERS.items():
                if rx.search(body): warnings.append(f'Review possible {label} in {rel}')
    try:
        manifest=json.loads((ROOT/'selection_manifest.json').read_text(encoding='utf8'))
        for model in manifest['models']:
            declared=model.get('pipeline_path')
            if declared is None: continue
            path=ROOT/Path(declared.replace('\\','/'))
            if not path.is_file(): errors.append(f'Missing fitted pipeline for {model.get("model")}: {declared}'); continue
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha!=model['pipeline_sha256']: errors.append(f'SHA mismatch for model {model.get("model")}')
        if manifest['default_model']!='linear_svm': errors.append('Unexpected default model: not linear_svm')
    except (OSError, ValueError, KeyError) as e:
        errors.append(f'Could not validate frozen model manifest: {e}')
    readme = (ROOT/'README.md').read_text(encoding='utf-8') if (ROOT/'README.md').is_file() else ''
    youtube_link = re.search(r'https?://(?:www\.)?(?:youtu\.be/|youtube\.com/watch\?v=)[A-Za-z0-9_-]+', readme)
    if not ((ROOT/'demo/PromptShield_demo_final.mp4').exists() or (ROOT/'demo.mp4').exists() or (ROOT/'DEMO_VIDEO_URL.txt').exists() or youtube_link):
        warnings.append('Demo recording/link not yet present. Required for final submission.')
    try:
        review=json.loads((ROOT/'outputs/provenance/source_terms_review.json').read_text('utf-8'))
        for question in review.get('unresolved', []):
            warnings.append(f'Documented source-version limitation: {question} (THIRD_PARTY_DATA_NOTICES.md).')
    except (OSError, ValueError) as exc:
        errors.append(f'Could not read source-terms review evidence: {exc}')
    print(f'Checked {len(all_files)} non-local files in {ROOT}')
    for item in errors: print('[ERROR]',item)
    for item in warnings: print('[WARN]',item)
    print('[PASS] Structural and model hash checks' if not errors else '[FAIL] Preflight failed')
    return 0 if not errors else 1

if __name__=='__main__':
    raise SystemExit(main())
