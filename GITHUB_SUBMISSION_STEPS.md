# PromptShield — final GitHub submission

The existing public repository is https://github.com/ItzhakBista/PromptShield . Use its current remote/history. No new private repository or access invitation is needed.

## Verify the submitted checkout

From the repository root in Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_project_integrity.py --no-report
.\.venv\Scripts\python.exe build_config.py --check
.\.venv\Scripts\python.exe smoke_dashboard.py
.\.venv\Scripts\python.exe git_preflight.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The suite includes actual Analyze -> Reveal -> changed-input/model/source AppTest interactions. For the separate full-source rebuild:

```powershell
.\.venv\Scripts\python.exe reproduce_project.py --output-dir ..\PromptShield-rebuilt
```

[REPRODUCTION.md](REPRODUCTION.md) specifies fresh-clone Linux/macOS commands, every stage's input/output, logs and numerical-comparison scope. The separate two-workspace boundary check is `python verify_training_selection_boundary.py`.

## Materials for the assessor

- [report.pdf](report.pdf): corrected 16-page academic report.
- [ai_log.md](ai_log.md): design, implementation and verification record.
- [demo/PromptShield_demo_final.mp4](demo/PromptShield_demo_final.mp4): complete final recording, including an actual CSV download and a preview of the downloaded file.
- Earlier YouTube version: https://youtu.be/gs1yuBOSHNE . The repository MP4 is the complete final recording to assess.
- Frozen models, cleaned data, selection manifest and scientific results are included.
- [THIRD_PARTY_DATA_NOTICES.md](THIRD_PARTY_DATA_NOTICES.md): source evidence, attribution, available license texts and documented source-version limits. Documentation is not an invented permission grant.
- [GitHub Actions](https://github.com/ItzhakBista/PromptShield/actions): execution evidence for the tested commit.

## Supply the exact final commit

After the last code, documentation or video change has been committed and pushed:

```powershell
git status --short
git rev-parse HEAD
git remote get-url origin
```

Submit the repository URL, full 40-character SHA and final recording link through the course system. Verify that GitHub shows that SHA and its workflow passes. Do not submit historical review SHA `31ad0b37d24d0b22598e433c5acedefea8d4ea8d` after these corrections. A tracked file cannot contain its own final commit SHA: editing the file changes the SHA.

Open the public repository and final MP4 without a signed-in session. If the GitHub file viewer does not play the MP4 inline, use its Download/raw link.

Virtual environments, credentials, caches, raw download caches and local reproduction logs are ignored. Required frozen scientific artifacts and report.pdf remain tracked. Do not regenerate the frozen Test benchmark in the submission directory to improve results.
