# PromptShield — GitHub submission steps

This directory is a **review candidate**, prepared from `PromptShield(3).zip` plus the corrected 16-page `report.pdf`. The original project has not been modified.

## 1. Verify files locally

From the extracted `PromptShield` folder in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_project_integrity.py --no-report
.\.venv\Scripts\python.exe build_config.py --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For deeper verification:

```powershell
.\.venv\Scripts\python.exe verify_training_selection_boundary.py
```

`git_preflight.py` checks repository structure, frozen model hashes, large files and a limited secret-pattern sample (it is not a full security audit):

```powershell
.\.venv\Scripts\python.exe git_preflight.py
```

## 2. License check before upload

Read `DATA_PROVENANCE_AND_SHARING.md`. **Do not make this candidate public or share it externally** until the relevant source-message permissions/terms are confirmed. Academic private access may be an appropriate way to submit, subject to the upstream conditions and the instructor's access requirements.

## 3. Create a GitHub repository

Create a new **Private** repository called `PromptShield` at https://github.com/new . Do **not** initialize it with a generated README, .gitignore or LICENSE: those files are already managed here (and the project's own software license is still the author's choice).

Then, in the extracted folder:

```powershell
git init
git branch -M main
git add .
git status --short
git diff --cached --stat
git commit -m "Submit PromptShield final project"
git remote add origin https://github.com/YOUR_USERNAME/PromptShield.git
git push -u origin main
git rev-parse HEAD
```

**Replace `YOUR_USERNAME` with your real GitHub username.** Never put passwords or access tokens in source files. The repository URL and full 40-character commit SHA must be included in the submission. If you're working in an existing Git repo, use its current remote/history instead of calling `git init` again.

## 4. Review visibility and access

On GitHub: **Settings -> Collaborators** (or **Collaborators & teams**) -> invite the assessor to the private repository. They must accept the invitation. If the assessor requires a public repository, resolve source-data rights first, or supply approved externally accessible artifacts and test those instructions from a fresh clone.

## 5. Finish the recording

Record about 3 minutes, demonstrating:
- Analyze a Test message, then separately reveal its label;
- Compare Models: view a confusion matrix and precision-recall curve;
- Inspect Model Behaviour: investigate one actual error;
- Export a CSV.

Add the actual recording/link to README before the final commit. Record the **commit hash after** any change to README, report, recording or artifacts.

## 6. Before handing in

- [ ] All 73 tests + integrity/config run on **this exact extracted package**
- [ ] `git_preflight.py` reports no ERROR
- [ ] Upstream data redistributing/access terms reviewed
- [ ] App runs from fresh installation with included trusted data/models
- [ ] `report.pdf`, `ai_log.md`, `requirements.lock.txt` and models exist in repository
- [ ] Demo file/link is present and works
- [ ] GitHub URL, full commit hash, assessor access verified

## 7. What's deliberately excluded

- `.venv`, Python/pytest caches, the stale mutated-Test Arrow cache;
- `PromptShield_report_inputs.zip`, older patch/change-log instructions that are not needed for evaluating the final implementation;
- `.git` history and any machine-specific secrets.

No saved model, legitimate data file, frozen metric, or scientific plot was recomputed or edited in this packaging step.
