# Maintaining the repository

Run Git commands from the folder containing README.md. Git stores commits locally. Publishing requires a separate push.

## Before releasing

1. Confirm that these versions are cleared by collaborators and that code, method settings, file names and comments may be disclosed. Check data citations and redistribution terms. Choose a license only if authorized.
2. Review `git ls-files` for the current inventory and `git log -p --all` for the entire history. Inspect author names and addresses with `git log --format=fuller`. Removing a file in a later commit does not remove it from older commits.
3. Check the author identity with `git var GIT_AUTHOR_IDENT`. To attribute future commits, set `git config user.name "Your name"` and `git config user.email "Your GitHub noreply address"` using your actual details. This leaves earlier authors unchanged.
4. Keep data, figure exports, notebooks, logs and credentials outside version control. Check exclusions with `git check-ignore -v data/example.xlsx results/full/example.csv`. The ignore list allows only selected paths. It cannot prevent sensitive content in a tracked script.

## First publication, only after approval

Create an empty repository in the intended GitHub account. Leave the initial README, license and ignore options unchecked. Choose private visibility for a restricted review or public only after clearance. Replace OWNER and REPO below.

```powershell
git remote add origin https://github.com/OWNER/REPO.git
git remote -v
git push -u origin main
```

The first command records the destination. The second lets you verify it. The third uploads the main branch and sets its upstream. Authenticate through the Git credential prompt. Never put a token in the URL. Check the uploaded file list and visibility on GitHub.

## Routine changes

```powershell
git switch main
git pull --ff-only
git switch -c improve-documentation
git status --short
git diff
git add README.md
git diff --cached
git commit -m "Clarify required input columns"
git push -u origin improve-documentation
```

After connecting to GitHub, pull updates before starting. The fast-forward option stops if histories diverge. A branch keeps revisions separate. Status lists changes, diff shows unstaged edits, add stages the named file and the cached diff previews the commit. Commit records a local snapshot. Push shares the branch for a pull request. Run the tests before merging. Use `git log --oneline` to find a commit and `git revert HASH` to undo it with a new commit. Avoid force pushes on shared branches.
