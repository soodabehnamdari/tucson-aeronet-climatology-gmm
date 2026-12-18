# Keeping track of changes

I keep the scripts and notes in Git and the observations and plots in separate folders. The commands below use PowerShell from the repository folder.

## Before editing

Start with `git status --short`. If it lists files, review those changes before switching branches. With a clean working directory, start a branch for the change.

```powershell
git switch main
git pull --ff-only
git switch -c clarify-vsd-inputs
```

The pull updates the local copy of `main`. If the local and remote histories have diverged, it stops so you can check what changed.

## Reviewing a change

For example, after editing the description of the VSD bins, check the difference and stage just that file.

```powershell
git diff -- docs/methods.md
git add docs/methods.md
git diff --cached
git var GIT_AUTHOR_IDENT
```

The staged diff shows what will go into the commit. The last command shows the name and email that will be visible in the public history.

Keep workbooks, notebooks, plots, logs and credentials out of commits. Check that Git ignores local files with `git check-ignore -v data/example.xlsx results/full/example.csv`. Also read the staged lines for local paths or private information. The ignore rules only check filenames.

## Saving and sharing the edit

```powershell
git commit -m "Describe the radius bins used for VSD clustering"
git push -u origin clarify-vsd-inputs
```

The commit records the edit locally. The push sends the branch to GitHub, where you can open a pull request. For changes to the analysis, run the [tests](../README.md#running-the-scripts) and compare the affected outputs before merging.

Use `git log --oneline` to find a revision. To undo a shared change, use `git revert HASH` with its commit ID. Earlier versions remain in the history. If a credential was exposed, revoke it immediately.
