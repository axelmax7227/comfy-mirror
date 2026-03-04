# Repository Sync Guide

## Remotes

| Name     | URL                                                       | Purpose              |
|----------|-----------------------------------------------------------|----------------------|
| `origin` | https://github.com/pinokiofactory/comfy.git               | Upstream (read-only) |
| `mine`   | https://github.com/axelmax7227/comfy-mirror.git           | Personal mirror      |

---

## Sync Upstream Changes to Your Mirror

Run this whenever you want to pull in new updates from the original repo:

```bash
git pull origin main
git push mine main
```

To also sync tags:

```bash
git fetch origin --tags
git push mine --tags
```

---

## Push Your Own Changes

If you've made local edits (e.g. `synthetic-data/generate.py`) and want to save them:

```bash
git add .
git commit -m "your message"
git push mine main
```

---

## Check for Upstream Updates

See if the upstream has new commits since your last pull:

```bash
git fetch origin
git log HEAD..origin/main --oneline
```

If the list is empty — you're up to date.

---

## Full Re-sync (all branches + tags)

```bash
git fetch origin
git push mine --all
git push mine --tags
```

---

## Change Log

| Date       | Action                          | Notes                          |
|------------|---------------------------------|--------------------------------|
| 2026-03-04 | Initial mirror created          | Pushed all branches and tags   |
| 2026-03-04 | Fixed `generate.py` bugs        | Poll check + error handling    |
