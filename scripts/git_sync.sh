#!/usr/bin/env bash
# Safe private GitHub sync script for SUGAR + DynaMimic CarryBox (Linux/macOS/Colab).
# Enforces Plan §4 & §7.1: PRIVATE repo verification via gh, notebook output stripping,
# secret scanning, >50 MiB warn / >100 MiB block, divergence preservation & SHA check.
set -euo pipefail

INIT_PRIVATE_REPO=0
REPO_NAME=""
REMOTE_URL=""
BRANCH=""
MESSAGE=""
DRY_RUN=0
RUN_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --init-private-repo) INIT_PRIVATE_REPO=1; shift ;;
    --repo-name) REPO_NAME="$2"; shift 2 ;;
    --remote-url) REMOTE_URL="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --message|-m) MESSAGE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --run-tests) RUN_TESTS=1; shift ;;
    *) echo "[git_sync] Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

fail() {
  echo "[git_sync] ERROR: $*" >&2
  exit 1
}

command -v git >/dev/null 2>&1 || fail "git is not installed."

if [[ ! -d .git ]]; then
  if [[ "${INIT_PRIVATE_REPO}" -eq 1 ]]; then
    echo "[git_sync] Initializing new git repository..."
    git init -b main >/dev/null
  else
    fail "Not a git repository. Re-run with --init-private-repo."
  fi
fi

if [[ -z "${BRANCH}" ]]; then
  BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"
  [[ "${BRANCH}" == "HEAD" || -z "${BRANCH}" ]] && BRANCH="main"
fi

EXISTING_ORIGIN="$(git remote get-url origin 2>/dev/null || true)"
if [[ "${INIT_PRIVATE_REPO}" -eq 1 && -z "${EXISTING_ORIGIN}" ]]; then
  if [[ -n "${REMOTE_URL}" ]]; then
    [[ "${DRY_RUN}" -eq 0 ]] && git remote add origin "${REMOTE_URL}"
  else
    command -v gh >/dev/null 2>&1 || fail "gh CLI required for --init-private-repo."
    [[ -z "${REPO_NAME}" ]] && REPO_NAME="$(basename "${REPO_ROOT}")"
    echo "[git_sync] Creating PRIVATE GitHub repo '${REPO_NAME}' via gh..."
    [[ "${DRY_RUN}" -eq 0 ]] && gh repo create "${REPO_NAME}" --private --source=. --remote=origin
  fi
elif [[ -n "${REMOTE_URL}" && "${EXISTING_ORIGIN}" != "${REMOTE_URL}" ]]; then
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ -n "${EXISTING_ORIGIN}" ]]; then
      git remote set-url origin "${REMOTE_URL}"
    else
      git remote add origin "${REMOTE_URL}"
    fi
  fi
fi

# 1. Strip Jupyter notebook outputs
if [[ -d notebooks ]] && command -v python3 >/dev/null 2>&1; then
  for nb in notebooks/*.ipynb; do
    [[ -f "${nb}" ]] || continue
    echo "[git_sync] Stripping outputs from ${nb}..."
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      python3 - "${nb}" <<'PYEOF'
import json, sys
p = sys.argv[1]
with open(p, "r", encoding="utf-8") as f:
    nb = json.load(f)
changed = False
for c in nb.get("cells", []):
    if c.get("cell_type") == "code":
        if c.get("outputs"):
            c["outputs"] = []
            changed = True
        if c.get("execution_count") is not None:
            c["execution_count"] = None
            changed = True
if changed:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
PYEOF
    fi
  done
fi

# 2. Optional AST syntax check
if [[ "${RUN_TESTS}" -eq 1 ]]; then
  echo "[git_sync] Running Python AST syntax check..."
  python3 - <<'PYEOF'
import ast, pathlib, sys
bad = []
for root in ("source", "scripts"):
    p = pathlib.Path(root)
    if not p.exists():
        continue
    for f in p.rglob("*.py"):
        try:
            ast.parse(f.read_text(encoding="utf-8-sig"), filename=str(f))
        except Exception as e:
            bad.append(f"{f}: {e}")
if bad:
    print("\n".join(bad), file=sys.stderr)
    sys.exit(1)
print("[git_sync] AST syntax check PASSED.")
PYEOF
fi

# 3. Stage & scan files
if [[ "${DRY_RUN}" -eq 0 ]]; then
  git add -A
fi

mapfile -t STAGED_FILES < <(git diff --cached --name-only --diff-filter=ACMR 2>/dev/null || true)
if [[ "${DRY_RUN}" -eq 1 && "${#STAGED_FILES[@]}" -eq 0 ]]; then
  mapfile -t STAGED_FILES < <(git status --porcelain | awk '{print $2}')
fi

WARN_BYTES=$((50 * 1024 * 1024))
BLOCK_BYTES=$((100 * 1024 * 1024))
SECRET_REGEX='(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]+ PRIVATE KEY-----)'

for rel in "${STAGED_FILES[@]}"; do
  [[ -n "${rel}" && -f "${rel}" ]] || continue
  size="$(wc -c < "${rel}")"
  if (( size > BLOCK_BYTES )); then
    fail "Blocked large file (>100 MiB): ${rel} (${size} bytes)."
  elif (( size > WARN_BYTES )); then
    echo "[git_sync] WARNING: large file (>50 MiB): ${rel} (${size} bytes)." >&2
  fi
  case "${rel,,}" in
    *.pt|*.ckpt|*.usd|*.usda|*.usdc|*.usdz|*.mp4|*.avi)
      fail "Blocked binary/media artifact from git sync: ${rel}" ;;
  esac
  if (( size <= 5 * 1024 * 1024 )); then
    if grep -Eq "${SECRET_REGEX}" "${rel}" 2>/dev/null; then
      fail "Potential secret/token detected in ${rel}!"
    fi
  fi
done

# 4. Enforce PRIVATE visibility
ORIGIN_URL="$(git remote get-url origin 2>/dev/null || true)"
[[ -n "${ORIGIN_URL}" ]] || fail "No origin remote configured."
command -v gh >/dev/null 2>&1 || fail "gh CLI required to verify PRIVATE visibility."
VISIBILITY="$(gh repo view --json visibility -q .visibility 2>/dev/null || echo UNKNOWN)"
if [[ "${VISIBILITY}" != "PRIVATE" ]]; then
  fail "Refusing push: GitHub repository visibility is '${VISIBILITY}' (must be PRIVATE)."
fi
echo "[git_sync] Verified PRIVATE repo via gh."

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[git_sync] [DRY-RUN] Would commit ${#STAGED_FILES[@]} file(s) and push '${BRANCH}'."
  exit 0
fi

if [[ "${#STAGED_FILES[@]}" -gt 0 ]]; then
  COMMIT_MSG="${MESSAGE:-sync: CarryBoxUnified DynaMimic update ($(date -u +%Y-%m-%dT%H:%M:%SZ))}"
  git commit -m "${COMMIT_MSG}"
else
  echo "[git_sync] Working tree clean; checking for unpushed commits..."
fi

git fetch origin "${BRANCH}" 2>/dev/null || true
if git show-ref --verify --quiet "refs/remotes/origin/${BRANCH}"; then
  read -r AHEAD BEHIND < <(git rev-list --left-right --count "HEAD...origin/${BRANCH}")
  if (( BEHIND > 0 )); then
    fail "Local branch '${BRANCH}' is behind origin/${BRANCH} by ${BEHIND} commit(s). Rebase manually."
  fi
  if (( AHEAD == 0 )); then
    echo "[git_sync] Remote origin/${BRANCH} is already up to date."
    exit 0
  fi
fi

git push -u origin "${BRANCH}"
LOCAL_SHA="$(git rev-parse HEAD)"
REMOTE_SHA="$(git ls-remote origin "refs/heads/${BRANCH}" | awk '{print $1}')"
[[ "${LOCAL_SHA}" == "${REMOTE_SHA}" ]] || fail "SHA mismatch after push: ${LOCAL_SHA} != ${REMOTE_SHA}"
echo "[git_sync] SUCCESS: Verified origin/${BRANCH} == ${LOCAL_SHA}"
