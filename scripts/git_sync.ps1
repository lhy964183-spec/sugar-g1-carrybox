<#
.SYNOPSIS
    Safe private GitHub sync script for SUGAR + DynaMimic CarryBox (Windows PowerShell).

.DESCRIPTION
    Implements Plan §4 & §7.1:
    - Enforces PRIVATE GitHub repository visibility via `gh repo view` before any push
    - Strips Jupyter notebook outputs in notebooks/*.ipynb before staging
    - Scans staged files for secrets/tokens and blocks files > 100 MiB (warns > 50 MiB)
    - Supports -InitPrivateRepo, -RemoteUrl, -Branch, -Message, -DryRun, -RunTests
    - Pushes unpushed commits even when the working tree is clean
    - Preserves local edits on divergence (never force-pushes or hard-resets)
    - Verifies remote SHA matches local HEAD after push
#>
[CmdletBinding()]
param(
    [switch]$InitPrivateRepo,
    [string]$RepoName = "",
    [string]$RemoteUrl = "",
    [string]$Branch = "",
    [string]$Message = "",
    [switch]$DryRun,
    [switch]$RunTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    function Fail([string]$Msg) {
        Write-Error "[git_sync] ERROR: $Msg"
        exit 1
    }

    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Fail "git is not installed or not in PATH."
    }

    if (-not (Test-Path (Join-Path $RepoRoot ".git"))) {
        if ($InitPrivateRepo) {
            Write-Host "[git_sync] Initializing new git repository..."
            git init -b main | Out-Null
        } else {
            Fail "Not a git repository. Re-run with -InitPrivateRepo to initialize."
        }
    }

    if (-not $Branch) {
        $Branch = (git rev-parse --abbrev-ref HEAD 2>$null).Trim()
        if (-not $Branch -or $Branch -eq "HEAD") {
            $Branch = "main"
        }
    }

    # Optional remote/private repo initialization
    $existingOrigin = (git remote get-url origin 2>$null)
    if ($InitPrivateRepo -and -not $existingOrigin) {
        if ($RemoteUrl) {
            Write-Host "[git_sync] Adding origin remote: $RemoteUrl"
            if (-not $DryRun) {
                git remote add origin $RemoteUrl
            }
        } else {
            if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
                Fail "GitHub CLI (gh) is required for -InitPrivateRepo without -RemoteUrl."
            }
            if (-not $RepoName) {
                $RepoName = Split-Path $RepoRoot -Leaf
            }
            Write-Host "[git_sync] Creating PRIVATE GitHub repo '$RepoName' via gh..."
            if (-not $DryRun) {
                gh repo create $RepoName --private --source=. --remote=origin
            }
        }
    } elseif ($RemoteUrl -and $existingOrigin -ne $RemoteUrl) {
        Write-Host "[git_sync] Updating origin remote to $RemoteUrl"
        if (-not $DryRun) {
            if ($existingOrigin) {
                git remote set-url origin $RemoteUrl
            } else {
                git remote add origin $RemoteUrl
            }
        }
    }

    # 1. Strip Jupyter notebook cell outputs to keep repo clean & prevent leaking secrets
    $nbFiles = Get-ChildItem -Path (Join-Path $RepoRoot "notebooks") -Filter "*.ipynb" -ErrorAction SilentlyContinue
    if ($nbFiles) {
        $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pythonCmd) {
            foreach ($nb in $nbFiles) {
                Write-Host "[git_sync] Stripping outputs from $($nb.Name)..."
                if (-not $DryRun) {
                    $stripCode = @'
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
'@
                    & $pythonCmd.Source -c $stripCode $nb.FullName
                }
            }
        }
    }

    # 2. Optional lightweight AST & pure-Python syntax verification
    if ($RunTests) {
        Write-Host "[git_sync] Running Python AST syntax check across source/ and scripts/..."
        $astCode = @'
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
'@
        python -c $astCode
        if ($LASTEXITCODE -ne 0) {
            Fail "AST syntax check failed."
        }
    }

    # 3. Stage changes (skip actual mutation in -DryRun)
    if (-not $DryRun) {
        git add -A
    }

    # 4. Inspect candidate files for size limits (>50 MiB warn, >100 MiB block) & forbidden binaries
    $stagedFiles = @(git diff --cached --name-only --diff-filter=ACMR 2>$null)
    if ($DryRun -and $stagedFiles.Count -eq 0) {
        $stagedFiles = @(git status --porcelain | ForEach-Object { $_.Substring(3).Trim() })
    }

    $WarnBytes = 50 * 1024 * 1024
    $BlockBytes = 100 * 1024 * 1024
    $SecretRegex = '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]+ PRIVATE KEY-----)'

    foreach ($rel in $stagedFiles) {
        if (-not $rel) { continue }
        $full = Join-Path $RepoRoot $rel
        if (-not (Test-Path $full -PathType Leaf)) { continue }
        $info = Get-Item $full
        if ($info.Length -gt $BlockBytes) {
            Fail "Blocked large file (>100 MiB): $rel ($([math]::Round($info.Length / 1MB, 1)) MiB)."
        } elseif ($info.Length -gt $WarnBytes) {
            Write-Warning "[git_sync] Large file warning (>50 MiB): $rel ($([math]::Round($info.Length / 1MB, 1)) MiB)."
        }
        $ext = $info.Extension.ToLowerInvariant()
        if ($ext -in @(".pt", ".ckpt", ".usd", ".usda", ".usdc", ".usdz", ".mp4", ".avi")) {
            Fail "Blocked binary/media artifact from git sync: $rel (store large artifacts in Drive/bundles)."
        }
        # Scan text files <= 5 MiB for accidental secrets
        if ($info.Length -le 5 * 1024 * 1024 -and $ext -notin @(".png", ".jpg", ".jpeg", ".gif", ".npz", ".npy", ".pkl", ".zip")) {
            $content = Get-Content -Path $full -Raw -ErrorAction SilentlyContinue
            if ($content -and ($content -match $SecretRegex)) {
                Fail "Potential secret/token detected in $rel! Remove it before pushing."
            }
        }
    }

    # 5. Enforce PRIVATE GitHub repository visibility before touching remote
    $originUrl = (git remote get-url origin 2>$null)
    if (-not $originUrl) {
        Fail "No 'origin' remote configured. Pass -InitPrivateRepo or -RemoteUrl."
    }

    if (Get-Command gh -ErrorAction SilentlyContinue) {
        $repoJson = gh repo view --json nameWithOwner,visibility 2>$null | ConvertFrom-Json
        if (-not $repoJson -or $repoJson.visibility -ne "PRIVATE") {
            $vis = if ($repoJson) { $repoJson.visibility } else { "UNKNOWN" }
            Fail "Refusing push: GitHub repository visibility is '$vis' (must be strictly PRIVATE)."
        }
        Write-Host "[git_sync] Verified PRIVATE repo: $($repoJson.nameWithOwner)"
    } else {
        Fail "GitHub CLI (gh) not found; cannot verify repository visibility is PRIVATE. Install/login gh first."
    }

    # 6. Commit staged changes if any
    $hasStaged = ($stagedFiles.Count -gt 0) -and (-not $DryRun)
    if ($hasStaged) {
        $commitMsg = if ($Message) { $Message } else { "sync: CarryBoxUnified DynaMimic update ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))" }
        Write-Host "[git_sync] Committing $($stagedFiles.Count) file(s): $commitMsg"
        git commit -m $commitMsg
    } elseif ($DryRun) {
        Write-Host "[git_sync] [DRY-RUN] Would commit $($stagedFiles.Count) file(s) and push branch '$Branch' to origin."
        exit 0
    } else {
        Write-Host "[git_sync] Working tree clean; checking for unpushed commits..."
    }

    # 7. Safe divergence check (never force-push or discard local commits)
    git fetch origin $Branch 2>$null | Out-Null
    $remoteRef = "refs/remotes/origin/$Branch"
    git show-ref --verify --quiet $remoteRef
    $remoteExists = ($LASTEXITCODE -eq 0)
    if ($remoteExists) {
        $counts = (git rev-list --left-right --count "HEAD...origin/$Branch").Trim() -split '\s+'
        $ahead = [int]$counts[0]
        $behind = [int]$counts[1]
        if ($behind -gt 0) {
            Fail "Local branch '$Branch' is behind origin/$Branch by $behind commit(s) (ahead=$ahead). Run 'git pull --rebase origin $Branch' manually so no local edits are lost."
        }
        if ($ahead -eq 0) {
            Write-Host "[git_sync] Remote origin/$Branch is already up to date at $(git rev-parse --short HEAD)."
            exit 0
        }
        Write-Host "[git_sync] Pushing $ahead commit(s) to origin/$Branch..."
    } else {
        Write-Host "[git_sync] Pushing new branch '$Branch' to origin..."
    }

    git push -u origin $Branch
    if ($LASTEXITCODE -ne 0) {
        Fail "git push failed."
    }

    # 8. Verify remote SHA matches local HEAD
    $localSha = (git rev-parse HEAD).Trim()
    $remoteLine = (git ls-remote origin "refs/heads/$Branch").Trim()
    $remoteSha = ($remoteLine -split '\s+')[0]
    if ($localSha -ne $remoteSha) {
        Fail "Post-push SHA mismatch: local=$localSha != remote=$remoteSha"
    }
    Write-Host "[git_sync] SUCCESS: Verified origin/$Branch == $localSha"
}
finally {
    Pop-Location
}
