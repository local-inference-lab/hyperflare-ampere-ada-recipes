# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve, apply, and merge-gate `Depends-On:` cross-repo PR references in CI."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

ALLOWED_REPOS = {
    "local-inference-lab/flashinfer": {
        "git_url": "https://github.com/local-inference-lab/flashinfer.git",
        "install_order": ("",),
    },
    "NVIDIA/hyperflare-inference": {
        "git_url": "https://github.com/NVIDIA/hyperflare-inference.git",
        "install_order": ("heliopause", ""),
    },
}

DEPENDS_ON_RE = re.compile(
    r"^\s*Depends-On\s*:\s*(?:https?://github\.com/)?"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)"
    r"(?:#|/pull/)(?P<number>[0-9]+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class DependsOnRef:
    repo: str
    number: int


@dataclass(frozen=True)
class ResolvedDependency:
    repo: str
    number: int
    state: str
    merged: bool
    status: str  # satisfied | needs_override | blocked
    reason: str
    fetch_ref: str
    expected_sha: str


def parse_depends_on(body: str) -> list[DependsOnRef]:
    seen: set[tuple[str, int]] = set()
    refs: list[DependsOnRef] = []
    for match in DEPENDS_ON_RE.finditer(body or ""):
        repo = f"{match.group('owner')}/{match.group('repo')}"
        number = int(match.group("number"))
        key = (repo.lower(), number)
        if key in seen:
            continue
        seen.add(key)
        refs.append(DependsOnRef(repo=repo, number=number))
    return refs


def _gh_api_json(path: str, token: str | None) -> dict:
    url = f"https://api.github.com/{path.lstrip('/')}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "hyperflare-ampere-ada-recipes-depends-on",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"GitHub API {path} returned HTTP {exc.code}: {detail}") from exc


def resolve_dependencies(
    body: str,
    *,
    token: str | None = None,
    api_get=None,
) -> list[ResolvedDependency]:
    if api_get is None:
        api_get = _gh_api_json
    refs = parse_depends_on(body)
    seen_repos: set[str] = set()
    resolved: list[ResolvedDependency] = []
    for ref in refs:
        canonical = next((k for k in ALLOWED_REPOS if k.lower() == ref.repo.lower()), None)
        if canonical is None:
            resolved.append(
                ResolvedDependency(
                    repo=ref.repo,
                    number=ref.number,
                    state="unknown",
                    merged=False,
                    status="blocked",
                    reason=f"repository {ref.repo!r} is not in the allowed Depends-On list "
                    f"({sorted(ALLOWED_REPOS)})",
                    fetch_ref="",
                    expected_sha="",
                )
            )
            continue
        if canonical in seen_repos:
            resolved.append(
                ResolvedDependency(
                    repo=canonical,
                    number=ref.number,
                    state="duplicate",
                    merged=False,
                    status="blocked",
                    reason=f"multiple Depends-On entries target {canonical}",
                    fetch_ref="",
                    expected_sha="",
                )
            )
            continue
        seen_repos.add(canonical)
        pr = api_get(f"repos/{canonical}/pulls/{ref.number}", token)
        state = str(pr.get("state", ""))
        merged = bool(pr.get("merged", False))
        head_sha = str((pr.get("head") or {}).get("sha") or "")
        merge_sha = str(pr.get("merge_commit_sha") or "")

        if merged:
            if not merge_sha:
                resolved.append(
                    ResolvedDependency(
                        repo=canonical,
                        number=ref.number,
                        state=state,
                        merged=True,
                        status="blocked",
                        reason=f"{canonical}#{ref.number} is merged without a merge_commit_sha",
                        fetch_ref="",
                        expected_sha="",
                    )
                )
                continue
            cmp = api_get(f"repos/{canonical}/compare/{merge_sha}...main", token)
            cmp_status = str(cmp.get("status", ""))
            if cmp_status in ("identical", "ahead"):
                resolved.append(
                    ResolvedDependency(
                        repo=canonical,
                        number=ref.number,
                        state=state,
                        merged=True,
                        status="satisfied",
                        reason=(
                            f"merged ({merge_sha[:10]}) and reachable from upstream main "
                            f"(compare={cmp_status})"
                        ),
                        fetch_ref="",
                        expected_sha=merge_sha,
                    )
                )
            else:
                base_ref = str((pr.get("base") or {}).get("ref") or "unknown")
                resolved.append(
                    ResolvedDependency(
                        repo=canonical,
                        number=ref.number,
                        state=state,
                        merged=True,
                        status="blocked",
                        reason=(
                            f"{canonical}#{ref.number} was merged into {base_ref!r} "
                            f"({merge_sha[:10]}), not reachable from main "
                            f"(compare={cmp_status})"
                        ),
                        fetch_ref="",
                        expected_sha=merge_sha,
                    )
                )
        elif state == "open":
            resolved.append(
                ResolvedDependency(
                    repo=canonical,
                    number=ref.number,
                    state=state,
                    merged=False,
                    status="needs_override",
                    reason=(
                        f"still open (head {head_sha[:10]}); tests run against PR head, "
                        "merge blocked until merged into upstream main"
                    ),
                    fetch_ref=f"refs/pull/{ref.number}/head",
                    expected_sha=head_sha,
                )
            )
        else:
            resolved.append(
                ResolvedDependency(
                    repo=canonical,
                    number=ref.number,
                    state=state,
                    merged=False,
                    status="blocked",
                    reason=f"{canonical}#{ref.number} was closed without merging",
                    fetch_ref="",
                    expected_sha=head_sha,
                )
            )
    return resolved


def apply_overrides(
    plan: list[dict],
    *,
    python_exe: Path,
    workdir: Path,
) -> None:
    env = dict(os.environ, BUILD_NVEP="0", FLASHINFER_BUILD_NO_PIP="1")
    workdir.mkdir(parents=True, exist_ok=True)
    # Apply FlashInfer first, then NVIDIA/hyperflare-inference (heliopause + ignition together).
    ordered = sorted(
        (item for item in plan if item.get("status") == "needs_override"),
        key=lambda item: 0 if item["repo"] == "local-inference-lab/flashinfer" else 1,
    )
    for item in ordered:
        repo = item["repo"]
        cfg = ALLOWED_REPOS[repo]
        clone_dir = workdir / repo.replace("/", "__")
        if clone_dir.exists():
            subprocess.run(["rm", "-rf", str(clone_dir)], check=True)
        clone_dir.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=clone_dir, check=True)
        subprocess.run(
            ["git", "fetch", "--depth", "1", cfg["git_url"], item["fetch_ref"]],
            cwd=clone_dir,
            check=True,
        )
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=clone_dir, check=True)
        actual_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=clone_dir, text=True
        ).strip()
        if actual_sha != item["expected_sha"]:
            raise RuntimeError(
                f"TOCTOU mismatch for {repo}#{item['number']}: "
                f"expected {item['expected_sha']}, fetched {actual_sha}"
            )
        for subdir in cfg["install_order"]:
            target = clone_dir / subdir if subdir else clone_dir
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(python_exe),
                    "--no-deps",
                    str(target),
                ],
                env=env,
                check=True,
            )


def _format_summary(resolved: list[ResolvedDependency]) -> str:
    if not resolved:
        return "### Depends-On\n\nNo `Depends-On:` entries declared; resolving upstream `main` directly.\n"
    lines = [
        "### Depends-On Resolution",
        "",
        "| Dependency | State | Status | SHA | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in resolved:
        sha_col = f"`{item.expected_sha[:10]}`" if item.expected_sha else "-"
        lines.append(
            f"| `{item.repo}#{item.number}` | `{item.state}` (merged={item.merged}) | "
            f"`{item.status}` | {sha_col} | {item.reason} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("resolve")
    p_res.add_argument("--body-file", type=Path, default=None)
    p_res.add_argument("--output", type=Path, required=True)

    p_apply = sub.add_parser("apply")
    p_apply.add_argument("--plan", type=Path, required=True)
    p_apply.add_argument("--python", type=Path, default=Path(".venv/bin/python"))
    p_apply.add_argument("--workdir", type=Path, required=True)

    p_gate = sub.add_parser("gate")
    p_gate.add_argument("--plan", type=Path, required=True)

    args = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")

    if args.cmd == "resolve":
        body = ""
        if args.body_file is not None and args.body_file.is_file():
            body = args.body_file.read_text(encoding="utf-8")
        resolved = resolve_dependencies(body, token=token)
        payload = [asdict(item) for item in resolved]
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        summary = _format_summary(resolved)
        print(summary)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write(summary)
        blocked = [item for item in resolved if item.status == "blocked"]
        if blocked:
            for item in blocked:
                print(
                    f"ERROR: Depends-On {item.repo}#{item.number}: {item.reason}",
                    file=sys.stderr,
                )
            return 1
        return 0

    if args.cmd == "apply":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        apply_overrides(plan, python_exe=args.python, workdir=args.workdir)
        return 0

    if args.cmd == "gate":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        unmet = [item for item in plan if item.get("status") != "satisfied"]
        if unmet:
            for item in unmet:
                print(
                    f"BLOCKED: Depends-On {item['repo']}#{item['number']}: {item['reason']}",
                    file=sys.stderr,
                )
            return 1
        print("All Depends-On entries are merged into upstream main.")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
