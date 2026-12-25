# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pyproject.toml packaging invariants and CI Depends-On resolution."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(relpath: str, name: str):
    path = REPO_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


depends_on = _load_module("tools/depends_on.py", "_test_depends_on")

FI_SHA = "a" * 40
OTHER_SHA = "c" * 40


def test_pyproject_tracks_upstream_main_and_exact_pins_linux_cublas():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})

    for pkg, expected_git in (
        ("ignition", "https://github.com/NVIDIA/hyperflare-inference.git"),
        ("flashinfer-python", "https://github.com/local-inference-lab/flashinfer.git"),
    ):
        entry = sources.get(pkg)
        assert isinstance(entry, dict), f"missing [tool.uv.sources].{pkg}"
        assert entry.get("git") == expected_git
        assert entry.get("branch") == "main"
        for forbidden in ("rev", "tag", "path"):
            assert forbidden not in entry, f"[tool.uv.sources].{pkg} must not set {forbidden!r}"

    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    cublas_overrides = [s for s in overrides if s.startswith("nvidia-cublas")]
    assert len(cublas_overrides) == 1
    assert re.fullmatch(
        r"nvidia-cublas==[0-9]+(\.[0-9]+)+; sys_platform == 'linux' "
        r"and \(platform_machine == 'aarch64' or platform_machine == 'x86_64'\)",
        cublas_overrides[0],
    ), f"unexpected Linux nvidia-cublas override: {cublas_overrides[0]!r}"

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/uv.lock" in gitignore


def test_parse_depends_on_handles_shorthand_urls_and_dedup():
    body = """
    Depends-On: NVIDIA/hyperflare-inference#893
    depends-on: https://github.com/local-inference-lab/flashinfer/pull/301
    Depends-On: nvidia/hyperflare-inference#893
    """
    refs = depends_on.parse_depends_on(body)
    assert [(r.repo, r.number) for r in refs] == [
        ("NVIDIA/hyperflare-inference", 893),
        ("local-inference-lab/flashinfer", 301),
    ]


def test_resolve_depends_on_states_and_gate(tmp_path):
    def fake_api(path: str, token: str | None) -> dict:
        if path == "repos/NVIDIA/hyperflare-inference/pulls/10":
            return {"state": "open", "merged": False, "head": {"sha": OTHER_SHA}}
        if path == "repos/local-inference-lab/flashinfer/pulls/20":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "main"},
                "merge_commit_sha": FI_SHA,
                "head": {"sha": FI_SHA},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{FI_SHA}...main":
            return {"status": "ahead"}
        if path == "repos/NVIDIA/hyperflare-inference/pulls/11":
            return {"state": "closed", "merged": False, "head": {"sha": OTHER_SHA}}
        raise AssertionError(f"unexpected path {path}")

    resolved = depends_on.resolve_dependencies(
        "Depends-On: NVIDIA/hyperflare-inference#10\n"
        "Depends-On: local-inference-lab/flashinfer#20\n",
        api_get=fake_api,
    )
    by_repo = {r.repo: r for r in resolved}
    assert by_repo["NVIDIA/hyperflare-inference"].status == "needs_override"
    assert by_repo["NVIDIA/hyperflare-inference"].fetch_ref == "refs/pull/10/head"
    assert by_repo["local-inference-lab/flashinfer"].status == "satisfied"
    assert by_repo["local-inference-lab/flashinfer"].expected_sha == FI_SHA

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps([r.__dict__ for r in resolved]), encoding="utf-8")
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 1

    # Satisfied-only plan passes the merge gate immediately after upstream merge.
    satisfied = [r.__dict__ for r in resolved if r.status == "satisfied"]
    plan_path.write_text(json.dumps(satisfied), encoding="utf-8")
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 0

    # Closed unmerged, duplicate repo, and disallowed repo are blocked.
    bad = depends_on.resolve_dependencies(
        "Depends-On: NVIDIA/hyperflare-inference#11\n"
        "Depends-On: NVIDIA/hyperflare-inference#10\n"
        "Depends-On: someone/other-repo#5\n",
        api_get=fake_api,
    )
    assert [r.status for r in bad] == ["blocked", "blocked", "blocked"]


@pytest.mark.parametrize("cmp_status", ["identical", "ahead"])
def test_resolve_depends_on_accepts_merged_pr_reachable_from_main(cmp_status):
    def fake_api(path: str, token: str | None) -> dict:
        if path == "repos/NVIDIA/hyperflare-inference/pulls/42":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "main"},
                "merge_commit_sha": OTHER_SHA,
                "head": {"sha": FI_SHA},
            }
        if path == f"repos/NVIDIA/hyperflare-inference/compare/{OTHER_SHA}...main":
            return {"status": cmp_status}
        raise AssertionError(f"unexpected path {path}")

    resolved = depends_on.resolve_dependencies(
        "Depends-On: NVIDIA/hyperflare-inference#42\n",
        api_get=fake_api,
    )
    assert len(resolved) == 1
    assert resolved[0].status == "satisfied"
    assert resolved[0].expected_sha == OTHER_SHA
    assert resolved[0].fetch_ref == ""


@pytest.mark.parametrize("cmp_status", ["diverged", "behind"])
def test_resolve_depends_on_blocks_merged_pr_not_reachable_from_main(
    cmp_status, monkeypatch, tmp_path
):
    def fake_api(path: str, token: str | None) -> dict:
        if path == "repos/local-inference-lab/flashinfer/pulls/77":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "release/v0"},
                "merge_commit_sha": FI_SHA,
                "head": {"sha": OTHER_SHA},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{FI_SHA}...main":
            return {"status": cmp_status}
        raise AssertionError(f"unexpected path {path}")

    monkeypatch.setattr(depends_on, "_gh_api_json", fake_api)
    body_path = tmp_path / "body.txt"
    plan_path = tmp_path / "plan.json"
    body_path.write_text("Depends-On: local-inference-lab/flashinfer#77\n", encoding="utf-8")

    assert depends_on.main(["resolve", "--body-file", str(body_path), "--output", str(plan_path)]) == 1
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan) == 1
    assert plan[0]["status"] == "blocked"
    assert plan[0]["fetch_ref"] == ""
    assert plan[0]["expected_sha"] == FI_SHA
    assert "release/v0" in plan[0]["reason"]
    assert cmp_status in plan[0]["reason"]
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 1


def test_resolve_depends_on_blocks_merged_pr_without_merge_commit_sha(monkeypatch, tmp_path):
    def fake_api(path: str, token: str | None) -> dict:
        if path == "repos/NVIDIA/hyperflare-inference/pulls/88":
            return {
                "state": "closed",
                "merged": True,
                "base": {"ref": "main"},
                "merge_commit_sha": None,
                "head": {"sha": OTHER_SHA},
            }
        raise AssertionError(f"unexpected path {path}")

    monkeypatch.setattr(depends_on, "_gh_api_json", fake_api)
    body_path = tmp_path / "body.txt"
    plan_path = tmp_path / "plan.json"
    body_path.write_text("Depends-On: NVIDIA/hyperflare-inference#88\n", encoding="utf-8")

    assert depends_on.main(["resolve", "--body-file", str(body_path), "--output", str(plan_path)]) == 1
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan) == 1
    assert plan[0]["status"] == "blocked"
    assert plan[0]["fetch_ref"] == ""
    assert plan[0]["expected_sha"] == ""
    assert "merge_commit_sha" in plan[0]["reason"]
    assert depends_on.main(["gate", "--plan", str(plan_path)]) == 1


def _init_local_git_repo(repo_dir: Path, *, subdirs: tuple[str, ...] = ()) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in subdirs:
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
        (repo_dir / sub / "README.txt").write_text(f"{sub}\n", encoding="utf-8")
    (repo_dir / "README.txt").write_text("root\n", encoding="utf-8")
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo_dir, env=git_env, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def test_apply_overrides_fetches_verifies_sha_and_orders_installs(monkeypatch, tmp_path):
    fi_repo = tmp_path / "fi-upstream"
    flare_repo = tmp_path / "flare-upstream"
    fi_sha = _init_local_git_repo(fi_repo)
    flare_sha = _init_local_git_repo(flare_repo, subdirs=("heliopause",))

    monkeypatch.setattr(
        depends_on,
        "ALLOWED_REPOS",
        {
            "local-inference-lab/flashinfer": {
                "git_url": str(fi_repo),
                "install_order": ("",),
            },
            "NVIDIA/hyperflare-inference": {
                "git_url": str(flare_repo),
                "install_order": ("heliopause", ""),
            },
        },
    )

    uv_calls: list[list[str]] = []
    real_run = subprocess.run

    def intercept_run(cmd, *args, **kwargs):
        if cmd and cmd[0] == "uv":
            uv_calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(depends_on.subprocess, "run", intercept_run)

    # Pass NVIDIA/hyperflare-inference first in the plan to verify apply_overrides sorts FlashInfer first.
    plan = [
        {
            "repo": "NVIDIA/hyperflare-inference",
            "number": 911,
            "status": "needs_override",
            "fetch_ref": "refs/heads/main",
            "expected_sha": flare_sha,
        },
        {
            "repo": "local-inference-lab/flashinfer",
            "number": 301,
            "status": "needs_override",
            "fetch_ref": "refs/heads/main",
            "expected_sha": fi_sha,
        },
        {
            "repo": "local-inference-lab/flashinfer",
            "number": 299,
            "status": "satisfied",
            "fetch_ref": "",
            "expected_sha": fi_sha,
        },
    ]

    workdir = tmp_path / "work"
    py_exe = tmp_path / "python"
    depends_on.apply_overrides(plan, python_exe=py_exe, workdir=workdir)

    assert len(uv_calls) == 3
    assert uv_calls[0] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(py_exe),
        "--no-deps",
        str(workdir / "local-inference-lab__flashinfer"),
    ]
    assert uv_calls[1] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(py_exe),
        "--no-deps",
        str(workdir / "NVIDIA__hyperflare-inference" / "heliopause"),
    ]
    assert uv_calls[2] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(py_exe),
        "--no-deps",
        str(workdir / "NVIDIA__hyperflare-inference"),
    ]


def test_apply_overrides_rejects_toctou_sha_mismatch(monkeypatch, tmp_path):
    flare_repo = tmp_path / "flare-upstream"
    actual_sha = _init_local_git_repo(flare_repo, subdirs=("heliopause",))

    monkeypatch.setattr(
        depends_on,
        "ALLOWED_REPOS",
        {
            "NVIDIA/hyperflare-inference": {
                "git_url": str(flare_repo),
                "install_order": ("heliopause", ""),
            },
        },
    )

    uv_calls: list[list[str]] = []
    real_run = subprocess.run

    def intercept_run(cmd, *args, **kwargs):
        if cmd and cmd[0] == "uv":
            uv_calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(depends_on.subprocess, "run", intercept_run)

    plan = [
        {
            "repo": "NVIDIA/hyperflare-inference",
            "number": 911,
            "status": "needs_override",
            "fetch_ref": "refs/heads/main",
            "expected_sha": OTHER_SHA,
        },
    ]

    with pytest.raises(RuntimeError, match="TOCTOU mismatch") as exc_info:
        depends_on.apply_overrides(plan, python_exe=tmp_path / "python", workdir=tmp_path / "work")
    assert actual_sha in str(exc_info.value)
    assert uv_calls == []
