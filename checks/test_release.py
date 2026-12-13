"""Check the tag trigger and publication order without a live registry."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from quivers.packages import atindex, release
from quivers.packages.versions import Version

ROOT = Path(__file__).resolve().parents[1]
TAG = "v0.1.0"
TAG_REF = f"refs/tags/{TAG}"
REPOSITORY = "aaronstevenwhite/transcription_eval"
spec = importlib.util.spec_from_file_location("qvr_ci", ROOT / ".github" / "qvr-ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class TagReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        self.config = ci.read(ci.CONFIG)
        self.git("init", "-q")
        self.parent = self.commit("Previous main commit")
        self.tagged = self.commit("Release source")
        self.git("tag", "-a", TAG, "-m", "ASR 0.1.0", self.tagged)
        tip = self.commit("Next main commit")
        self.git("update-ref", "refs/remotes/origin/main", tip)
        self.git("checkout", "-q", "--detach", self.tagged)
        self.tag_object = self.git("rev-parse", TAG_REF)
        self.event = {
            "ref": TAG_REF,
            "created": True,
            "deleted": False,
            "forced": False,
            "before": "0" * 40,
            "after": self.tag_object,
        }
        self.env = {
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_EVENT_PATH": str(self.root / "event.json"),
            "GITHUB_REF": TAG_REF,
            "GITHUB_REPOSITORY": REPOSITORY,
            "GITHUB_SHA": self.tagged,
        }

    def git(self, *args, **_):
        return subprocess.check_output(
            (
                "git",
                "-c",
                "user.name=Release Test",
                "-c",
                "user.email=release-test@example.org",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "tag.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ),
            cwd=self.root,
            text=True,
        ).strip()

    def commit(self, message):
        self.git("commit", "--allow-empty", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def identity(self, *, event=None, env=None):
        Path(self.env["GITHUB_EVENT_PATH"]).write_text(
            json.dumps(self.event | (event or {})), encoding="utf-8"
        )
        with (
            patch.object(ci, "git", side_effect=self.git),
            patch.dict(os.environ, self.env | (env or {})),
        ):
            return ci.release_identity(self.config)

    def test_annotated_tag_on_main_resolves_to_the_checked_out_commit(self):
        self.assertNotEqual(self.tagged, self.tag_object)
        for after, sha in (
            (self.tag_object, self.tagged),
            (self.tagged, self.tag_object),
        ):
            with self.subTest(after=after, sha=sha):
                identity = self.identity(
                    event={"after": after}, env={"GITHUB_SHA": sha}
                )
                self.assertEqual(identity["tag"], TAG)
                self.assertEqual(identity["commit"], self.tagged)
                self.assertEqual(
                    identity["git"], f"https://github.com/{REPOSITORY}.git"
                )

    def test_rejects_other_events_updated_tags_and_mismatched_commits(self):
        cases = {
            "release event": ({}, {"GITHUB_EVENT_NAME": "release"}),
            "branch push": (
                {"ref": "refs/heads/main"},
                {"GITHUB_REF": "refs/heads/main"},
            ),
            "other tag": ({"ref": "refs/tags/v0.2.0"}, {}),
            "updated tag": ({"created": False, "before": self.parent}, {}),
            "deleted tag": ({"deleted": True}, {}),
            "force push": ({"forced": True}, {}),
            "wrong after": ({"after": self.parent}, {}),
            "wrong GitHub SHA": ({}, {"GITHUB_SHA": self.parent}),
        }
        for kind, (event, env) in cases.items():
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.identity(event=event, env=env)

    def test_rejects_tag_outside_main(self):
        self.git("update-ref", "refs/remotes/origin/main", self.parent)
        with self.assertRaises((ValueError, subprocess.CalledProcessError)):
            self.identity()


class MemoryPublisher:
    def __init__(self, writes):
        self.records = {}
        self.writes = writes

    def versions(self, name):
        return tuple(version for package, version in self.records if package == name)

    available = versions

    def version(self, name, version):
        return self.records[name, version]

    def publish(self, entry):
        self.writes.append(entry.name)
        self.records[entry.name, entry.version] = SimpleNamespace(
            uri=f"at://test/{entry.name}/{entry.version.render()}", entry=entry
        )


class PublishTest(unittest.TestCase):
    def setUp(self):
        self.config = ci.read(ci.CONFIG)
        self.identity = {
            **self.config["release"],
            "tag": TAG,
            "git": f"https://github.com/{REPOSITORY}.git",
            "commit": "a" * 40,
        }
        self.members = ci.ordered_members(
            ci.member_manifests(ROOT), self.identity["publisher"]
        )
        self.writes = []
        self.publisher = MemoryPublisher(self.writes)

    def preflight(self, actor, origin, commit, cache, *, repository, subdir, dry_run):
        self.assertTrue(dry_run)
        self.assertEqual(commit, self.identity["commit"])
        member = next(member for member in self.members if member["path"] == subdir)
        dependencies = []
        for name, ref in member["dependencies"].items():
            minimum = Version.parse(ref["version"])
            self.assertIn(minimum, self.publisher.versions(name))
            actor = ref["package"][1:].rsplit("/", 1)[0]
            dependencies.append(
                SimpleNamespace(
                    name=name,
                    package=f"at://{actor}/dev.quivers.package.package/{name}",
                    minimum=minimum,
                )
            )
        return SimpleNamespace(
            url=origin,
            commit=commit,
            subdir=subdir,
            name=member["name"],
            version=Version.parse(member["version"]),
            modules=[SimpleNamespace(path=path) for path in member["modules"]],
            dependencies=dependencies,
        ), None

    @contextmanager
    def planned_release(self):
        publisher = Mock(return_value=self.publisher)
        publisher.open.return_value = self.publisher
        with TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            output = Path(tmp) / "github-output"
            env = {
                "GITHUB_OUTPUT": str(output),
                "QVR_ATPROTO_IDENTIFIER": "fixture.example",
                "QVR_ATPROTO_APP_PASSWORD": "fixture",
            }
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(ci, "release_identity", return_value=self.identity),
                patch.object(ci, "require_main_ci"),
                patch.object(ci, "check_workspace_tool"),
                patch.object(
                    ci,
                    "install_as_consumer",
                    side_effect=lambda *_: self.writes.append("install"),
                ),
                patch.object(
                    ci,
                    "workspace_command",
                    side_effect=lambda _, *args: self.writes.append(
                        ("workspace", args)
                    ),
                ),
                patch.object(
                    atindex, "connect_repository", return_value=self.publisher
                ),
                patch.object(
                    atindex, "connect_owned_repository", return_value=self.publisher
                ) as connect_owned,
                patch.object(atindex, "Publisher", publisher),
                patch.object(release, "publish_record", side_effect=self.preflight),
            ):
                ci.plan(self.config, plan)
                digest = sha256(plan.read_bytes()).hexdigest()
                self.assertEqual(
                    output.read_text(encoding="utf-8"), f"sha256={digest}\n"
                )
                os.environ["QVR_PUBLICATION_PLAN_SHA256"] = digest
                yield plan, connect_owned

    def test_plan_and_publish_in_dependency_order_then_reuse_member_records(self):
        final = ["install", ("workspace", ("--dry-run",)), ("workspace", ())]
        with self.planned_release() as (plan, _):
            members = json.loads(plan.read_bytes())["members"]
            self.assertEqual(
                [member["name"] for member in members],
                ["transcription_eval", "asr_simulations"],
            )
            self.assertEqual(
                members[1]["dependencies"]["transcription_eval"],
                {
                    "package": f"@{self.identity['publisher']}/transcription_eval",
                    "version": "0.1.0",
                },
            )
            ci.publish(self.config, plan)
            self.assertEqual(
                self.writes, ["transcription_eval", "asr_simulations", *final]
            )
            self.assertEqual(len(self.publisher.records), 2)
            self.writes.clear()
            ci.publish(self.config, plan)
            self.assertEqual(self.writes, final)

    def test_requires_both_main_source_jobs_on_the_release_commit(self):
        commit = self.identity["commit"]
        run = {
            "id": 1,
            "head_sha": commit,
            "head_branch": "main",
            "event": "push",
            "status": "completed",
            "conclusion": "success",
        }
        jobs = [
            {
                "name": f"Check literate sources ({system})",
                "head_sha": commit,
                "conclusion": "success",
                "steps": [
                    {
                        "name": "Run python .github/qvr-ci.py source",
                        "conclusion": "success",
                    }
                ],
            }
            for system in ("ubuntu-latest", "macos-15")
        ]
        replies = [
            {"private": False},
            {"workflow_runs": [run]},
            {"jobs": jobs},
        ]
        with patch.object(ci, "github_api", side_effect=replies):
            ci.require_main_ci(self.identity)
        with (
            patch.object(
                ci, "github_api", side_effect=[*replies[:2], {"jobs": jobs[:1]}]
            ),
            self.assertRaisesRegex(ValueError, "Both source checks"),
        ):
            ci.require_main_ci(self.identity)
        with (
            patch.object(
                ci,
                "github_api",
                side_effect=[
                    replies[0],
                    {"workflow_runs": [{**run, "head_sha": "b" * 40}]},
                ],
            ),
            self.assertRaisesRegex(ValueError, "Both source checks"),
        ):
            ci.require_main_ci(self.identity)

    def test_refuses_bad_digest_or_plan_content_before_opening_publisher(self):
        with self.planned_release() as (plan, connect_owned):
            os.environ["QVR_PUBLICATION_PLAN_SHA256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "approved plan"):
                ci.publish(self.config, plan)

            stale = json.loads(plan.read_bytes())
            stale["identity"]["commit"] = "b" * 40
            modified = json.dumps(stale).encode()
            plan.write_bytes(modified)
            os.environ["QVR_PUBLICATION_PLAN_SHA256"] = sha256(modified).hexdigest()
            with self.assertRaisesRegex(ValueError, "approved plan"):
                ci.publish(self.config, plan)

            connect_owned.assert_not_called()
            self.assertEqual(self.writes, [])
            self.assertEqual(self.publisher.records, {})


if __name__ == "__main__":
    unittest.main()
