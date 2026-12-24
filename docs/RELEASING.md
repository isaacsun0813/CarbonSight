# Releasing CarbonSight

Pushing a `v*` tag runs [`release.yml`](../.github/workflows/release.yml). A pre-release version (`a`, `b`, `rc` or `dev`) goes to TestPyPI only. A final version goes to PyPI, after the region mappings pass the strict check.

## One-time setup

1. Create PyPI and TestPyPI accounts with two-factor authentication.
2. In the repository settings, create the environments `pypi`, `testpypi` and `release-checks`, each with a required reviewer. Under **Deployment branches and tags**, limit each to tags matching `v*`. Do this before adding the publishers: otherwise an edited workflow could publish without approval.
3. On PyPI and TestPyPI, add a [pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/): project `carbonsight`, owner `isaacsun0813`, repository `CarbonSight`, workflow `release.yml`, environment `pypi` (on TestPyPI, `testpypi`). A pending publisher does not reserve the name; the first upload does.
4. Add `WATTTIME_USERNAME` and `WATTTIME_PASSWORD` as secrets of `release-checks`.
5. Only then add the repository variable `PUBLISH_ENABLED` with the value `true`. Without it nothing is uploaded. GitHub creates a missing environment with no approval rule, so check step 2 first.
6. Turn on private vulnerability reporting in the repository's security settings. The reporting link in [`SECURITY.md`](../SECURITY.md) needs it.

## Each release

1. Set `version` in `carbonsight/pyproject.toml` (the first release candidate is `1.0.0rc1`).
2. In [`CHANGELOG.md`](../CHANGELOG.md), rename "Unreleased" to the version and date. A release candidate can stay under "Unreleased".
3. For a final release, every shipped mapping needs a current verification date. Check with `carbonsight mappings validate --strict`.
4. Merge to `main` with CI passing. Before a final release, run the [live end-to-end test runbook](E2E_RUNBOOK.md) on the release candidate.
5. Tag that commit and push the tag:

   ```bash
   git switch main && git pull
   git tag v1.0.0rc1
   git push origin v1.0.0rc1
   ```

6. In the Actions run, approve the waiting jobs: `testpypi` for a pre-release; `release-checks`, then `pypi`, for a final release.
7. Check the upload in a new virtual environment. For a final release:

   ```bash
   pip install carbonsight==1.0.0
   carbonsight --version
   ```

   For a release candidate, take only CarbonSight from TestPyPI, so its dependencies still come from PyPI:

   ```bash
   pip download --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ carbonsight==1.0.0rc1
   pip install ./carbonsight-1.0.0rc1-py3-none-any.whl
   carbonsight --version
   ```

## After the first final release

Switch these from the `git+https` install line to the PyPI name:

- `README.md` and `carbonsight/README.md`
- `carbonsight/apps/cli/carbonsight_cli/AGENT_GUIDE.md`
- `LAUNCH_INSTALL` in `carbonsight/apps/cli/carbonsight_cli/setup_checks.py`
- The `launch` extra entry in `CHANGELOG.md`

## Withdrawing a release

On PyPI, open the project, then **Manage → Releases → Options → Yank**, and give a reason. Installs that pin that exact version still work; other installs skip it. PyPI never lets a version number be uploaded again, so fix the problem and release the next one.
