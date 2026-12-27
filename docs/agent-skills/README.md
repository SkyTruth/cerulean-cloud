# Agent skills for external users

Skills here are packaged for organizations outside SkyTruth. Agents working in this repository do not load them; repo-local skills live in `.claude/skills`.

## cerulean-investigation

The skill uses two routes only: `curl` against the public TiPG API, or computer use on the Cerulean map.

| Path | Contents | Shipped |
|---|---|---|
| `cerulean-investigation/` | The skill: `SKILL.md` and `references/` (API, map, interpretation, v1) | yes |
| `cerulean-investigation-maintenance/` | `check_contract.py` and `expected_contract.json`: live checks of the API behavior the skill documents | no |

### Hosted publication

TiPG renders the references from this directory as a browser-readable API guide
at `https://api.cerulean.skytruth.org/guide`, for humans and automated clients.
It publishes the original Markdown at `/skills/cerulean-investigation/`. Agents
can start at `https://api.cerulean.skytruth.org/llms.txt` for the short entry guide and task links.
The service derives its entry guide's evidence rules from `SKILL.md`, serves the
Markdown references individually, and generates an installable `.tar.gz` archive
and SHA-256 discovery index at `/.well-known/agent-skills/index.json`. Artifacts
are cached per process and support ETags; no separately maintained documentation
copy or manual packaging step is needed.

The TiPG Docker build includes only this distributable skill directory from
`docs/agent-skills`. HTTP `Link` headers advertise the guide across endpoints.
The landing page's Get started section, shared HTML navigation and callout,
OGC collection metadata and OpenAPI also link to the browser guide. Feature,
CSV and tile response bodies are not rewritten. The maintenance checks are not
published.

The [v2 explorer](https://skytruth.github.io/cerulean-cloud/) runs directly from
[one HTML file](../cerulean-api-explorer.html). The [Pages workflow](../../.github/workflows/api-guide.yml)
checks explorer changes in Chrome on pull requests to `main`. It publishes the HTML and its link
preview PNG when someone runs **Publish Cerulean API explorer** from `main`. Publishing does not deploy TiPG.

### API v1

V1 is deprecated on February 15, 2027. Its endpoints stay available after that date, and no removal date is set.
The v1 instructions live in `cerulean-investigation/references/legacy-v1.md`. The browser guide
serves them at `/guide/legacy-v1`, outside the v2 task list.

### Release API v2

Merging to `main` migrates STAGING. Any later tag, including one for a hotfix, migrates PROD.
**Create no tags from the merge until the STAGING rehearsal passes.**

1. Merge, then rehearse on STAGING. Follow the [rollout and rollback steps](../../README.md#database) and
   run `check_contract.py --environment staging`.
2. Tag the release to deploy PROD.
3. Run `check_contract.py --environment production`.
4. Run the Explorer's live test on PROD: `CHROME_CHANNEL=chrome node test/cerulean-api-explorer.cjs --live-test=production`.
5. In the repository settings, check that the `github-pages` environment allows deployments from `main` only.
   Any other allowed branch can overwrite the public page.
6. Straight after, run the **Publish Cerulean API explorer** workflow from `main`. The API landing page already links to the Explorer.
7. Add the [Explorer link](https://skytruth.github.io/cerulean-cloud/) to the introduction of the root `README.md`.

### Check a deployment

```bash
python3 docs/agent-skills/cerulean-investigation-maintenance/check_contract.py --environment staging
```

Use `test`, `staging` or `production` (the default). The script uses only the Python standard library, sends about
60 sequential requests and exits with a non-zero status on the first failure. It covers:

- the collection list and the fields of every v2 collection, `public.slick_plus` and `public.source_plus`;
- the v1 screen query from the v1 guide;
- one item per populated v2 collection and the unpublished state of named areas;
- cursor pages, offset pages of a sort with ties, a POST polygon search, a null filter, a timestamp filter and a rejected parameter;
- catalogs, area matches, the screening rules, scene counts, source counts and lookup by source ID.

TEST selects a linked detection with a source ID from the first 100 public matches, because its sample has its own dates
and IDs. STAGING and production use a fixed region and week. An empty sample or missing collection fails the check.
If results change, verify the contract before updating the skill and `expected_contract.json` together.

After deploying to TEST or replacing its snapshot, run the Explorer's live test with Chrome and `playwright-core` installed.
It tests each example. Named areas can be unavailable or have no matches. The area filter runs only
when the example search returns a catalog ID. If the snapshot changes, check `testSample`
in the Explorer against the new records before changing the defaults.

```bash
CHROME_CHANNEL=chrome node test/cerulean-api-explorer.cjs --live-test
```

### Build the zip

```bash
cd docs/agent-skills && zip -r -X /tmp/cerulean-investigation.zip cerulean-investigation -x '*.DS_Store'
```
