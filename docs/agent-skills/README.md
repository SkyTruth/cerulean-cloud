# Agent skills for external users

Skills here are packaged for organizations outside SkyTruth. Agents working in this repository do not load them; repo-local skills live in `.claude/skills`.

## cerulean-investigation

The skill uses two routes only: `curl` against the public TiPG API, or computer use on the Cerulean map.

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
CSV and tile response bodies are not rewritten. The maintenance checks below
are not published.

The [v2 explorer](https://skytruth.github.io/cerulean-cloud/) runs directly from
[one HTML file](../cerulean-api-explorer.html). The [Pages workflow](../../.github/workflows/api-guide.yml)
checks explorer changes in Chrome on pull requests to `main`. After confirming that PROD serves the
required collections, run **Publish Cerulean API explorer** manually from `main`
to publish the HTML and its link preview PNG. Publishing does not deploy TiPG.

### Retiring v1

All legacy query instructions live in `cerulean-investigation/references/legacy-v1.md`.
It is packaged with the skill and intentionally absent from the v2 task list
and browser navigation. At retirement, archive it outside the distributable
directory together with the historical Colab notebook, then remove the
“Older integrations” section at the end of `SKILL.md` and the delimited
`BEGIN ARCHIVABLE V1` through `END ARCHIVABLE V1` block in the explorer.
The browser check already runs every v2 recipe with that block removed.
Update the allowlist and expected collections together when the service changes.

| Path | Contents | Shipped |
|---|---|---|
| `cerulean-investigation/` | The skill: `SKILL.md` and `references/` (API, map, interpretation) | yes |
| `cerulean-investigation-maintenance/check_contract.py`, `expected_contract.json` | Live checks of the API behavior the skill documents, plus manual map checks | no |

### Build the zip

```bash
cd docs/agent-skills && zip -r -X /tmp/cerulean-investigation.zip cerulean-investigation -x '*.DS_Store'
```

### Check a deployment

The explorer defaults to PROD. Use [the TEST link](https://skytruth.github.io/cerulean-cloud/?env=test) to try a branch deployment.
Use the header to select TEST, STAGING or PROD for requests and copyable URLs.
Reading and editing make no API calls. **Send** runs the example against the selected server.

```bash
checker=docs/agent-skills/cerulean-investigation-maintenance/check_contract.py
python3 "$checker" --environment test
python3 "$checker" --environment staging
python3 "$checker" --environment production
```

After deploying to TEST or replacing its snapshot, check the examples in the
working copy with Chrome and `playwright-core` installed. The live check presses
**Send** for each example, including optional v1 examples. It supplies the scene
download and sample boundary to the local coverage calculation. An empty result
fails the check. If the snapshot changes, check `testSample` in the Explorer
against the new records before changing the defaults.

```bash
CHROME_CHANNEL=chrome node test/cerulean-api-explorer.cjs --live-test
```

After deploying the pagination changes, run the optional HTTP benchmark with
`python3 docs/agent-skills/cerulean-investigation-maintenance/benchmark.py --environment staging`
in the test environment. It uses HTTPX and sends sequential requests. Each case
reports rows, response bytes and median and p95 times over 20 warm runs. It
compares IDs across offset and cursor pages and checks scoped exact counts.
Use `--depth 100` for a small TEST sample or if locating row 10,000 times out.
An unavailable sample is reported separately from a measured page.

The checker defaults to production for existing callers. TEST selects a linked
detection with a source ID from the first 100 public matches on that service so a sanitized
sample can use its own dates and IDs. STAGING and production
use the fixed regional check. An empty sample or missing collection fails
the check. There is no fallback to another environment.

Run this after deploying v2. The check compares the public allowlist and all v2 queryable schemas, then verifies catalogs, area matches, raw and curated membership, scene processing, visible match counts and lookup by source ID. It uses anonymous requests with `utm_medium=agentic` and `utm_source=skytruth-contract-check`. A deployment missing v2 fails at discovery. If results change, verify the contract before updating the skill and `expected_contract.json` together.
