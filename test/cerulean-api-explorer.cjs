// Offline by default. Pass --live-test after a TEST deployment or snapshot change,
// or --live-test=production (or staging) to run that server's examples before publishing.
const assert = require("node:assert/strict")
const fs = require("node:fs")
const { pathToFileURL } = require("node:url")
const { chromium } = require("playwright-core")
const html = fs.readFileSync("docs/cerulean-api-explorer.html", "utf8")
const testOrigin = "https://cerulean-cloud-test-cr-tipg-734798842681.europe-west1.run.app"
const stagingOrigin = "https://cerulean-cloud-staging-cr-tipg-734798842681.europe-west1.run.app"
const productionOrigin = "https://api.cerulean.skytruth.org"
const origins = { test: testOrigin, staging: stagingOrigin, production: productionOrigin }
const contract = JSON.parse(
  fs.readFileSync("docs/agent-skills/cerulean-investigation-maintenance/expected_contract.json", "utf8"),
)
// Item parameters that cloud_run_tipg/handler.py accepts besides collection fields.
const controls = new Set(("f ids datetime bbox properties filter filter-lang geom-column datetime-column " +
  "limit offset bbox-only simplify sortby count cursor").split(" "))
const special = {
  q: ["api.area_catalog"],
  area_id: ["api.curated_slicks", "api.area_associations"],
  source_type: ["api.curated_slicks"],
  source_ext_id: ["api.curated_slicks"],
}

// Mocked replies accept any query, so compare every name with the published contract.
function checkFields(key, urls, code = "") {
  const known = new Set()
  let complete = true
  for (const url of urls) {
    const collection = url.pathname.split("/")[2]
    const columns = contract.queryables[collection]
    // The contract has no field list for the v1 area and scene tables.
    if (!columns) {
      assert(collection.startsWith("public."), collection)
      complete = false
      continue
    }
    columns.forEach(name => known.add(name))
    const params = url.searchParams
    for (const name of params.keys())
      assert(name.startsWith("utm_") || controls.has(name) || columns.includes(name) ||
        special[name]?.includes(collection), `${key}: ${collection} has no parameter ${name}`)
    const list = name => params.get(name)?.split(",") ?? []
    // CQL2 keywords and functions are uppercase in the examples. Field names are lowercase.
    const filter = params.get("filter")?.replace(/'[^']*'/g, "").match(/\b[a-z]\w*/g) ?? []
    for (const name of [...list("properties"), ...list("sortby").map(s => s.replace(/^-/, "")),
      ...list("datetime-column"), ...filter])
      assert(columns.includes(name), `${key}: ${collection} has no field ${name}`)
  }
  if (!complete) return
  const added = [...code.matchAll(/\bp\.(\w+) = /g)].map(match => match[1])
  for (const [, name] of code.matchAll(/\b(?:p|m|match|properties)\.(\w+)/g))
    assert(known.has(name) || added.includes(name), `${key}: no field ${name} in the example's collections`)
}

async function checkSnapshot(browser, env) {
  assert(Object.hasOwn(origins, env), "Use --live-test=test, staging or production.")
  const page = await browser.newPage()
  await page.route(/^https?:/, route =>
    new URL(route.request().url()).origin === origins[env] ? route.continue() : route.abort())
  await page.goto(pathToFileURL("docs/cerulean-api-explorer.html").href + "?env=" + env)
  assert.equal(await page.inputValue("#environment"), env)
  await page.click("#retired summary")
  await page.click("#enable")
  const failures = []
  const checked = new Set()
  let scenes, areaId
  for (const lab of await page.locator(".lab[data-examples]").all()) {
    const keys = (await lab.getAttribute("data-examples")).split(" ")
    const ui = name => lab.locator('[data-ui="' + name + '"]')
    for (const key of keys) {
      try {
        checked.add(key)
        if (await lab.isHidden()) await page.locator(`.lesson[data-examples="${key}"] summary`).first().press("Enter")
        if (keys.length > 1) await ui("choices").locator("select").selectOption(key)
        if (key === "byArea") {
          if (!areaId) {
            assert.equal(await lab.getByLabel("Area IDs").inputValue(), "")
            continue
          }
          await lab.getByLabel("Area IDs").fill(areaId)
        }
        if (key === "inventory") {
          // Supply both required files, using the preceding live scene download.
          const boundary = await page.evaluate(() => box(sample().bounds))
          for (const [name, value] of Object.entries({ boundary, inventory: scenes })) {
            await page.locator(`input[data-ui="${name}"]`).setInputFiles({
              name: name + ".geojson", mimeType: "application/geo+json",
              buffer: Buffer.from(JSON.stringify(value)),
            })
          }
        }
        await ui("send").click()
        await lab.locator(':scope:is([data-state="complete"],[data-state="error"])').waitFor({state: "attached"})
        assert.equal(await lab.getAttribute("data-state"), "complete", await ui("status").innerText())
        await ui("views").selectOption("JSON")
        const data = JSON.parse(await ui("viewport").innerText())
        if (key === "observations") scenes = data
        if (key === "places") areaId = data.features[0]?.id
        // Named areas can be unpublished or have no matches in the sample week.
        if (["areaTypes", "places", "byArea", "memberships"].includes(key)) {
          assert(Array.isArray(data.features))
          continue
        }
        const count = key === "dark" ? data.reduce((sum, group) => sum + group.count, 0)
          : key === "notebook" ? data.scored + data.provisional
          : data.features?.length ?? data.length ?? data.total ?? data.selected ?? data.scenes_sampled_inside
        // The PROD sample week has no DARK matches, so its v1 groups are all empty.
        if (key !== "dark" || env === "test") assert(count > 0, "No matching records")
        if (key === "scene" || key === "batch") assert(count >= 2)
        if (key === "empty") assert(data.features.every(f => f.properties.raw_detection_count === 0))
        if (key === "raw") {
          assert.equal(data.features[0].properties.is_curated, false)
          assert(data.features[0].properties.curation_exclusion_reason)
        }
        console.log(key, count)
      } catch (err) {
        failures.push(key + " — " + err.message)
      }
    }
  }
  assert.equal(checked.size, 40)
  assert.deepEqual(failures, [])
  console.log("Checked " + checked.size + " examples on " + env.toUpperCase() + (areaId ? "." : " (no sample area to filter)."))
}

async function check(browser) {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 } })
  page.setDefaultTimeout(8000)
  const errors = [],
    requests = []
  page.on("pageerror", (err) => errors.push(err.message))
  // Fixed HTTP responses for UI tests. Let the API integration suite check filtering.
  const slicks = [
    [[15.70,37.70], [15.80,37.72], [15.82,37.70], [15.70,37.70]],
    [[12.1,37.1], [12.2,37.1], [12.2,37.2], [12.1,37.1]],
    [[13.1,36.6], [13.2,36.6], [13.2,36.7], [13.1,36.6]],
  ].map((ring, i) => ({
    type: "Feature", id: 42 + i, geometry: { type: "Polygon", coordinates: [ring] },
    properties: { id: 42 + i, scene_id: "SCENE", source_count: 0, area_m2: 100000 },
  }))
  const collection = (features, numberMatched = null) => ({
    type: "FeatureCollection", numberReturned: features.length, numberMatched, features, links: [],
  })
  const one = properties => collection([{ ...slicks[0], properties }])
  const nextPage = {
    ...collection([slicks[0]]), links: [{rel: "next", href: "?offset=1"}],
  }
  const when = "2026-08-19T14:24:15.123456Z"
  const reviewed = collection([{ ...slicks[0], properties: {
    classification: "ANTHRO", source_count: 2, updated_at: when,
  }}])
  const evidence = collection([
    { ...slicks[0], id: 51, properties: { slick_id: 42, updated_at: when,
      source_type: "INFRA", source_ext_id: "77", source_verified: true, source_score: -1 } },
    { ...slicks[1], id: 52, properties: { slick_id: 42, updated_at: when,
      source_type: "DARK", source_ext_id: "50", source_verified: null, source_score: 0.3 } },
  ])
  const hundred = Array.from({ length: 100 }, (_, i) => ({
    ...slicks[0], id: i + 1, properties: { ...slicks[0].properties, id: i + 1 },
  }))
  const page100 = { ...collection(hundred, 101), links: [{ rel: "next", href: "?cursor=100" }] }
  const headerPage = collection([slicks[0]])
  const replies = []
  await page.route("https://**/*", route => {
    const url = new URL(route.request().url())
    requests.push(url)
    const post = url.pathname.endsWith("/search")
    assert.equal(route.request().method(), post ? "POST" : "GET")
    if (post) {
      assert.equal(route.request().headers()["content-type"], "application/json")
      url.body = route.request().postData()
    }
    const headers = { "Access-Control-Allow-Origin": "*", "Access-Control-Expose-Headers": "Link" }
    const json = replies.shift() ?? collection([])
    if (json === nextPage || json === headerPage) headers.Link = '<?cursor=42>; rel="next"'
    return route.fulfill({ headers, status: json.status ?? (json.detail ? 404 : 200), json })
  })
  await page.route("https://explorer.test/**", (route) => {
    const v2 = html.replace(/<!-- BEGIN ARCHIVABLE V1 -->[\s\S]*?<!-- END ARCHIVABLE V1 -->/, "")
    return route.fulfill({
      contentType: "text/html",
      body: new URL(route.request().url()).pathname === "/v2" ? v2 : html,
    })
  })
  const ui = (lab, name) => lab.locator(`[data-ui="${name}"]`)
  const example = key => page.locator('.lab[data-examples="' + key + '"]')
  const lesson = key => page.locator('.lesson[data-examples="' + key + '"] > details > summary')
  const downloads = lab => ui(lab, "downloads").locator("summary")
  const waitForRun = async (lab, state = "complete") => {
    await lab.locator(`:scope[data-state="${state}"]`).waitFor({ state: "attached" })
  }
  // Replay each copyable program in a blank browser context with only the recorded HTTP replies.
  const blank = await browser.newPage()
  await blank.route("**/*", route => route.abort())
  async function replay(lab, key, output) {
    const download = page.waitForEvent("download")
    await downloads(lab).click()
    await ui(lab, "log").click()
    assert(await ui(lab, "log").isHidden())
    const log = JSON.parse(fs.readFileSync(await (await download).path(), "utf8"))
    const main = await ui(lab, "code").inputValue()
    const helpers = await ui(lab, "helperCode").inputValue()
    assert(main.split("\n").length <= 20, key + " should keep the query short")
    assert.doesNotMatch(main, /function (readPages|intersects|coverage)\(/, key)
    assert.equal(await ui(lab, "helpers").isVisible(), !!helpers, key)
    assert(await ui(lab, "helperCode").isHidden(), key)
    assert.equal(log.code, helpers ? main + "\n\n" + helpers : main, key)
    await ui(lab, "copy").click()
    assert.equal(await page.evaluate(() => window.copied), log.code, key)
    // Replay rolling windows at the exact time the worker built the first URL.
    if (log.code.includes("new Date()")) {
      const end = new URL(log.requests[0].url).searchParams.get("datetime").split("/")[1]
      await blank.clock.setFixedTime(new Date(end))
    }
    const actual = await blank.evaluate(async ({code, requests}) => {
      let result, index = 0
      const fetch = async (url, options) => {
        const req = requests[index++]
        if (String(url) !== req.url) throw Error("Edited URL differs from the request")
        if ((options?.method ?? "GET") !== req.method || options?.body !== req.body)
          throw Error("Method or body differs from the request")
        return new Response(req.raw, { headers: req.link ? { Link: req.link } : {} })
      }
      const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor
      await new AsyncFunction("fetch", "console", code)(fetch, { log: value => { result = value } })
      return JSON.parse(JSON.stringify({ result, index }))
    }, log)
    assert.equal(actual.index, log.requests.length, key)
    assert.deepEqual(actual.result, output, key)
  }
  async function inspect(lab, key) {
    if (key === "inventory") return // Exercised with user-supplied files below.
    if (key === "byArea" || key === "structure") {
      const before = requests.length
      await lab.locator(".example-input input").fill("")
      await ui(lab, "send").click()
      assert.equal(requests.length, before)
      if (key === "byArea") {
        await lab.getByLabel("Area IDs").fill("326")
        await ui(lab, "send").click()
        assert.equal(requests.length, before)
      }
      await lab.locator(".example-input input").fill(key === "byArea" ? "EEZ:5677,MPA:2628" : "site-9")
    }
    if (key === "linked") {
      const editor = ui(lab, "code")
      await editor.fill((await editor.inputValue()).replace('// area_id: ""', 'area_id: "EEZ:5677,MPA:2628"'))
      await lab.getByLabel("Vessel MMSI").fill("000000013")
    }
    if (key === "origins" || key === "support") replies.push(reviewed, evidence)
    if (key === "byArea" || key === "export") replies.push(page100, collection([
      { ...slicks[0], id: 101, properties: { ...slicks[0].properties, id: 101 } },
    ], 101))
    if (["scene", "allTypes", "dark"].includes(key)) replies.push(collection([slicks[0]]))
    if (key === "recent") replies.push(collection([
      { ...slicks[0], properties: { classification: "ANTHRO", max_source_score: -0.723 } },
      { ...slicks[1], properties: { classification: "AMBIGUOUS", max_source_score: 0.104 } },
      { ...slicks[2], properties: { classification: null, max_source_score: null, geometric_slick_potential: 0.9 } },
      // Verified matches qualify these two, with a low score and with none.
      { ...slicks[0], id: 45, properties: { classification: null, max_source_score: -0.5, geometric_slick_potential: 0.9 } },
      { ...slicks[0], id: 46, properties: { classification: null, max_source_score: null, geometric_slick_potential: 0.2,
        vessel_analysis: "not_recorded" } },
    ]))
    if (key === "raw" || key === "screen") replies.push(one({ is_curated: false, curation_exclusion_reason: "inactive" }))
    if (key === "count" || key === "size") replies.push(collection([slicks[0]], 17))
    if (key === "size") replies.push(collection([slicks[0]], 4))
    if (key === "observations") replies.push({ ...nextPage }, collection([slicks[1]]))
    if (key === "search") replies.push(nextPage, collection([slicks[1]]))
    if (key === "polygon") replies.push(
      nextPage,
      { ...collection([slicks[1]]), links: [{ rel: "next", href: "?cursor=42&offset=1" }] },
      collection([slicks[2]]),
    )
    if (key === "membership" || key === "areaCoverage")
      replies.push(one({ aoi_id: 42 }), collection([slicks[0]]))
    const start = requests.length
    await ui(lab, "send").click()
    await waitForRun(lab)
    assert.equal(replies.length, 0, key)
    assert(requests.length > start, key)
    checkFields(key, requests.slice(start),
      await ui(lab, "code").inputValue() + await ui(lab, "helperCode").inputValue())
    const first = requests[start]
    if (key === "search") {
      assert.equal(first.pathname, "/collections/api.curated_slicks/search")
      assert(!first.searchParams.has("intersects"))
      assert.equal(JSON.parse(first.body).intersects.type, "Polygon")
      assert.equal(requests[start + 1].body, first.body)
      await ui(lab, "summary").click()
      await ui(lab, "copyUrl").click()
      const curl = await page.evaluate(() => window.copied)
      assert(curl.includes(first.href) && curl.includes(first.body))
    }
    if (key === "polygon") {
      assert.equal(first.searchParams.has("bbox"), false)
      assert.equal(first.searchParams.get("filter"), "S_INTERSECTS(geometry,POLYGON((48.7 28.1,49 28.1,48.7 28.4,48.7 28.1)))")
      assert.equal(requests[start + 1].searchParams.get("filter"), first.searchParams.get("filter"))
      assert.equal(await ui(lab, "urlSize").textContent(), Buffer.byteLength(first.href).toLocaleString("en-US"))
    }
    if (key === "areaTypes") assert.match(await ui(lab, "viewport").innerText(), /No named area types/)
    if (key === "byArea") assert.equal(first.searchParams.get("area_id"), "EEZ:5677,MPA:2628")
    if (key === "review") assert.equal(first.searchParams.get("classification"), "ANTHRO")
    if (key === "linked") {
      assert.equal(first.pathname, "/collections/api.curated_slicks/items")
      assert.equal(first.searchParams.get("source_type"), "VESSEL")
      assert.equal(first.searchParams.get("source_ext_id"), "000000013")
      assert.equal(first.searchParams.get("area_id"), "EEZ:5677,MPA:2628")
    }
    if (key === "structure") assert.equal(first.searchParams.get("source_ext_id"), "site-9")
    if (key === "screen") {
      assert.equal(first.pathname, "/collections/api.raw_detections/items")
      assert.match(first.searchParams.get("properties"), /is_curated,curation_exclusion_reason/)
    }
    assert.equal(await lab.getAttribute("data-active"), key)
    await ui(lab, "views").selectOption("JSON")
    const output = JSON.parse(await ui(lab, "viewport").innerText())
    assert(output, key)
    await replay(lab, key, output)
    if (key === "origins") {
      assert.equal(output[0].possible_origin, "Uncertain")
      // Servers that predate vessel_analysis leave the field out.
      assert.equal(output[0].vessels, "unknown, vessel_analysis not returned")
      assert.deepEqual(output[0].positive_public_types, ["DARK"])
      assert.deepEqual(output[0].verified_matches, [
        {id: 51, source_type: "INFRA", source_ext_id: "77", source_score: -1},
      ])
    }
    if (key === "support") assert.deepEqual(output,
      [{types: "DARK", vessels: "unknown, vessel_analysis not returned", count: 1, ids: [42]}])
    if (key === "byArea" || key === "export") {
      assert.equal(first.searchParams.get("limit"), "100")
      assert.equal(requests.length - start, 2)
      assert.equal(requests[start + 1].searchParams.get("cursor"), "100")
      if (key === "byArea") assert.equal(requests[start + 1].searchParams.get("area_id"), "EEZ:5677,MPA:2628")
      if (key === "export") assert.equal(output.features.at(-1).properties.area_km2, 0.1)
      assert.equal(output.features.length, 101)
      const saved = page.waitForEvent("download")
      await downloads(lab).click()
      assert(await ui(lab, "partial").isHidden())
      await ui(lab, "csv").click()
      const file = await saved
      assert.doesNotMatch(file.suggestedFilename(), /partial/)
      assert.equal(fs.readFileSync(await file.path(), "utf8").split("\r\n").length, 102)
    }
    if (key === "size") {
      assert.deepEqual(output, { all: 17, above_km2: 3, selected: 4 })
      assert.equal(await ui(lab, "paint").locator("[data-key=filter]").getAttribute("data-group"), "filters")
    }
    if (key === "count") assert.deepEqual(output, { total: 17, received: 1 })
    if (key === "recent") {
      assert.deepEqual(output.map(r => r.basis), ["human review", "match", "shape", "match", "match"])
      assert.equal(output[4].vessel_analysis, "not_recorded")
    }
    if (key === "screen") assert.equal(output.features[0].properties.curation_exclusion_reason, "inactive")
    if (["observations", "polygon", "search"].includes(key)) {
      assert.deepEqual(output.features.map(f => f.id), key === "polygon" ? [42, 43, 44] : [42, 43])
      const next = requests[start + 1].searchParams
      if (key === "polygon" || key === "search") assert.equal(next.get("cursor"), "42")
      else assert.equal(next.get("offset"), "1")
      if (key === "polygon") {
        const fallback = requests[start + 2].searchParams
        assert.equal(fallback.get("cursor"), "42")
        assert.equal(fallback.get("offset"), "1")
        assert.equal(fallback.get("filter"), first.searchParams.get("filter"))
      }
    }
    await ui(lab, "views").selectOption("Requests")
    for (const text of await lab.locator(".request code").allTextContents()) {
      const params = new URL(text).searchParams
      if (key === "count" || key === "size") assert.equal(params.get("count"), "exact")
      if (params.has("bbox")) assert.notEqual(params.get("geom-column"), "none", key)
    }
    if (!(await page.locator("#retired").count())) {
      for (const url of await lab.locator(".request code").allTextContents())
        assert.match(url, /\/collections\/api\./)
    }
  }
  async function expectLive(lab, target = "TEST") {
    await waitForRun(lab, "ready")
    assert.equal(await ui(lab, "status").innerText(), target + " · ready")
    assert.equal(await ui(lab, "urlBar").isVisible(), false)
  }
  await page.addInitScript(() => Object.defineProperty(navigator, "clipboard", {
    value: { writeText: async text => { window.copied = text } },
  }))
  await page.goto("https://explorer.test/v2")
  const quick = page.locator("#quickstart .lab")
  assert.equal(await page.inputValue("#environment"), "production")
  assert.equal(await page.innerText("#baseUrl"), productionOrigin)
  await expectLive(quick, "PRODUCTION")
  const productionSnippet = await page.textContent("#snippet")
  assert(await page.isEnabled("#copySnippet"))
  assert.equal(await page.locator('[data-ui="modes"]').count(), 0)
  assert.match(await ui(quick, "viewport").innerText(), /Press Send/)
  assert.equal(requests.length, 0)
  await page.keyboard.press(browser.browserType().name() === "webkit" ? "Alt+Tab" : "Tab")
  assert(await page.locator(".skip").evaluate(el => document.activeElement === el))
  await page.keyboard.press("Enter")
  assert(await page.locator("#overview").evaluate(el => document.activeElement === el))
  // The public page never mentions the other servers. A link with ?env= shows the selector.
  assert(await page.locator("#environment").isHidden())
  assert.doesNotMatch(await page.evaluate(() => {
    const copy = document.body.cloneNode(true)
    copy.querySelectorAll("script, template, #environment").forEach(el => el.remove())
    return copy.textContent + JSON.stringify([examples, fields, lineNotes])
  }), /\bTEST\b|\bSTAGING\b/)
  await page.goto("https://explorer.test/v2?env=production")
  assert(await page.locator("#quickstart [data-review]").isVisible())
  await page.selectOption("#environment", "staging")
  await expectLive(quick, "STAGING")
  const stagingSnippet = await page.textContent("#snippet")
  assert.equal(requests.length, 0)
  replies.push(collection(slicks))
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(stagingSnippet, `curl -fsS "${requests[0].href}"`)
  assert.equal(productionSnippet, stagingSnippet.replace(stagingOrigin, productionOrigin))
  const first = await ui(quick, "code").inputValue()
  assert.match(first, /new URLSearchParams\(/)
  assert.match(first, /await fetch\(url\)/)
  assert.match(first, /url\.pathname = "\/collections\/api.curated_slicks\/items"/)
  const paint = ui(quick, "paint")
  const notes = await paint.locator("[data-key]").evaluateAll(lines => lines.map(line => line.dataset.key))
  assert.deepEqual(notes, [
    "server", "path", "search", "bbox", "datetime", "start", "end", "bbox-only",
    "limit", "sortby", "f", "utm_medium", "utm_source", "fetch", "check", "json", "log",
  ])
  const groups = ["Collection", "Filters", "Result options", "Project tags"]
  const labels = { bbox: "filters", datetime: "filters", "bbox-only": "results", limit: "results",
    sortby: "results", f: "results", utm_medium: "tags", utm_source: "tags" }
  assert.deepEqual(await page.locator("#requestGroups dt").allTextContents(), groups)
  assert.deepEqual(await quick.locator(".request-url .group-name").allTextContents(), groups)
  assert.deepEqual(await page.locator("#parameters [scope=rowgroup]").allTextContents(), groups.slice(1))
  assert.equal(await page.locator("#collections code[data-group=collection]").count(), 9)
  assert.equal(await paint.locator('[data-key="path"]').getAttribute("data-group"), "collection")
  for (const [param, group] of Object.entries(labels)) {
    assert.equal(await paint.locator(`[data-key="${param}"]`).getAttribute("data-group"), group, param)
    assert.equal(await ui(quick, "parts").locator(`[data-param="${param}"]`).getAttribute("data-group"), group, param)
  }
  assert(!first.includes("Shape detail"))
  assert.match(await ui(quick, "parts").innerText(), /West, south, east, north/)
  const bboxLine = paint.locator('[data-key="bbox"]')
  assert.match(await bboxLine.evaluate(el => getComputedStyle(el, "::after").content), /Map area/)
  await ui(quick, "code").evaluate(el => {
    el.focus()
    el.setSelectionRange(el.value.indexOf("bbox:"), el.value.indexOf("bbox:"))
  })
  await ui(quick, "code").press("ArrowRight")
  assert.match(await ui(quick, "help").innerText(), /^Filters · West, south, east, north/)
  assert.equal(await ui(quick, "parts").locator(".related").getAttribute("data-param"), "bbox")
  // A long bounding box may wrap onto a second visual line.
  for (let i = 0; i < 2; i++) {
    await ui(quick, "code").press("ArrowDown")
    if (await ui(quick, "code").evaluate(el => el.selectionStart >= el.value.indexOf("datetime:"))) break
  }
  assert.match(await ui(quick, "help").innerText(), /UTC/)
  await ui(quick, "code").blur()
  assert.equal(requests.length, 1)
  const withParam = (code, param) => code.replace('  f: "geojson",', `  ${param},\n  f: "geojson",`)
  await ui(quick, "copy").click()
  assert.equal(await page.evaluate(() => window.copied), first)
  assert.equal(await page.title(), "Cerulean API v2 · Documentation")
  assert.doesNotMatch(html, /DRAFT, DO NOT USE|noindex/i)
  // Link crawlers only see the initial HTML. Keep card metadata ahead of the inline assets.
  const head = html.split('<link rel="icon"')[0]
  const preview = fs.readFileSync("docs/cerulean-api-preview.png")
  assert.equal(preview.subarray(0, 8).toString("hex"), "89504e470d0a1a0a")
  for (const [key, value] of Object.entries({
    title: "Cerulean API v2 · Interactive guide",
    image: "https://skytruth.github.io/cerulean-cloud/cerulean-api-preview.png",
    "image:width": preview.readUInt32BE(16),
    "image:height": preview.readUInt32BE(20),
  })) assert(head.includes(`property="og:${key}" content="${value}"`))
  // The standalone guide should load its typeface offline and follow the same theme as Cerulean.
  await page.evaluate(() => document.fonts.ready)
  assert.match(await page.locator("body").evaluate((el) => getComputedStyle(el).fontFamily), /^Roboto/)
  assert.deepEqual(
    await page.evaluate(() =>
      [...document.fonts]
        .filter((f) => f.family === "Roboto" && f.status === "loaded")
        .map((f) => f.weight)
        .sort(),
    ),
    ["400", "500", "700"],
  )
  const logo = page.locator('header use[href="#wordmark"]:visible')
  const footprint = quick.locator(".footprint").first()
  for (const [colorScheme, ink, slick] of [
    ["dark", "rgb(255, 255, 255)", "rgb(255, 163, 0)"],
    ["light", "rgb(0, 0, 0)", "rgb(230, 102, 0)"],
  ]) {
    await page.emulateMedia({ colorScheme })
    await logo.waitFor()
    assert.equal(await logo.evaluate((el) => getComputedStyle(el).fill), ink)
    assert.equal(await footprint.evaluate((el) => getComputedStyle(el).fill), slick)
    const colors = await page.locator("#requestGroups dt").evaluateAll(els => els.map(el => getComputedStyle(el).color))
    assert.equal(new Set(colors).size, 4)
    assert.deepEqual(await quick.locator(".request-url .group-name").evaluateAll(els =>
      els.map(el => getComputedStyle(el).color)), colors)
    // Links need 4.5:1 on a panel. Flatten its translucent fill onto the page first.
    const contrast = await page.locator("#interpretation aside").evaluate(el => {
      const context = Object.assign(document.createElement("canvas"), {width: 1, height: 1}).getContext("2d")
      const luminance = colors => {
        for (const color of colors) {
          context.fillStyle = color
          context.fillRect(0, 0, 1, 1)
        }
        const [r, g, b] = [...context.getImageData(0, 0, 1, 1).data].map(v => ((v / 255 + 0.055) / 1.055) ** 2.4)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
      }
      const panel = [document.body, el].map(node => getComputedStyle(node).backgroundColor)
      const pair = [luminance(panel), luminance([getComputedStyle(el.querySelector("a")).color])]
      return Math.max(...pair) / Math.min(...pair)
    })
    assert(contrast >= 4.5, `${colorScheme} link contrast ${contrast.toFixed(2)}`)
  }
  const hero = page.locator(".hero > svg")
  assert.equal(await page.locator(".use-bounds, .hero button, .hero circle").count(), 0)
  assert.equal(await hero.locator("path").count(), 31)
  const fixed = await hero.getAttribute("viewBox")
  await hero.dblclick()
  await hero.dispatchEvent("wheel", { ctrlKey: true, deltaY: 100 })
  assert.equal(await hero.getAttribute("viewBox"), fixed)
  const urlHelp = page.getByRole("heading", { name: "Where does the URL come from?" })
  assert.equal(await urlHelp.evaluate((el) => el.closest("section").id), "requests")
  for (const [y, width] of [
    [0, 96],
    [80, 80.5],
    [160, 65],
    [0, 96],
  ]) {
    await page.evaluate((y) => window.scrollTo(0, y), y)
    await page.waitForFunction(
      (width) => Math.abs(document.querySelector(".brand svg").getBoundingClientRect().width - width) < 0.1,
      width,
    )
  }
  assert.equal(await quick.locator(".shape:visible").count(), slicks.length)
  assert.equal(await quick.locator(".center:visible").count(), 0)
  const url = new URL(await ui(quick, "url").textContent())
  assert.equal(
    url.origin + url.pathname,
    stagingOrigin + "/collections/api.curated_slicks/items",
  )
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    bbox: "11.6,35.55,17.25,39.1",
    datetime: "2025-05-01T00:00:00Z/2025-05-08T00:00:00Z",
    "bbox-only": "false",
    f: "geojson",
    limit: "100",
    sortby: "id",
    utm_medium: "api-guide",
    utm_source: "unidentified-api-user",
  })
  // Presentation must keep the actual order, all tags and the exact URL copied by clients.
  assert.equal(await ui(quick, "address").innerText(), url.origin + url.pathname)
  assert.deepEqual(await ui(quick, "parts").locator("[data-param]").evaluateAll(rows =>
    rows.map(row => [row.dataset.param, row.querySelector("code:last-of-type").textContent])
  ), [...url.searchParams])
  assert.equal(await page.textContent("#requests .endpoint code"),
    url.origin + url.pathname + "?ids=4111397&f=geojson&utm_medium=api-guide&utm_source=coast-watch")
  assert.equal(await page.textContent("#snippet"), `curl -fsS "${url.href}"`)
  assert.equal(await page.locator("#snippet [data-group=tags]").count(), 2)
  assert.match(await ui(quick, "parts").innerText(), /11.6,35.55,17.25,39.1/)
  await ui(quick, "copyUrl").click()
  assert.equal(await page.evaluate(() => window.copied), url.href)
  await ui(quick, "summary").click()
  assert(await ui(quick, "parts").isHidden())
  await ui(quick, "views").selectOption("Requests")
  assert.equal(await quick.locator(".request code").innerText(), url.href)
  await ui(quick, "views").selectOption("Map")
  const map = quick.locator(".chart > svg")
  const viewBox = async () => (await map.getAttribute("viewBox")).split(" ").map(Number)
  const initial = await viewBox()
  await quick.getByRole("button", { name: "Zoom in", exact: true }).click()
  assert(Math.abs((await viewBox())[2] / initial[2] - Math.SQRT1_2) < 0.001)
  const afterZoom = await viewBox()
  await map.dispatchEvent("wheel", { ctrlKey: true, deltaY: 100 })
  assert(Math.abs((await viewBox())[2] / afterZoom[2] - Math.exp(0.11)) < 0.001)
  await map.press("ArrowRight")
  const beforePan = await viewBox()
  const rect = await map.boundingBox()
  assert(Math.abs(rect.height - rect.width) <= 1)
  assert.match(await quick.locator(".map-scale").innerText(), /km$/)
  await page.mouse.move(rect.x + 100, rect.y + 80)
  await page.mouse.down()
  await page.mouse.move(rect.x + 155, rect.y + 85, { steps: 4 })
  await page.mouse.up()
  assert((await viewBox())[0] < beforePan[0])
  await quick.getByRole("button", { name: "Fit map" }).click()
  assert.deepEqual(await viewBox(), initial)
  for (let i = 0; i < 5; ++i) await map.press("-")
  assert.equal(await quick.locator(".center:visible").count(), slicks.length)
  assert.equal(await quick.locator(".shape:visible").count(), 0)
  await map.press("Home")
  assert.equal(await quick.locator(".center:visible").count(), 0)
  await quick.locator('[data-point="2"]').click()
  assert.match(await quick.locator(".readout").innerText(), /44/)
  await quick.locator('[data-point="2"]').press("ArrowLeft")
  assert.match(await quick.locator(".readout").innerText(), /43/)
  assert.equal(await quick.locator('[data-point][tabindex="0"]').count(), 1)
  await quick.locator('[data-point="0"]').press("Enter")
  await ui(quick, "locate").click()
  assert((await viewBox())[2] < initial[2] / 5)
  await ui(quick, "nextPoint").click()
  assert.match(await quick.locator(".readout").innerText(), /43/)
  const editor = ui(quick, "code")
  const boxes = quick.getByRole("checkbox", { name: "Fast boxes" })
  assert.equal(await boxes.isChecked(), false)
  await boxes.check()
  assert.match(await editor.inputValue(), /"bbox-only": true/)
  await expectLive(quick, "STAGING")
  assert.equal(requests.length, 1)
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(requests[1].searchParams.get("bbox-only"), "true")
  assert.match(await ui(quick, "viewport").innerText(), /No records matched/)
  assert.equal(await quick.locator(".shape").count(), 0)
  // Cerulean only substitutes centers for sparse results. Point sources remain points.
  await editor.fill(first.replace("console.log(data)", `
data.features = Array.from({length: 100}, (_, id) => ({...data.features[0], id}))
data.features.push({...data.features[0], geometry: {type: "Point", coordinates: [12,36]}})
console.log(data)`))
  replies.push(collection(slicks))
  await ui(quick, "send").click()
  await waitForRun(quick)
  for (let i = 0; i < 5; ++i) await map.press("-")
  assert.equal(await quick.locator(".shape:visible").count(), 100)
  assert.equal(await quick.locator(".center:visible").count(), 1)
  await ui(quick, "reset").click()
  await expectLive(quick, "STAGING")
  assert.equal(await page.textContent("#snippet"), stagingSnippet)
  assert.equal(await boxes.isChecked(), false)
  const edited = (await editor.inputValue()).replace("2025-05-08", "2025-05-05")
  const endDate = quick.getByLabel("End date (UTC)")
  assert.equal(await endDate.inputValue(), "2025-05-08")
  await editor.fill(edited)
  assert.equal(await endDate.inputValue(), "2025-05-05")
  await editor.fill(first)
  await endDate.fill("2025-05-05")
  assert.equal(await editor.inputValue(), edited)
  assert(await ui(quick, "urlBar").isHidden())
  await ui(quick, "copy").click()
  assert.equal(await page.evaluate(() => window.copied), edited)
  assert(!edited.includes("Start at"))
  replies.push(collection(slicks))
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(await quick.locator("[data-point]").count(), 3)
  assert.match(await page.innerText("#snippet"), /curl -fsS .*2025-05-05/)
  await page.getByRole("button", { name: "Python", exact: true }).click()
  assert.match(await page.innerText("#snippet"), /urlopen/)
  await page.getByRole("button", { name: "JavaScript", exact: true }).click()
  assert.match(await page.innerText("#snippet"), /await fetch/)
  const download = page.waitForEvent("download")
  await downloads(quick).press("Enter")
  await ui(quick, "json").press("Escape")
  assert(await ui(quick, "json").isHidden())
  assert(await downloads(quick).evaluate(el => document.activeElement === el))
  await downloads(quick).click()
  await ui(quick, "json").click()
  const geojson = JSON.parse(fs.readFileSync(await (await download).path(), "utf8"))
  assert.equal(geojson.features.length, 3)
  await replay(quick, "edited date", geojson)
  await editor.fill(withParam(first.replace('"bbox-only": false,', ""), 'filter: "unknown > 0"'))
  assert.equal(await boxes.isVisible(), false)
  replies.push({detail: "Unknown filter field"})
  await editor.press("Control+Enter")
  await waitForRun(quick, "error")
  assert.match(await ui(quick, "viewport").innerText(), /Unknown filter field/)
  await ui(quick, "reset").click()
  await expectLive(quick, "STAGING")
  // A double-click or a held shortcut starts one run. A separate click stops it.
  for (const start of [
    () => ui(quick, "send").dblclick(),
    async () => {
      await editor.focus()
      await page.keyboard.down("Control")
      for (let i = 0; i < 2; i++) await page.keyboard.down("Enter")
      await page.keyboard.up("Enter")
      await page.keyboard.up("Control")
    },
  ]) {
    const before = requests.length
    replies.push(collection(slicks))
    await start()
    await waitForRun(quick)
    assert.equal(requests.length, before + 1)
  }
  // Counts from the API are text, never markup.
  replies.push({ ...collection(slicks), numberReturned: "<img src=x>", numberMatched: "<i>9</i>" })
  await ui(quick, "send").click()
  await waitForRun(quick)
  await ui(quick, "views").selectOption("Requests")
  assert.match(await quick.locator(".request b").innerText(), /<img src=x> of <i>9<\/i>/)
  await editor.fill("while (true) {}")
  await ui(quick, "send").click()
  await waitForRun(quick, "running")
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await ui(quick, "viewport").innerText(), /Run cancelled/)
  await ui(quick, "reset").click()
  await expectLive(quick, "STAGING")
  assert.equal(await page.locator("#retired").count(), 0)
  // The guide explains every follow-up before the reader opens its editor.
  const seen = new Set()
  assert.equal(await page.locator("article .lesson").count(), 19)
  assert.equal(await page.locator("article .lesson textarea").count(), 0)
  assert.equal(await page.locator("article .lab .choices button, .request-key").count(), 0)
  assert.equal(await page.locator('#contents a[href="#refresh"]').count(), 1)
  for (const lab of await page.locator("article .lab").all()) {
    const key = await lab.getAttribute("data-examples")
    const section = page.locator('.lesson[data-examples="' + key + '"]')
    if (await section.count()) {
      assert(await section.locator("h3").isVisible(), key)
      assert(await section.locator(":scope > p").isVisible(), key)
      assert(await lab.isHidden())
      await lesson(key).press("Enter")
    }
    await waitForRun(lab, "ready")
    await inspect(lab, key)
    seen.add(key)
  }
  assert.equal(seen.size, 33)
  // Removing the first of 101 ranked rows can leave 100 stale results and an empty second page.
  const ranked = example("rank")
  replies.push({ ...collection(hundred), links: [{ rel: "next", href: "?offset=100" }] }, collection([]))
  await ui(ranked, "send").click()
  await waitForRun(ranked, "error")
  assert.match(await ui(ranked, "viewport").innerText(), /next page was empty/)
  assert(await ui(ranked, "csv").isDisabled())
  assert(await ui(ranked, "json").isDisabled())
  const originalQuery = await editor.inputValue()
  for (const pageParam of ['cursor: "42"', "offset: 100"]) {
    await editor.fill(withParam(originalQuery, pageParam))
    replies.push(collection([slicks[0]]))
    await ui(quick, "send").click()
    await waitForRun(quick)
    assert.match(await ui(quick, "status").innerText(), /Partial/)
  }
  await editor.fill(originalQuery)
  for (const partial of [headerPage, { ...nextPage }, collection([slicks[0]], 101)]) {
    replies.push(partial)
    await ui(quick, "send").click()
    await waitForRun(quick)
    assert.match(await ui(quick, "status").innerText(), /Partial/)
    const saved = page.waitForEvent("download")
    await downloads(quick).click()
    assert(await ui(quick, "partial").isVisible())
    await ui(quick, "csv").click()
    assert.match((await saved).suggestedFilename(), /-partial\.csv$/)
  }
  // A specific human review wins, with the verified match still visible.
  const origins = example("origins")
  replies.push(one({ classification: "VESSEL", classification_name: "Vessel", source_count: 1, updated_at: when,
    vessel_analysis: "skipped" }),
    collection([{ ...evidence.features[0], properties: {
      ...evidence.features[0].properties, source_type: "DARK", source_ext_id: "50",
    }}]))
  await ui(origins, "send").click()
  await waitForRun(origins)
  await ui(origins, "views").selectOption("JSON")
  const [lead] = JSON.parse(await ui(origins, "viewport").innerText())
  assert.equal(lead.possible_origin, "Vessel")
  assert.equal(lead.basis, "human review")
  assert.equal(lead.vessels, "not compared, slick too compact")
  assert.deepEqual(lead.positive_public_types, [])
  assert.equal(lead.verified_matches[0].source_type, "DARK")
  assert.equal(lead.verified_matches[0].source_score, -1)
  // An empty vessel list means none matched only after a finished comparison.
  for (const [status, vessels] of [["complete", "compared"], ["not_recorded", "not compared yet, or not recorded"]]) {
    const support = example("support")
    replies.push(one({ source_count: 0, updated_at: when, vessel_analysis: status }), collection([]))
    await ui(support, "send").click()
    await waitForRun(support)
    await ui(support, "views").selectOption("JSON")
    assert.deepEqual(JSON.parse(await ui(support, "viewport").innerText()),
      [{ types: "No positive public match", vessels, count: 1, ids: [42] }])
  }
  // An association changed without affecting the count, possibly within one millisecond.
  for (const key of ["origins", "support"]) {
    const changed = structuredClone(evidence)
    changed.features[1].properties.updated_at = when.replace("456Z", "457Z")
    replies.push(reviewed, changed)
    const lab = example(key)
    await ui(lab, "send").click()
    await waitForRun(lab, "error")
    assert.match(await ui(lab, "viewport").innerText(), /Retry both searches/)
    assert(await ui(lab, "csv").isDisabled())
  }
  await ui(example("raw"), "views").selectOption("Rows")
  assert.deepEqual(await example("raw").locator(".record tr", {hasText: "curation_exclusion_reason"})
    .locator("th, td").allTextContents(), ["curation_exclusion_reason", "inactive"])
  assert(await ui(example("raw"), "parts").isHidden())
  await ui(example("raw"), "summary").click()
  assert(await ui(example("raw"), "parts").isVisible())
  for (const [key, field, value, parameter] of [
    ["places", "Name or ID", "French", "q"],
    ["places", "Name or ID", "France", "q"],
    ["places", "Name or ID", "05677", "q"],
    ["places", "Name or ID", "5677", "q"],
    ["review", "Class codes", "anthro", "classification"],
    ["vessel", "Vessel MMSI", "000000013", "source_ext_id"],
    ["raw", "Detection ID", "1039", "ids"],
    ["memberships", "Detection ID", "43", "slick_id"],
  ]) {
    const lab = example(key)
    await lab.getByLabel(field, {exact: true}).fill(value)
    await ui(lab, "send").click()
    await waitForRun(lab)
    assert.equal(requests.at(-1).searchParams.get(parameter), value)
  }
  for (const [collection, columns] of Object.entries(contract.queryables)) {
    if (!collection.startsWith("api.")) continue
    await page.selectOption("#collection", collection.slice(4))
    assert.deepEqual(
      (await page.locator("#dictionary tr td:first-child code").allTextContents()).sort(),
      columns,
    )
  }
  assert(await page.locator('#interpretation a[href*="cerulean-investigation/SKILL.md"]').count())
  // The full first footprint crosses this narrow strip, but its center is outside.
  // A hole in a second polygon excludes a different detection inside the overall bbox.
  assert(await example("search").evaluate(el => !el.closest(".lesson")))
  const boundary = example("boundary")
  const inventory = example("inventory")
  const choose = (name, geojson) =>
    ui(example(name), name).setInputFiles({
      name: name + ".geojson",
      mimeType: "application/geo+json",
      buffer: Buffer.from(JSON.stringify(geojson)),
    })
  const rectangle = (w, s, e, n) => [
    [w, s],
    [e, s],
    [e, n],
    [w, n],
    [w, s],
  ]
  const region = {
    type: "MultiPolygon",
    coordinates: [
      [rectangle(15.74, 37.65, 15.75, 37.75)],
      [rectangle(11.9, 36.8, 12.5, 37.5), rectangle(12, 37, 12.4, 37.4)],
    ],
  }
  await waitForRun(boundary)
  await choose("boundary", region)
  await waitForRun(boundary, "ready")
  replies.push(collection(slicks))
  await ui(boundary, "send").click()
  await waitForRun(boundary)
  assert.equal(await boundary.locator("[data-point]").count(), 1)
  assert.match(await boundary.locator(".readout").innerText(), /42/)
  assert.match(await ui(boundary, "url").textContent(), /bbox=11.9%2C36.8%2C15.75%2C37.75/)
  const search = example("search")
  await waitForRun(search)
  const postCode = await ui(search, "code").inputValue()
  assert(!postCode.includes(JSON.stringify(region)))
  const beforePost = requests.length
  for (const invalid of [postCode.replace("/search", "/items"), postCode.replace("POST", "PUT")]) {
    await ui(search, "code").fill(invalid)
    await ui(search, "send").click()
    await waitForRun(search, "error")
  }
  assert.equal(requests.length, beforePost)
  // A MultiPolygon split at the date line has a wide bbox but short edges.
  const split = {
    type: "MultiPolygon",
    coordinates: [[rectangle(-180, 0, -179, 1)], [rectangle(179, 0, 180, 1)]],
  }
  const editedPost = postCode.replaceAll("2020-08", "2025-11")
  await ui(search, "code").fill(editedPost)
  await choose("search", split)
  await waitForRun(search, "ready")
  await ui(search, "send").click()
  await waitForRun(search)
  assert.deepEqual(JSON.parse(requests.at(-1).body).intersects, split)
  assert.equal(JSON.parse(requests.at(-1).body).datetime, "2025-11-01T00:00:00Z/2025-11-02T00:00:00Z")
  await ui(search, "clearFiles").click()
  await waitForRun(search, "ready")
  assert.equal(await ui(search, "code").inputValue(), editedPost)
  assert(!(await ui(search, "helperCode").inputValue()).includes(JSON.stringify(split)))
  const beforeUploads = requests.length
  await waitForRun(inventory, "ready")
  await ui(inventory, "send").click()
  await waitForRun(inventory, "error")
  const scene = {
    type: "Feature", geometry: region,
    properties: { scene_id: "empty_scene", start_time: "2025-05-04T00:00:00Z" },
  }
  for (const partial of [
    { links: nextPage.links }, { links: [{ rel: "prev" }] },
    { links: [{ rel: "self", href: "?cursor=42" }] },
    { numberMatched: 2 }, { numberReturned: 2 },
  ]) {
    await choose("inventory", { ...collection([scene]), ...partial })
    await waitForRun(inventory, "ready")
    await ui(inventory, "send").click()
    await waitForRun(inventory, "error")
    assert.match(await ui(inventory, "fileStatus").innerText(), /Incomplete scene inventory/)
  }
  await choose("inventory", { type: "FeatureCollection", features: [scene] })
  await waitForRun(inventory, "ready")
  await ui(inventory, "send").click()
  await waitForRun(inventory)
  const coverage = JSON.parse(await ui(inventory, "viewport").innerText())
  assert.equal(coverage.estimated_percent_seen_once, 100)
  assert.deepEqual(coverage.gaps_hours, [72, 96])
  await replay(inventory, "inventory", coverage)
  assert.equal(requests.length, beforeUploads)
  await waitForRun(boundary)
  await choose("boundary", { type: "Polygon", coordinates: [rectangle(-179, 1, 179, 3)] })
  await page.waitForSelector("#boundaries .files .bad")
  await ui(boundary, "send").click()
  await waitForRun(boundary, "error")
  assert.equal(await ui(boundary, "urlBar").isVisible(), false)
  await ui(boundary, "clearFiles").click()
  await waitForRun(boundary, "ready")
  assert.equal(requests.length, beforeUploads)
  assert.deepEqual(
    await page.evaluate(() =>
      [...document.querySelectorAll("#contents a")]
        .filter((a) => !document.querySelector(a.hash))
        .map((a) => a.hash),
    ),
    [],
  )
  // Each editor owns its draft and selected result.
  const filters = example("size")
  await ui(filters, "code").fill("console.log({ edited: true })")
  assert(await ui(filters, "reset").isVisible())
  await lesson("size").click()
  assert(await filters.isHidden())
  assert(await example("rank").isVisible())
  await lesson("size").click()
  assert.equal(await ui(filters, "code").inputValue(), "console.log({ edited: true })")
  assert.match(await editor.inputValue(), /api.curated_slicks/)
  const toggle = ui(filters, "helpers").locator("summary")
  const helper = ui(filters, "helperCode")
  await toggle.press("Enter")
  assert(await helper.isVisible())
  const saved = await helper.inputValue()
  await helper.fill("function countMatches() { return 7 }")
  await ui(filters, "code").fill("console.log({count: countMatches()})")
  await toggle.click()
  await ui(filters, "send").click()
  await waitForRun(filters)
  await ui(filters, "views").selectOption("JSON")
  assert.deepEqual(JSON.parse(await ui(filters, "viewport").innerText()), { count: 7 })
  await replay(filters, "edited helper", { count: 7 })
  await ui(filters, "reset").click()
  assert.equal(await helper.inputValue(), saved)
  assert.match(await ui(filters, "code").inputValue(), /const km2 = 3/)
  await page.keyboard.press("Control+k")
  await page.fill("#query", "noSuchKeyword")
  assert.match(await page.innerText("#hitStatus"), /No results/)
  await page.fill("#query", "verified_source_count")
  assert.match(await page.innerText("#hitStatus"), /verified_source_count/)
  // Search covers the note under an example.
  await page.fill("#query", "no decision was recorded")
  assert.match(await page.innerText("#hits"), /Compare a score with a review/)
  await page.fill("#query", "verified_source_count")
  await page.press("#query", "Enter")
  await page.waitForURL(/#field-curated_slicks\.verified_source_count$/)
  await page.waitForFunction(() => document.querySelector("#search").value === "verified_source_count")
  assert.equal(await page.locator("#dictionary tr").count(), 1)
  await page.click("#dictionary button")
  // Sticky notices must leave the targeted editor visible after navigation.
  const checkTarget = (selector) =>
    page.waitForFunction((selector) => {
      const top = document.querySelector(selector).getBoundingClientRect().top
      const header = document.querySelector("header").getBoundingClientRect()
      return top >= header.bottom && top < innerHeight / 2
    }, selector)
  await checkTarget("#quickstart .lab")

  await page.emulateMedia({ colorScheme: "dark" })
  requests.length = 0
  await page.goto("https://explorer.test/?env=test#example-batch")
  await expectLive(page.locator('#scenes .lab[data-active="batch"]'))
  const batchCode = ui(example("batch"), "code")
  assert.match(await batchCode.inputValue(), /ids: "5165418,5165430"/)
  await page.selectOption("#environment", "production")
  assert.match(await batchCode.inputValue(), /ids: "4111397,4112995"/)
  await page.selectOption("#environment", "test")
  assert.match(await batchCode.inputValue(), /ids: "5165418,5165430"/)
  assert.equal(requests.length, 0)
  await checkTarget('#scenes .lesson[data-examples="batch"]')
  assert.equal(await page.locator("article .lab").count(), 33)
  assert.equal(await page.locator('article .lesson [data-ui="code"]').count(), 1)
  assert(await ui(example("batch"), "helpers").isHidden())
  assert(await example("one").isVisible())
  if (await page.locator("#enable").count()) {
    await page.click("#retired summary")
    assert.match(await page.innerText("#retired"), /deprecated on February 15, 2027/)
    await page.click("#enable")
    const legacy = page.locator("#retired .lab")
    await expectLive(legacy)
    const legacyKeys = (await legacy.getAttribute("data-examples")).split(" ")
    assert.deepEqual(legacyKeys, ["previous", "notebook", "allTypes", "dark", "coverage", "membership", "areaCoverage"])
    for (const key of legacyKeys) {
      await ui(legacy, "choices").locator("select").selectOption(key)
      await inspect(legacy, key)
    }
  }
  replies.push(collection(slicks))
  await ui(quick, "send").click()
  await waitForRun(quick)
  await example("raw").getByLabel("Detection ID").fill("1039")
  for (const width of [320, 375, 655, 656, 728, 960, 1440, 1600]) {
    await page.setViewportSize({ width, height: 800 })
    assert.equal(await logo.count(), 1, "one visible Cerulean logo at " + width)
    for (const lab of [example("raw"), quick]) {
      assert(await lab.locator(".toolbar").evaluateAll(bars =>
        bars.every(bar => bar.scrollWidth <= bar.clientWidth)), "toolbar at " + width)
    }
    await page.waitForFunction(() => {
      const lab = document.querySelector("#quickstart .lab")
      const code = lab.querySelector("textarea")
      const paint = lab.querySelector("pre")
      return Math.abs(code.scrollHeight - paint.scrollHeight) <= 1
    })
    const notice = await page.locator("header #environment").boundingBox()
    assert(notice.y >= 0 && notice.y + notice.height < 150, "visible environment selector at " + width)
    if (width >= 960) {
      const bounds = await map.boundingBox()
      assert(Math.abs(bounds.width - bounds.height) <= 1, "square result map at " + width)
    }
    assert(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      "overflow at " + width,
    )
  }
  await page.setViewportSize({ width: 375, height: 800 })
  await page.setViewportSize({ width: 320, height: 256 })
  assert.equal(await page.locator("header").evaluate(h => getComputedStyle(h).position), "static")
  assert.equal(await editor.evaluate(e => getComputedStyle(e).fontSize), "16px")
  await page.setViewportSize({ width: 375, height: 800 })
  await page.click("#drawer")
  assert(await page.locator("#contents a").first().evaluate(el => document.activeElement === el))
  await page.click('#contents a[href="#quickstart"]')
  assert.equal(await page.getAttribute("#drawer", "aria-expanded"), "false")
  await checkTarget("#quickstart")
  requests.length = 0
  await boxes.check()
  await ui(quick, "reset").click()
  await expectLive(quick)
  const testSnippet = await page.textContent("#snippet")
  const live = await editor.inputValue()
  assert.match(live, /source_count > 0/)
  assert(await endDate.isHidden())
  assert(live.includes(testOrigin))
  for (const unsafe of [live.replace(testOrigin, "https://other.test"), live.replace("fetch(url)", 'fetch(url, {method: "POST"})')]) {
    await editor.fill(unsafe)
    await ui(quick, "send").click()
    await waitForRun(quick, "error")
    assert.equal(requests.length, 0)
  }
  await editor.fill(live)
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(requests.length, 1)
  assert.equal(requests[0].origin, testOrigin)
  assert.equal(testSnippet, `curl -fsS "${requests[0].href}"`)
  assert.equal(requests[0].searchParams.get("limit"), "10")
  assert.equal(requests[0].searchParams.get("filter"), "source_count > 0")
  checkFields("TEST quickstart", requests)
  assert.equal(requests[0].searchParams.get("bbox-only"), "false")
  assert.match(await ui(quick, "status").innerText(), /TEST/)
  assert.equal(requests[0].searchParams.has("datetime"), false)
  assert((await page.innerText("#snippet")).includes(testOrigin))
  assert.equal(requests[0].href, await ui(quick, "url").textContent())
  await editor.fill(withParam(live, "scne_id: 42"))
  replies.push({ status: 422, detail: "Unknown parameter scne_id for api.curated_slicks." })
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await quick.getByRole("alert").innerText(), /422.*Unknown parameter.*scne_id/)
  assert.equal(requests.pop().searchParams.get("scne_id"), "42")
  await editor.fill(live.replace("-slick_timestamp,-id", "bad_field"))
  replies.push({ detail: "Invalid column bad_field" })
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await quick.getByRole("alert").innerText(), /404.*Invalid column bad_field/)
  assert.equal(requests.length, 2)
  const custom = withParam(live, "ids: 42")
  await editor.fill(custom)
  await page.selectOption("#environment", "staging")
  await waitForRun(quick, "ready")
  assert((await editor.inputValue()).includes(stagingOrigin))
  assert.equal(await ui(quick, "urlBar").isVisible(), false)
  assert.equal(await ui(quick, "log").isDisabled(), true)
  assert(!(await page.innerText("#snippet")).includes(testOrigin))
  assert.equal(await page.innerText("#baseUrl"), stagingOrigin)
  assert.equal(await page.innerText("#collectionBase"), stagingOrigin + "/collections/")
  assert((await page.innerText("#credit")).includes(stagingOrigin))
  assert.equal(requests.length, 2)
  requests.length = 0
  assert(await ui(quick, "reset").isHidden())
  await boxes.check()
  assert.match(await editor.inputValue(), /"bbox-only": true/)
  assert.equal(requests.length, 0)
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(requests.length, 1)
  assert.equal(requests[0].searchParams.get("bbox-only"), "true")
  assert.equal(await ui(quick, "url").textContent(), requests[0].href)
  requests.length = 0
  const exporting = example("export")
  await lesson("export").click()
  await expectLive(exporting, "STAGING")
  await lesson("export").click()
  await lesson("export").click()
  await expectLive(exporting, "STAGING")
  assert.equal(requests.length, 0)
  replies.push(nextPage, nextPage)
  await ui(exporting, "send").click()
  await waitForRun(exporting, "error")
  assert.match(await ui(exporting, "viewport").innerText(), /repeated ID/)
  assert.equal(requests.length, 2)
  assert(requests.every((url) => url.origin === stagingOrigin))
  assert.equal(requests[1].searchParams.get("cursor"), "42")
  assert.equal(requests[1].searchParams.has("offset"), false)
  assert.equal(requests[1].searchParams.get("bbox"), "11.6,35.55,17.25,39.1")
  assert.equal(requests[1].searchParams.get("utm_medium"), "api-guide")
  assert.equal(requests[1].searchParams.get("f"), "geojson")
  assert.equal(await ui(exporting, "url").textContent(), requests[0].href)
  await page.selectOption("#environment", "test")
  assert.equal(await editor.inputValue(), custom)
  await expectLive(quick)
  await page.selectOption("#environment", "production")
  await expectLive(quick, "PRODUCTION")
  assert.equal(requests.length, 2)
  assert((await editor.inputValue()).includes(productionOrigin))
  assert.equal(new URL(page.url()).searchParams.get("env"), "production")
  await page.goto("https://explorer.test/?env=staging#example-batch")
  await expectLive(quick, "STAGING")
  await expectLive(page.locator('#scenes .lab[data-active="batch"]'), "STAGING")
  assert.equal(await page.inputValue("#environment"), "staging")
  assert.equal(await page.innerText("#baseUrl"), stagingOrigin)
  await page.goto("https://explorer.test/?env=https://other.test/#quickstart")
  await expectLive(quick, "PRODUCTION")
  assert.equal(await page.inputValue("#environment"), "production")
  assert.equal(requests.length, 2)
  const exact = {
    id: 3000001, area_m2: 1665666.163758397, length_m: 8568.73801418, fill_factor: 0.11113207635783515,
    updated_at: "2026-12-07T17:20:44.245124+00:00", slick_timestamp: "2026-11-25T05:45:58Z",
    reviewed_at: null, sea_ice_date: "2026-11-25",
    slick_url: "https://cerulean.skytruth.org/slicks/3000001",
  }
  replies.push(one(exact))
  await ui(quick, "send").click()
  await waitForRun(quick)
  await ui(quick, "views").selectOption("Rows")
  assert.deepEqual(await quick.locator(".record td").allTextContents(),
    ["3000001", "1666000", "8569", "0.111", "2026-12-07 17:20:44 UTC",
      "2026-11-25 05:45:58 UTC", "—", "2026-11-25", "Inspect imagery ↗"])
  assert.equal(await quick.locator(".record a").getAttribute("href"), exact.slick_url)
  const csv = page.waitForEvent("download")
  await downloads(quick).click()
  await ui(quick, "csv").click()
  assert(fs.readFileSync(await (await csv).path(), "utf8").includes(exact.updated_at))
  await ui(quick, "views").selectOption("JSON")
  assert.deepEqual(JSON.parse(await ui(quick, "viewport").innerText()).features[0].properties, exact)
  await page.route(productionOrigin + "/**", route => route.abort("internetdisconnected"))
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await quick.getByRole("alert").innerText(), /Could not reach/)
  assert.equal(await quick.locator("[data-point]").count(), 0)
  assert(await ui(quick, "json").isDisabled())
  assert.equal(new URL(await ui(quick, "url").textContent()).origin, productionOrigin)
  assert.deepEqual(errors, [])
  console.log(
    "Passed standalone example replay, editing, map, export, search, keyboard, layout and mocked live paging checks.",
  )
}

;(async () => {
  const browser = await chromium.launch(
    process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {},
  )
  try {
    const live = process.argv.find(arg => /^--live-test(=|$)/.test(arg))
    if (live) await checkSnapshot(browser, live.split("=")[1] ?? "test")
    else await check(browser)
  } finally {
    await browser.close()
  }
})().catch((err) => {
  console.error(err)
  process.exitCode = 1
})
