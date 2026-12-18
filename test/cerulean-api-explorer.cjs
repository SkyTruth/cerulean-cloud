// Run with playwright-core and Google Chrome installed. No public API calls.
const assert = require("node:assert/strict")
const fs = require("node:fs")
const { chromium } = require("playwright-core")
const html = fs.readFileSync("docs/cerulean-api-explorer.html", "utf8")
const testOrigin = "https://cerulean-cloud-test-cr-tipg-734798842681.europe-west1.run.app"
const stagingOrigin = "https://cerulean-cloud-staging-cr-tipg-734798842681.europe-west1.run.app"
const productionOrigin = "https://api.cerulean.skytruth.org"

async function check(browser) {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 } })
  page.setDefaultTimeout(8000)
  const errors = [],
    requests = []
  page.on("pageerror", (err) => errors.push(err.message))
  await page.route("https://**/*", (route) => {
    requests.push(new URL(route.request().url()))
    if (requests.at(-1).searchParams.get("sortby") === "bad_field")
      return route.fulfill({
        status: 404,
        headers: { "Access-Control-Allow-Origin": "*" },
        json: { detail: "Invalid column bad_field" },
      })
    // Repeat the same ID on page two. A complete export must reject this.
    const next = new URL(route.request().url())
    next.searchParams.set("cursor", "42")
    return route.fulfill({
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "Link",
        Link: `<https://example.org>; rel="describedby", <${next.href}>; rel="next"`,
      },
      json: {
        type: "FeatureCollection",
        numberMatched: null,
        links: [{ rel: "next", href: "?offset=1" }],
        numberReturned: 1,
        features: [{ type: "Feature", id: 42, geometry: null, properties: { id: 42 } }],
      },
    })
  })
  await page.route("https://explorer.test/**", (route) => {
    const v2 = html.replace(/<!-- BEGIN ARCHIVABLE V1 -->[\s\S]*?<!-- END ARCHIVABLE V1 -->/, "")
    return route.fulfill({
      contentType: "text/html",
      body: route.request().url().endsWith("/v2") ? v2 : html,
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
    assert.equal(log.code, await ui(lab, "code").inputValue(), key)
    const actual = await blank.evaluate(async ({code, requests}) => {
      let result, index = 0
      const fetch = async url => {
        const req = requests[index++]
        if (String(url) !== req.url) throw Error("Edited URL differs from the request")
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
    await waitForRun(lab)
    assert.equal(await lab.getAttribute("data-active"), key)
    await ui(lab, "views").selectOption("JSON")
    const output = JSON.parse(await ui(lab, "viewport").innerText())
    assert(output, key)
    await replay(lab, key, output)
    if (key === "size") {
      assert.deepEqual(output, { all: 6, above_km2: 5, selected: 2 })
      assert.equal(await ui(lab, "paint").locator("[data-key=filter]").getAttribute("data-group"), "filters")
    }
    if (key === "count") assert.deepEqual(output, { total: 6, received: 1 })
    if (key === "first") assert.equal(output.numberMatched, null)
    if (key === "screen")
      assert.deepEqual(
        output.map((r) => r.included),
        [true, false, false, true, false],
      )
    if (key === "dark")
      assert.deepEqual(
        output.map((r) => r.count),
        [1, 0, 0, 1, 0],
      )
    if (key === "coverage")
      assert(output.estimated_percent_seen_once > 0 && output.estimated_percent_seen_once < 100)
    if (key === "membership") assert.equal(output.features.length, 5)
    if (key === "places") assert.deepEqual(output.features.map(f => f.id), [301, 302])
    if (key === "byArea") assert.deepEqual(output.features.map(f => f.id), [1042, 1043, 1044, 1045, 1046, 1047])
    if (key === "memberships") assert.deepEqual(output.features.map(f => f.properties.area_id), [301, 304])
    if (key === "areaTypes") assert.deepEqual(output.features.map(f => f.id), ["EEZ", "IHO", "MPA"])
    if (key === "raw") {
      assert.equal(output.features[0].id, 1038)
      assert.equal(output.features[0].properties.exclusion_reason, "inactive")
      assert.equal(output.features[0].properties.is_curated, false)
    }
    if (key === "refresh")
      assert.deepEqual(
        output.features.map(({id, properties: p}) => [id, p.is_curated, p.source_count]),
        [[1038, false, null], [1042, true, 2]],
      )
    if (key === "exclusions")
      assert.deepEqual(
        output.features.map((f) => f.properties.exclusion_reason),
        ["not_oil", "nonpositive_score", "low_or_missing_confidence"],
      )
    if (key === "precursors") {
      assert.equal(await lab.locator(".request-url").count(), 1)
      assert.deepEqual(
        output.features.map((f) => f.id),
        [1038],
      )
      assert.equal(output.features[0].properties.source_ids, null)
    }
    if (key === "observations") {
      assert.equal(output.features.length, 7)
      assert.equal(output.features[0].properties.detection_count, 0)
      assert.equal(output.features[1].properties.detection_count, 1)
    }
    if (key === "empty") {
      assert.equal(output.features.length, 1)
      assert.equal(output.features[0].properties.processing_status, "succeeded")
      assert.equal(output.features[0].properties.scene_id, "DEMO-S1-EMPTY")
    }
    if (key === "boundary") {
      assert.equal(output.candidates, 6)
      assert.equal(output.intersections, 5)
      assert(!output.features.some((f) => f.id === 1045))
    }
    if (key === "inventory")
      assert(output.estimated_percent_seen_once > 0 && output.estimated_percent_seen_once < 100)
    if (key === "linked")
      assert.deepEqual(
        output.features.map((f) => f.id),
        [1042, 1043, 1044],
      )
    if (key === "support")
      assert.deepEqual(Object.fromEntries(output.map((row) => [row.types, row.count])), {
        VESSEL: 2,
        INFRA: 1,
        "INFRA + VESSEL": 1,
        "No positive public match": 2,
      })
    await ui(lab, "views").selectOption("Requests")
    for (const text of await lab.locator(".request code").allTextContents()) {
      const params = new URL(text).searchParams
      if (key === "count" || key === "size") assert.equal(params.get("count"), "exact")
      if (params.has("bbox")) assert.notEqual(params.get("geom-column"), "none", key)
    }
    if (key === "export") {
      const pages = await lab.locator(".request code").allTextContents()
      assert.equal(pages.length, 3)
      assert.equal(new URL(pages[1]).searchParams.get("cursor"), String(output.features[1].id))
      assert.equal(new URL(pages[2]).searchParams.get("cursor"), String(output.features[3].id))
    }
    if (key === "precursors") assert.equal(await lab.locator(".request").count(), 2)
    if (!(await page.locator("#retired").count())) {
      for (const url of await lab.locator(".request code").allTextContents())
        assert.match(url, /\/collections\/api\./)
    }
  }
  async function expectLive(lab, target = "TEST") {
    await waitForRun(lab, "ready")
    assert.equal(await ui(lab, "modes").inputValue(), "Live API")
    assert.equal(await ui(lab, "status").innerText(), target + " · ready")
    assert.equal(await ui(lab, "urlBar").isVisible(), false)
  }
  const useSample = (lab) => ui(lab, "modes").selectOption("Sample data")
  await page.goto("https://explorer.test/v2")
  const quick = page.locator("#quickstart .lab")
  assert.equal(await page.inputValue("#environment"), "test")
  assert.equal(await page.innerText("#baseUrl"), testOrigin)
  await waitForRun(quick)
  await page.keyboard.press(browser.browserType().name() === "webkit" ? "Alt+Tab" : "Tab")
  assert(await page.locator(".skip").evaluate(el => document.activeElement === el))
  await page.keyboard.press("Enter")
  assert(await page.locator("#overview").evaluate(el => document.activeElement === el))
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
  assert.equal(await page.locator("#collections code[data-group=collection]").count(), 10)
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
  assert.equal(await ui(quick, "modes").inputValue(), "Sample data")
  assert.equal(requests.length, 0)
  const withParam = (code, param) => code.replace('  f: "geojson",', `  ${param},\n  f: "geojson",`)
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", {
    value: { writeText: async text => { window.copied = text } },
  }))
  await ui(quick, "copy").click()
  assert.equal(await page.evaluate(() => window.copied), first)
  const warning = "DRAFT, DO NOT USE"
  assert((await page.title()).startsWith(warning))
  assert.equal(await page.getAttribute('meta[name="robots"]', "content"), "noindex, nofollow")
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
  assert.match(head, /property="og:description" content="Draft for review only\./)
  assert.deepEqual(await page.locator(".draft-banner").allInnerTexts(), [warning, warning])
  assert((await page.innerText("#interpretation")).includes(warning))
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
  assert.equal(await quick.locator(".shape:visible").count(), 6)
  assert.equal(await quick.locator(".center:visible").count(), 0)
  const url = new URL(await ui(quick, "url").textContent())
  assert.equal(
    url.origin + url.pathname,
    testOrigin + "/collections/api.curated_slicks/items",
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
    url.origin + url.pathname + "?ids=1042&f=geojson&utm_medium=api-guide&utm_source=coast-watch")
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
  assert.equal(await quick.locator(".center:visible").count(), 6)
  assert.equal(await quick.locator(".shape:visible").count(), 0)
  await map.press("Home")
  assert.equal(await quick.locator(".center:visible").count(), 0)
  await quick.locator('[data-point="2"]').click()
  assert.match(await quick.locator(".readout").innerText(), /1044/)
  await quick.locator('[data-point="2"]').press("ArrowLeft")
  assert.match(await quick.locator(".readout").innerText(), /1043/)
  assert.equal(await quick.locator('[data-point][tabindex="0"]').count(), 1)
  await quick.locator('[data-point="0"]').press("Enter")
  await ui(quick, "locate").click()
  assert((await viewBox())[2] < initial[2] / 5)
  await ui(quick, "nextPoint").click()
  assert.match(await quick.locator(".readout").innerText(), /1043/)
  const editor = ui(quick, "code")
  const outline = await footprint.getAttribute("d")
  const boxes = quick.getByRole("checkbox", { name: "Fast boxes" })
  assert.equal(await boxes.isChecked(), false)
  await boxes.check()
  assert.match(await editor.inputValue(), /"bbox-only": true/)
  await waitForRun(quick)
  assert.equal(new URL(await ui(quick, "url").textContent()).searchParams.get("bbox-only"), "true")
  assert.equal(await quick.locator(".shape:visible").count(), 6)
  assert.notEqual(await footprint.getAttribute("d"), outline)
  assert.equal(requests.length, 0)
  // Cerulean only substitutes centers for sparse results. Point sources remain points.
  await editor.fill(first.replace("console.log(data)", `
url.pathname = "/collections/api.source_catalog/items"
url.searchParams.delete("bbox")
url.searchParams.delete("datetime")
const sites = await (await fetch(url)).json()
data.features = Array.from({length: 100}, (_, id) => ({...data.features[0], id}))
data.features.push(sites.features[0])
console.log(data)`))
  await ui(quick, "send").click()
  await waitForRun(quick)
  for (let i = 0; i < 5; ++i) await map.press("-")
  assert.equal(await quick.locator(".shape:visible").count(), 100)
  assert.equal(await quick.locator(".center:visible").count(), 1)
  await ui(quick, "reset").click()
  await waitForRun(quick)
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
  await editor.fill(withParam(first, 'filter: "classification IS NOT NULL"'))
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(await quick.locator("[data-point]").count(), 4)
  await editor.fill(withParam(first.replace('"bbox-only": false,', ""), 'filter: "unknown > 0"'))
  assert.equal(await boxes.isVisible(), false)
  await editor.press("Control+Enter")
  await waitForRun(quick, "error")
  assert.match(await ui(quick, "viewport").innerText(), /Unknown sample field/)
  await ui(quick, "reset").click()
  await waitForRun(quick)
  assert.equal(await quick.locator("[data-point]").count(), 6)
  assert.equal(await page.locator("#retired").count(), 0)
  // The guide explains every follow-up before the reader opens its editor.
  const seen = new Set()
  assert.equal(await page.locator("article .lesson").count(), 19)
  assert.equal(await page.locator("article .lesson textarea").count(), 0)
  assert.equal(await page.locator("article .lab .choices button, .request-key").count(), 0)
  assert.equal(await page.locator('#contents a[href="#refresh"]').count(), 1)
  assert.deepEqual(await example("raw").locator(".record tr", {hasText: "exclusion_reason"})
    .locator("th, td").allTextContents(), ["exclusion_reason", "inactive"])
  assert(await ui(example("raw"), "reset").isHidden())
  assert(await ui(example("raw"), "parts").isHidden())
  await ui(example("raw"), "summary").click()
  assert(await ui(example("raw"), "parts").isVisible())
  for (const lab of await page.locator("article .lab").all()) {
    const key = await lab.getAttribute("data-examples")
    const section = page.locator('.lesson[data-examples="' + key + '"]')
    if (await section.count()) {
      assert(await section.locator("h3").isVisible(), key)
      assert(await section.locator(":scope > p").isVisible(), key)
      assert(await lab.isHidden())
      await lesson(key).press("Enter")
    }
    await waitForRun(lab)
    if (key === "inventory" || key === "screen") assert(await ui(lab, "modes").isHidden())
    else assert.equal(await ui(lab, "modes").inputValue(), "Sample data")
    await inspect(lab, key)
    seen.add(key)
  }
  assert.equal(seen.size, 33)
  for (const [section, field, value, literal, n] of [
    ["areas", "Name or ID", "French", 'q: "French"', 1],
    ["areas", "Name or ID", "5677", 'q: "5677"', 2],
    ["areas", "Name or ID", "567", 'q: "567"', 0],
    ["sources", "Vessel MMSI", "000000013", 'source_ext_id: "000000013"', 2],
    ["raw", "Detection ID", "1039", 'ids: "1039"', 1],
    ["observations", "End date (UTC)", "2025-05-05", "2025-05-05T00:00:00Z", 4],
  ]) {
    const lab = page.locator(`#${section} > .lab`)
    await waitForRun(lab)
    await lab.getByLabel(field, {exact: true}).fill(value)
    assert((await ui(lab, "code").inputValue()).includes(literal))
    await ui(lab, "send").click()
    await waitForRun(lab)
    await ui(lab, "views").selectOption("JSON")
    const output = JSON.parse(await ui(lab, "viewport").innerText())
    assert.equal(output.features.length, n)
    if (section === "raw") assert.equal(output.features[0].properties.exclusion_reason, "not_oil")
    await replay(lab, field, output)
  }
  const contract = JSON.parse(
    fs.readFileSync("docs/agent-skills/cerulean-investigation-maintenance/expected_contract.json", "utf8"),
  )
  for (const [collection, columns] of Object.entries(contract.queryables)) {
    await page.selectOption("#collection", collection.slice(4))
    assert.deepEqual(
      (await page.locator("#dictionary tr td:first-child code").allTextContents()).sort(),
      columns,
    )
  }
  assert(await page.locator('#interpretation a[href*="cerulean-investigation/SKILL.md"]').count())
  // The full first footprint crosses this narrow strip, but its center is outside.
  // A hole in a second polygon excludes a different detection inside the overall bbox.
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
  await ui(boundary, "send").click()
  await waitForRun(boundary)
  assert.equal(await boundary.locator("[data-point]").count(), 1)
  assert.match(await boundary.locator(".readout").innerText(), /1042/)
  assert.match(await ui(boundary, "url").textContent(), /bbox=11.9%2C36.8%2C15.75%2C37.75/)
  await waitForRun(inventory, "ready")
  await ui(inventory, "send").click()
  await waitForRun(inventory, "error")
  await choose("inventory", {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        geometry: region,
        properties: { scene_id: "empty_scene", start_time: "2025-05-04T00:00:00Z" },
      },
    ],
  })
  await waitForRun(inventory, "ready")
  await ui(inventory, "send").click()
  await waitForRun(inventory)
  const coverage = JSON.parse(await ui(inventory, "viewport").innerText())
  assert.equal(coverage.estimated_percent_seen_once, 100)
  assert.deepEqual(coverage.gaps_hours, [72, 96])
  await waitForRun(boundary)
  await choose("boundary", { type: "Polygon", coordinates: [rectangle(-179, 1, 179, 3)] })
  await page.waitForSelector("#boundaries .files .bad")
  await ui(boundary, "send").click()
  await waitForRun(boundary, "error")
  assert.equal(await ui(boundary, "urlBar").isVisible(), false)
  await ui(boundary, "clearFiles").click()
  await waitForRun(boundary)
  assert.equal(await boundary.locator("[data-point]").count(), 5)
  assert.equal(await boundary.locator(".outline.boundary").count(), 1)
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
  await page.keyboard.press("Control+k")
  await page.fill("#query", "noSuchKeyword")
  assert.match(await page.innerText("#hitStatus"), /No results/)
  await page.fill("#query", "verified_source_count")
  assert.match(await page.innerText("#hitStatus"), /verified_source_count/)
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
  await page.goto("https://explorer.test/#example-batch")
  await waitForRun(page.locator('#scenes .lab[data-active="batch"]'))
  await checkTarget('#scenes .lesson[data-examples="batch"]')
  assert.equal(await page.locator("article .lab").count(), 33)
  assert.equal(await page.locator("article .lesson textarea").count(), 1)
  assert(await example("one").isVisible())
  if (await page.locator("#enable").count()) {
    await page.click("#retired summary")
    await page.click("#enable")
    const legacy = page.locator("#retired .lab")
    await waitForRun(legacy)
    for (const key of (await legacy.getAttribute("data-examples")).split(" ")) {
      await ui(legacy, "choices").locator("select").selectOption(key)
      await inspect(legacy, key)
    }
  }
  assert.equal(requests.length, 0)
  await useSample(quick)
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
    const notice = await page.locator("header .draft-banner").boundingBox()
    assert(notice.y >= 0 && notice.y + notice.height < 150, "visible draft warning at " + width)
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
  // Follow the quickstart in order. Sample edits must not replace the live TEST starter.
  await boxes.check()
  await waitForRun(quick)
  const sampleDraft = (await editor.inputValue()).replace("2025-05-08", "2025-05-05")
  await editor.fill(sampleDraft)
  await ui(quick, "modes").selectOption("Live API")
  await expectLive(quick)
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
  assert.equal(requests[0].searchParams.get("limit"), "10")
  assert.equal(requests[0].searchParams.get("filter"), "source_count > 0")
  assert.equal(requests[0].searchParams.get("bbox-only"), "false")
  assert.match(await ui(quick, "status").innerText(), /TEST/)
  assert.equal(requests[0].searchParams.has("datetime"), false)
  assert((await page.innerText("#snippet")).includes(testOrigin))
  assert.equal(requests[0].href, await ui(quick, "url").textContent())
  await editor.fill(withParam(live, "scne_id: 42"))
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await quick.getByRole("alert").innerText(), /Unknown parameter.*scne_id/)
  assert.equal(requests.length, 1)
  await editor.fill(live.replace("-slick_timestamp,-id", "bad_field"))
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
  await ui(exporting, "modes").selectOption("Live API")
  await expectLive(exporting, "STAGING")
  await lesson("export").click()
  await lesson("export").click()
  await expectLive(exporting, "STAGING")
  assert.equal(requests.length, 0)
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
  await useSample(quick)
  await waitForRun(quick)
  assert.equal(await editor.inputValue(), sampleDraft)
  await page.selectOption("#environment", "production")
  await waitForRun(quick)
  assert.equal(requests.length, 2)
  assert.equal(new URL(await ui(quick, "url").textContent()).origin, productionOrigin)
  assert.equal(new URL(page.url()).searchParams.get("env"), "production")
  await page.goto("https://explorer.test/?env=staging#example-batch")
  await waitForRun(quick)
  await ui(quick, "modes").selectOption("Live API")
  await expectLive(quick, "STAGING")
  await ui(example("batch"), "modes").selectOption("Live API")
  await expectLive(page.locator('#scenes .lab[data-active="batch"]'), "STAGING")
  assert.equal(await page.inputValue("#environment"), "staging")
  assert.equal(await page.innerText("#baseUrl"), stagingOrigin)
  await page.goto("https://explorer.test/?env=https://other.test/#quickstart")
  await waitForRun(quick)
  assert.equal(await page.inputValue("#environment"), "test")
  assert.equal(requests.length, 2)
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
    await check(browser)
  } finally {
    await browser.close()
  }
})().catch((err) => {
  console.error(err)
  process.exitCode = 1
})
