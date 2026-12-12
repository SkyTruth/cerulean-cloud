// Run with playwright-core and Google Chrome installed. No public API calls.
const assert = require("node:assert/strict")
const fs = require("node:fs")
const { chromium } = require("playwright-core")
const html = fs.readFileSync("docs/cerulean-api-explorer.html", "utf8")

async function check(browser) {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 } })
  page.setDefaultTimeout(8000)
  const errors = [],
    requests = []
  page.on("pageerror", (err) => errors.push(err.message))
  await page.route("https://**/*", (route) => {
    requests.push(new URL(route.request().url()))
    // Repeat the same ID on page two. A complete export must reject this.
    return route.fulfill({
      headers: { "Access-Control-Allow-Origin": "*" },
      json: {
        type: "FeatureCollection",
        numberMatched: 2,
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
  const waitForRun = async (lab, state = "complete") => {
    await lab.locator(`:scope[data-state="${state}"]`).waitFor({ state: "attached" })
  }
  async function inspect(lab, key) {
    await waitForRun(lab)
    assert.equal(await lab.getAttribute("data-active"), key)
    await ui(lab, "views").getByText("JSON", { exact: true }).click()
    const output = JSON.parse(await ui(lab, "viewport").innerText())
    assert(output, key)
    if (key === "size") assert.deepEqual(output, { all: 6, above_km2: 5, selected: 2 })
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
    await ui(lab, "views").getByText("Requests").click()
    if (key === "export") assert.equal(await lab.locator(".request").count(), 3)
    if (!(await page.locator("#retired").count())) {
      for (const url of await lab.locator(".request code").allTextContents())
        assert.match(url, /\/collections\/api\./)
    }
  }
  await page.goto("https://explorer.test/v2")
  const quick = page.locator("#quickstart .lab")
  await waitForRun(quick)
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
  const logo = page.locator('use[href="#wordmark"]:visible')
  const marker = quick.locator("[data-point] circle:last-child").first()
  for (const [colorScheme, ink, slick] of [
    ["dark", "rgb(255, 255, 255)", "rgb(255, 163, 0)"],
    ["light", "rgb(0, 0, 0)", "rgb(230, 102, 0)"],
  ]) {
    await page.emulateMedia({ colorScheme })
    await logo.waitFor()
    assert.equal(await logo.evaluate((el) => getComputedStyle(el).fill), ink)
    assert.equal(await marker.evaluate((el) => getComputedStyle(el).fill), slick)
  }
  assert.equal(await quick.locator("[data-point]").count(), 6)
  await ui(quick, "nextPoint").click()
  assert.match(await quick.locator(".readout").innerText(), /1043/)
  const editor = ui(quick, "code")
  const edited = (await editor.inputValue()).replace("2025-05-08", "2025-05-05")
  await editor.fill(edited)
  await ui(quick, "send").click()
  await waitForRun(quick)
  assert.equal(await quick.locator("[data-point]").count(), 3)
  assert.match(await page.innerText("#snippet"), /curl -fsS .*2025-05-05/)
  await page.getByRole("button", { name: "Python", exact: true }).click()
  assert.match(await page.innerText("#snippet"), /urlopen/)
  await page.getByRole("button", { name: "JavaScript", exact: true }).click()
  assert.match(await page.innerText("#snippet"), /await fetch/)
  const download = page.waitForEvent("download")
  await ui(quick, "json").click()
  const geojson = JSON.parse(fs.readFileSync(await (await download).path(), "utf8"))
  assert.equal(geojson.features.length, 3)
  await editor.fill('return get("api.curated_slicks",{filter:"unknown > 0"})')
  await editor.press("Control+Enter")
  await waitForRun(quick, "error")
  assert.match(await ui(quick, "viewport").innerText(), /Unknown sample field/)
  await ui(quick, "reset").click()
  await waitForRun(quick)
  assert.equal(await quick.locator("[data-point]").count(), 6)
  assert.equal(await page.locator("#retired").count(), 0)
  const seen = new Set()
  for (const lab of await page.locator("article .lab").all()) {
    await lab.scrollIntoViewIfNeeded()
    const keys = (await lab.getAttribute("data-examples")).split(" ")
    for (const [i, key] of keys.entries()) {
      if (keys.length > 1) await ui(lab, "choices").locator("button").nth(i).click()
      await inspect(lab, key)
      seen.add(key)
    }
  }
  assert.equal(seen.size, 19)
  assert.deepEqual(
    await page.evaluate(() =>
      [...document.querySelectorAll("#contents a")]
        .filter((a) => !document.querySelector(a.hash))
        .map((a) => a.hash),
    ),
    [],
  )
  // Each editor owns its draft and selected result.
  const filters = page.locator("#detections .lab")
  await filters.getByText("Filter by area", { exact: true }).click()
  await ui(filters, "code").fill("return { edited: true }")
  await filters.getByText("Rank by score", { exact: true }).click()
  await filters.getByText("Filter by area", { exact: true }).click()
  assert.equal(await ui(filters, "code").inputValue(), "return { edited: true }")
  assert.match(await editor.inputValue(), /api.curated_slicks/)
  await page.keyboard.press("Control+k")
  await page.fill("#query", "verified_source_count")
  await page.press("#query", "Enter")
  await page.waitForURL(/#field-curated_slicks\.verified_source_count$/)
  await page.waitForFunction(() => document.querySelector("#search").value === "verified_source_count")
  assert.equal(await page.locator("#dictionary tr").count(), 1)
  await page.click("#dictionary button")
  await page.waitForFunction(
    () => Math.abs(document.querySelector("#quickstart .lab").getBoundingClientRect().top) < 150,
  )

  await page.emulateMedia({ colorScheme: "dark" })
  await page.goto("https://explorer.test/#example-batch")
  await page.waitForSelector('#scenes .lab[data-active="batch"][data-state="complete"]')
  assert.equal(await page.locator("article .lab").count(), 9)
  if (await page.locator("#enable").count()) {
    await page.click("#retired summary")
    await page.click("#enable")
    const legacy = page.locator("#retired .lab")
    for (const key of (await legacy.getAttribute("data-examples")).split(" ")) {
      await legacy.locator("select").selectOption(key)
      await inspect(legacy, key)
    }
  }
  for (const width of [320, 375, 655, 656, 728, 960, 1440, 1600]) {
    await page.setViewportSize({ width, height: 800 })
    assert.equal(await logo.count(), 1, "one visible Cerulean logo at " + width)
    assert(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      "overflow at " + width,
    )
  }
  await page.setViewportSize({ width: 375, height: 800 })
  await page.click("#drawer")
  await page.click('#contents a[href="#quickstart"]')
  assert.equal(await page.getAttribute("#drawer", "aria-expanded"), "false")
  await ui(quick, "modes").getByText("Live API").click()
  assert.equal(requests.length, 0)
  await ui(quick, "send").click()
  await waitForRun(quick, "error")
  assert.match(await ui(quick, "viewport").innerText(), /repeated ID/)
  assert.equal(requests.length, 2)
  assert.equal(requests[1].searchParams.get("offset"), "1")
  assert.equal(requests[1].searchParams.get("utm_medium"), "api-guide")
  assert.equal(requests[1].searchParams.get("f"), "geojson")
  assert.deepEqual(errors, [])
  console.log(
    "Passed theme, example, editing, map, export, search, navigation, layout and mocked live paging checks.",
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
