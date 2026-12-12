// Run with playwright-core and Google Chrome installed. No public API calls.
const assert = require("node:assert/strict")
const fs = require("node:fs")
const { chromium } = require("playwright-core")
const html = fs.readFileSync("docs/cerulean-api-explorer.html", "utf8")

async function check(browser) {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 } })
  page.setDefaultTimeout(5000)
  const errors = [],
    requests = []
  page.on("pageerror", (err) => errors.push(err.message))
  await page.route("https://**/*", (route) => {
    requests.push(new URL(route.request().url()))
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
  const done = async () => {
    await page.waitForFunction(() => !job)
    return page.evaluate(() => ({
      name: run.example,
      error: run.error,
      n: run.requests.length,
      output: result,
      urls: run.requests.map((r) => r.url),
    }))
  }
  async function checkExamples(start) {
    const end = await page.locator("#recipes option").count()
    for (let i = start; i < end; i++) {
      await page.selectOption("#recipes", String(i))
      const { error, name, n, output, urls } = await done()
      assert(!error, name + ": " + error)
      assert(output, name)
      if (!start)
        assert(
          urls.every((url) => url.includes("/collections/api.")),
          name,
        )
      if (name === "export") assert.equal(n, 3)
      if (name === "size") assert.deepEqual(output, { all: 6, above_km2: 5, selected: 2 })
      if (name === "screen")
        assert.deepEqual(
          output.map((row) => row.included),
          [true, false, false, true, false],
        )
      if (name === "dark")
        assert.deepEqual(
          output.map((row) => row.count),
          [1, 0, 0, 1, 0],
        )
      if (name === "coverage")
        assert(output.estimated_percent_seen_once > 0 && output.estimated_percent_seen_once < 100)
      if (name === "membership") assert.equal(output.features.length, 5)
    }
    return end
  }
  // Prove that archiving the optional legacy block leaves every v2 recipe usable.
  await page.route("https://explorer.test/**", (route) => {
    const v2 = html.replace(/<!-- BEGIN ARCHIVABLE V1 -->[\s\S]*?<!-- END ARCHIVABLE V1 -->/, "")
    return route.fulfill({
      contentType: "text/html",
      body: route.request().url().endsWith("/v2") ? v2 : html,
    })
  })
  await page.goto("https://explorer.test/v2")
  await done()
  assert.equal(await page.locator("[data-point]").count(), 6)
  await page.click("#nextPoint")
  assert.match(await page.innerText("#readout"), /1043/)
  await page.fill("#code", 'return get("api.curated_slicks", {filter:"area_m2 > 5000000"})')
  await page.click("#send")
  assert.equal((await done()).output.features.length, 2)
  await page.fill("#code", 'return get("api.curated_slicks", {filter:"unknown > 0"})')
  await page.press("#code", "Control+Enter")
  assert.match((await done()).error, /Unknown sample field/)
  await page.click("#reset")
  assert.equal((await done()).output.features.length, 6)
  const count = await checkExamples(0)
  assert(count >= 19)
  await page.goto("https://explorer.test/")
  await done()
  assert.equal(await page.locator("#recipes option").count(), count)
  if (await page.locator("#enable").count()) {
    await page.click("#retired summary")
    await page.click("#enable")
    await checkExamples(count)
  }
  await page.selectOption("#recipes", "0")
  await done()
  await page.setViewportSize({ width: 375, height: 800 })
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await page.click("#modes button:last-child")
  assert.equal(requests.length, 0)
  await page.click("#send")
  assert.match((await done()).error, /repeated ID/)
  assert.equal(requests.length, 2)
  assert.equal(requests[1].searchParams.get("offset"), "1")
  assert.equal(requests[1].searchParams.get("utm_medium"), "api-guide")
  assert.equal(requests[1].searchParams.get("f"), "geojson")
  assert.deepEqual(errors, [])
  console.log("Passed all explorer examples, editing, map selection, mobile layout and mocked live paging.")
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
