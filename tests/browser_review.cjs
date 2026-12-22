// Optional UI regression check. Requires Playwright and both local servers.
// Run with node tests/browser_review.cjs. No model weights are used.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function testDraft(page) {
  await page.goto("http://127.0.0.1:8765/");
  await page.route("**/api/generate", route =>
    route.fulfill({json: {generated_note: "Generated draft.", seconds: 1}}));
  await page.route("**/api/check", route =>
    route.fulfill({status: 422, json: {error: "Example failure."}}));
  await page.click("#check");
  await page.getByText("Check incomplete", {exact:true}).waitFor();
  assert(await page.isHidden("#results"));
  await page.click("#manual");
  assert.equal(await page.inputValue("#note"), "Generated draft.");
  await page.fill("#note", "My edited version.");
  await page.click("#auto");
  await page.click("#manual");
  assert.equal(await page.inputValue("#note"), "My edited version.");
  await page.click("#auto");
  await page.fill("#source", "A different case.");
  await page.click("#manual");
  assert.equal(await page.inputValue("#note"), "");
  assert(await page.isDisabled("#check"));
  await page.fill("#note", "A new synthetic note.");
  assert(await page.isEnabled("#check"));
  await page.click("#clear");
  assert(await page.isDisabled("#check"));
  await page.focus("#about");
  await page.keyboard.press("Enter");
  await page.waitForSelector("dialog");
  await page.keyboard.press("Escape");
  assert(await page.isHidden("dialog"));
  assert(await page.locator("#about").evaluate(el => el === document.activeElement));
}

async function testLayout(page, base) {
  await page.goto(base);
  assert.equal(await page.isVisible("#check"), base.endsWith(":8765"));
  for (const hash of ["benchmarks", "checker"]) {
    await page.focus(`a[href="#${hash}"]`);
    await page.keyboard.press("Enter");
    await page.waitForSelector("#" + hash + " h1:focus");
    if (hash === "benchmarks") await page.waitForSelector("#bars button");
    for (const size of [100, 200]) {
      await page.evaluate(n => document.documentElement.style.fontSize = n + "%", size);
      for (const width of [1440, 1024, 900, 861, 768, 390, 320]) {
        await page.setViewportSize({width, height: 830});
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
          `Horizontal overflow on ${base}/#${hash} at ${width}px, text ${size}%`);
      }
    }
    await page.evaluate(() => document.documentElement.style.fontSize = "");
    await page.click("#theme");
  }
}

async function testNewExperiment(page) {
  await page.route("**/research.json*", async route => {
    const response = await route.fetch();
    const data = await response.json();
    Object.assign(data.models.dpo.standard, {accuracy:0.85, correct:340, invalid_json:7});
    Object.assign(data.models.sft, {original:11, rephrased:52});
    data.models.sft.standard.high_confidence = 320;
    data.models.sft4.weights = data.models.sft.weights / 2;
    await route.fulfill({json:data});
  });
  await page.goto("http://127.0.0.1:8000/index.html#benchmarks");
  await page.waitForSelector("#bars button");
  assert.equal(await page.innerText("#dpoChange"), "+7.5 points");
  assert.match(await page.innerText("#dpoSummary"), /85%.*7 of 400/);
  assert.match(await page.innerText("#wordingSummary"), /11 notes.*52/);
  assert.match(await page.innerText("#confidenceSummary"), /320 of 400/);
  assert.match(await page.innerText("#quantizationSummary"), /50%/);
}

async function run() {
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage({reducedMotion:"reduce"});
    const issues = [];
    const origins = ["http://127.0.0.1:8000", "http://127.0.0.1:8765"];
    page.on("pageerror", error => issues.push(error.message));
    page.on("request", request => {
      const url = new URL(request.url());
      if (!origins.includes(url.origin) || (url.origin === origins[0] && url.pathname.startsWith("/api/"))) {
        issues.push(url.origin + url.pathname);
      }
    });
    await testDraft(page);
    for (const origin of origins) await testLayout(page, origin);
    await testNewExperiment(page);
    assert.deepEqual(issues, []);
    console.log("Draft recovery, keyboard navigation, responsive layouts and request checks passed.");
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
