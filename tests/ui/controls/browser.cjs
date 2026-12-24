// Drives the controls in Chromium. Called by test_controls_page.py, which gives all values.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const [base, KEY, running, waiting] = process.argv.slice(2);
const ODD = "<img src=x onerror=window.hacked=1>";

// Another operator, who does not use this page.
const elsewhere = async (path, options = {}) => {
  const response = await fetch(base + path, {
    ...options,
    headers: { ...options.headers, Authorization: `Bearer ${KEY}` },
  });
  assert.ok(response.ok, `${path}: ${response.status}`);
  return response.json();
};

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 640, height: 900 } });
  const problems = [];
  page.on("pageerror", (error) => problems.push(String(error)));
  page.on("console", (line) => {
    // The browser itself reports every refused request.
    if (line.type() === "error" && !line.text().includes("409")) problems.push(line.text());
  });
  page.on("request", (request) => {
    if (!request.url().startsWith(base)) problems.push(`outside request: ${request.url()}`);
  });
  const response = await page.goto(base);
  const policy = response.headers()["content-security-policy"];
  assert.match(policy, /default-src 'none'/);
  assert.match(policy, /require-trusted-types-for 'script'/);
  const connect = async () => {
    await page.locator("#operator-key").fill(KEY);
    await page.keyboard.press("Enter");
    await page.locator("#report").waitFor();
  };
  await connect();
  const controls = page.locator("#controls");
  const message = controls.locator(".lc-message");
  const said = (text) => message.filter({ hasText: text }).waitFor({ timeout: 10_000 });
  const poll = async () => {
    const answered = page.waitForResponse((r) => r.url().endsWith("/api/status"));
    // A real click would move the focus, which a poll by itself never does.
    await page.locator("#refresh").evaluate((button) => button.click());
    await answered;
  };

  // Names chosen by clients stay text.
  await controls.getByRole("cell", { name: ODD }).first().waitFor();
  assert.equal(await page.evaluate(() => window.hacked), undefined);
  assert.equal(await page.locator("main img").count(), 0);

  // Pause with the keyboard. The focus stays on the button while the page polls.
  const pause = controls.getByRole("button", { name: "Pause group 1" });
  await pause.focus();
  await page.keyboard.press("Enter");
  await said("Group 1 is paused.");
  await poll();
  const resume = controls.getByRole("button", { name: "Resume group 1" });
  assert.ok(await resume.evaluate((node) => node === document.activeElement));

  // A choice survives polling, and then changes the class.
  const choice = controls.getByLabel(`Class of ${waiting}`, { exact: true });
  await choice.selectOption("interactive");
  await poll();
  assert.equal(await choice.inputValue(), "interactive");
  await controls.getByRole("button", { name: `Change the class of ${waiting}` }).click();
  await said(`Request ${waiting} is now interactive.`);
  // Both the status and the list of requests know it.
  await page.locator(`#waiting tr[data-key="${waiting}"]`, { hasText: "interactive" }).waitFor();
  const { requests } = await elsewhere("/api/requests");
  assert.equal(requests.find((r) => r.id === waiting).service_class, "interactive");

  // A budget that is too small is refused and names the running request.
  const budget = page.getByLabel("unified budget in MiB");
  const preview = page.getByRole("button", { name: "Preview" });
  const apply = page.getByRole("button", { name: "Apply" });
  assert.ok(await apply.isDisabled());
  await budget.fill("1600");
  await page.keyboard.press("Enter");
  await said(`Running requests: ${running}.`);
  assert.ok(await apply.isDisabled());
  await budget.fill("lots");
  await preview.click();
  await said("Enter a budget as whole MiB.");

  // Preview, then apply. Editing takes the preview back.
  await budget.fill("6000");
  await preview.click();
  await said("This budget is safe now.");
  await budget.fill("6001");
  assert.ok(await apply.isDisabled());
  await preview.click();
  await said("This budget is safe now.");
  await apply.click();
  await said("The new budget is in use.");
  await controls.getByText("Now 6,001 MiB.").waitFor();

  // Someone else changes the budget after the preview.
  await budget.fill("7000");
  await preview.click();
  await said("This budget is safe now.");
  const { generation } = await elsewhere("/api/status");
  await elsewhere("/api/settings", {
    method: "PUT",
    body: JSON.stringify({ mode: "apply", generation, budget_mib: { unified: 6500 } }),
  });
  await poll();
  await said("The settings were changed elsewhere.");
  assert.ok(await apply.isDisabled());

  // The page saw an old group version.
  await page.locator("#pause").click();
  const { groups } = await elsewhere("/api/status");
  const seen = { "If-Match": String(groups[0].version) };
  await elsewhere("/api/groups/1/resume", { method: "POST", headers: seen });
  await resume.click();
  await said("Look at the new values and try again.");

  // Nothing is cut off at 200% zoom, which halves the width.
  await page.setViewportSize({ width: 320, height: 900 });
  const [inner, outer] = await page.evaluate(() => [
    document.documentElement.scrollWidth,
    document.documentElement.clientWidth,
  ]);
  assert.ok(inner <= outer, `the page is ${inner} wide in a window of ${outer}`);
  for (const caption of await controls.locator("caption").all()) {
    const { height } = await caption.boundingBox();
    assert.ok(height < 60, `a caption is ${height} high, so its words are broken`);
  }
  if (process.env.SCREENSHOT) await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });

  // A service that stops answering is not taken for a refusal.
  await page.route("**/api/groups/**", (route) => route.abort());
  await controls.getByRole("button", { name: "Pause group 1" }).click();
  await said("The service did not answer.");
  problems.splice(0, problems.length, ...problems.filter((p) => !p.includes("ERR_FAILED")));

  // Without the key nothing of the service stays in the page.
  await page.locator("#forget").click();
  assert.equal(await controls.locator("tbody tr, .lc-pools p").count(), 0);
  assert.equal(await message.textContent(), "");
  await connect();
  await controls.getByLabel("unified budget in MiB").waitFor();
  assert.deepEqual(problems, []);
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
