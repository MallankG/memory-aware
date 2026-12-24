// Drives the controls in Chromium. Called by test_controls_page.py with the address.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const [base] = process.argv.slice(2);
const ODD = "<img src=x onerror=window.hacked=1>";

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
  await page.goto(`${base}/test/page`);
  const message = page.getByRole("status");
  const said = (text) => message.filter({ hasText: text }).waitFor({ timeout: 10_000 });
  const poll = () => page.evaluate(() => window.controls.refresh());

  // Names chosen by clients stay text.
  await page.getByRole("cell", { name: ODD }).first().waitFor();
  assert.equal(await page.evaluate(() => window.hacked), undefined);
  assert.equal(await page.locator(".live-controls img").count(), 0);

  // Pause with the keyboard. The focus stays on the button while the page polls.
  const pause = page.getByRole("button", { name: "Pause group 1" });
  await pause.focus();
  await page.keyboard.press("Enter");
  await said("Group 1 is paused.");
  await poll();
  const resume = page.getByRole("button", { name: "Resume group 1" });
  assert.ok(await resume.evaluate((node) => node === document.activeElement));

  // A choice survives polling, and then changes the class.
  const choice = page.getByLabel("Class of waiting-0", { exact: true });
  await choice.selectOption("interactive");
  await poll();
  assert.equal(await choice.inputValue(), "interactive");
  await page.getByRole("button", { name: "Change the class of waiting-0" }).click();
  await said("Request waiting-0 is now interactive.");

  // A budget that is too small is refused and names the running request.
  const budget = page.getByLabel("unified budget in MiB");
  const preview = page.getByRole("button", { name: "Preview" });
  const apply = page.getByRole("button", { name: "Apply" });
  assert.ok(await apply.isDisabled());
  await budget.fill("1600");
  await page.keyboard.press("Enter");
  await said("Running requests: running.");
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
  await page.getByText("Now 6,001 MiB.").waitFor();

  // Someone else changes the budget after the preview.
  await budget.fill("7000");
  await preview.click();
  await said("This budget is safe now.");
  await page.evaluate(() => window.changeElsewhere(6500));
  await poll();
  await said("The settings were changed elsewhere.");
  assert.ok(await apply.isDisabled());

  // The page saw an old group version.
  await page.evaluate(() => window.resumeElsewhere());
  await resume.click();
  await said("Look at the new values and try again.");

  // Nothing is cut off at 200% zoom, which halves the width.
  await page.setViewportSize({ width: 320, height: 900 });
  const [inner, outer] = await page.evaluate(() => [
    document.documentElement.scrollWidth,
    document.documentElement.clientWidth,
  ]);
  assert.ok(inner <= outer, `the page is ${inner} wide in a window of ${outer}`);
  if (process.env.SCREENSHOT) await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });

  // A service that stops answering is not taken for a refusal.
  await page.route("**/api/groups/**", (route) => route.abort());
  await page.getByRole("button", { name: "Pause group 1" }).click();
  await said("The service did not answer.");
  problems.splice(0, problems.length, ...problems.filter((p) => !p.includes("ERR_FAILED")));
  assert.deepEqual(problems, []);
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
