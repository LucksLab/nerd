import { expect, test, type Page } from "@playwright/test";

/** One smoke test per route on MockApi (the default adapter), plus the keyboard. */
const P = "EKC.07.00.001";
const NMR = "EKC.07.00.002";

function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  return errors;
}
async function open(page: Page, hash: string) {
  await page.goto("/" + hash);
  await expect(page.locator("#view .loading")).toHaveCount(0, { timeout: 10_000 });
}

const ROUTES: [string, string, RegExp][] = [
  ["home", "#/", /Experiments/],
  ["setup", "#/setup?s=2", /Join the lab/],
  ["settings", "#/settings", /user\.netid/],
  ["lab accepted", "#/lab", /Accepted results/],
  ["lab registry", "#/lab?tab=registry&kind=buffers", /composition/],
  ["lab sequencing runs", "#/lab?tab=registry&kind=seqruns", /260904_VH01990/],
  ["count list", `#/p/${P}/count`, /Mutation count|sequencing/i],
  ["count page", `#/p/${P}/count?rx=`, /./],
  ["group list", `#/p/${P}/group`, /10_1/],
  ["group page", `#/p/${P}/group?g=10_1&d=1`, /k_deg|kdeg/i],
  ["endpoint group", `#/p/${P}/group?g=EP_1&d=1`, /endpoint/i],
  ["series list", `#/p/${P}/series`, /4U_wt/],
  ["series page", `#/p/${P}/series?s=10-80c&d=1`, /Melting temperature|Tm/],
  ["nmr reaction list", `#/p/${NMR}/reaction`, /°C/],
  ["history", `#/p/${P}/history`, /History/],
  ["import", `#/p/${P}/import?step=source`, /Where are the reads/],
  ["interpret gallery", `#/p/${P}/interpret`, /Group fits/],
  ["interpret group", `#/p/${P}/interpret?g=10_1`, /Group fit · kinetic time course/],
  ["interpret series", `#/p/${P}/interpret?s=10-80c`, /Temperature series/],
  ["not readable", "#/p/SMF.03.002/count", /Can't read/],
];

for (const [name, hash, text] of ROUTES) {
  test(`route: ${name}`, async ({ page }) => {
    const errors = watchErrors(page);
    let h = hash;
    if (hash.endsWith("rx=")) {
      // the first reaction in the tree
      await open(page, `#/p/${P}/count`);
      const href = await page.locator("#view a[href*='rx=']").first().getAttribute("href");
      h = href!;
    }
    await open(page, h);
    await expect(page.locator("#view")).toContainText(text);
    expect(errors, errors.join("\n")).toEqual([]);
  });
}

test("NMR reaction page", async ({ page }) => {
  const errors = watchErrors(page);
  await open(page, `#/p/${NMR}/reaction`);
  await page.locator("#view a[href*='nx=']").first().click();
  await expect(page.locator("#view")).toContainText(/Reaction fit|reaction fit/);
  expect(errors).toEqual([]);
});

test("keyboard: / opens search, M switches mode, arrows walk versions", async ({ page }) => {
  await open(page, `#/p/${P}/group?g=10_1&d=1`);
  await page.waitForTimeout(300);
  await page.locator("body").press("/");
  await expect(page.locator(".search, [role=dialog]").first()).toBeVisible();
  await page.keyboard.press("Escape");
  await page.locator("#view h1, #view").first().click({ position: { x: 5, y: 5 } }).catch(() => {});
  await page.keyboard.press("m");
  await expect(page).toHaveURL(/\/interpret/);
  await expect(page.locator("#view")).toContainText("Group fit · kinetic time course");
  await page.keyboard.press("m");
  await expect(page).not.toHaveURL(/\/interpret/);
});

test("keyboard: N goes to the next item waiting, A accepts it", async ({ page }) => {
  await open(page, `#/p/${P}/group`);
  await page.keyboard.press("n");
  await expect(page).toHaveURL(/g=[^&]+.*d=1|d=1.*g=/);
  await expect(page.locator(".vbar, #view").first()).toContainText(/Accept/);
  await page.waitForTimeout(300);
  const url = page.url();
  // Accept moves on to the next item waiting
  await page.keyboard.press("a");
  await expect(page.locator(".toast").first()).toContainText(/Accepted/);
  await expect.poll(() => page.url()).not.toBe(url);
});

test("arrows step between sibling pages", async ({ page }) => {
  await open(page, `#/p/${P}/group?g=10_1&d=1`);
  await page.waitForTimeout(300);
  await page.keyboard.press("ArrowRight");
  await expect(page).not.toHaveURL(/g=10_1&/);
  await expect(page.locator("#view")).toContainText("15_1");
  await page.waitForTimeout(300);
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/g=10_1/);
});

test("group fit: stage suggestions, re-fit, accept", async ({ page }) => {
  await open(page, `#/p/${P}/group?g=25_4&d=1`);
  const stage = page.getByRole("button", { name: /Stage \d+ suggestion/ });
  if (await stage.count()) {
    await stage.first().click();
    await page.getByRole("button", { name: /Re-fit/ }).first().click();
    await expect(page.locator("#view")).toContainText(/What changed/, { timeout: 10_000 });
  }
  await page.keyboard.press("a");
  await expect(page.locator(".toast").first()).toBeVisible();
});

test("create wizard: list, read names, fill, group, import", async ({ page }) => {
  await open(page, `#/p/${P}/import?step=source`);
  await page.getByRole("button", { name: "List folder and pair reads" }).click();
  await expect(page.locator("#view")).toContainText("84 pairs");
  await page.getByRole("link", { name: /Extract from names/ }).first().click();
  await page.getByRole("button", { name: "Apply to table" }).click();
  const view = page.locator("#view");
  for (let i = 0; i < 5 && !(await view.textContent())!.includes("84 of 84 names read"); i++) {
    const add = page.getByRole("button", { name: "Add a pattern for names like this" });
    await add.click({ timeout: 5000 });
    await expect(view).not.toContainText(/not applied yet/);
    await page.waitForTimeout(600);
  }
  await expect(view).toContainText("84 of 84 names read");
  await page.getByRole("link", { name: /Fill details/ }).first().click();
  await page.getByRole("button", { name: "Use all suggestions" }).click();
  // each construct name the experiment doesn't know: use the one it does
  const use = page.getByRole("button", { name: /^Use 4U_wt/ });
  while (await use.count()) { const n = await use.count(); await use.first().click(); await expect(use).toHaveCount(n - 1); }
  await expect(page.locator("#view")).toContainText("nothing ✓");
  await page.getByRole("link", { name: /Reaction groups/ }).first().click();
  await page.getByRole("button", { name: "Find time courses" }).click();
  // type the times for one group, save a ladder, then fill the rest
  await page.getByRole("link", { name: "or type times" }).first().click();
  await page.getByPlaceholder("30s, 1min, 2min, 5min").fill("15s, 30s, 1min, 2min, 4min, 8min, 15min");
  await page.getByRole("button", { name: "Set", exact: true }).click();
  await expect(view.locator(".ladder").first()).toContainText("15 s");
  await page.getByPlaceholder("name, e.g. 45C standard").fill("smoke ladder");
  await page.getByPlaceholder(/30, 60, 120, 300/).fill("10, 20, 40, 80, 160, 320, 640");
  await page.getByRole("button", { name: "Save ladder" }).click();
  await expect(view.locator(".ladders")).toContainText("smoke ladder");
  await page.screenshot({ path: "test-results/groups-step.png", fullPage: true });
  await page.getByRole("button", { name: /Fill the rest with the first ladder that fits/ }).click();
  await page.getByRole("link", { name: /^\d?Create$|Create/ }).last().click();
  await expect(page.locator(".checks7 a.bad")).toHaveCount(0);
  await page.getByRole("button", { name: `Import into ${P}` }).click();
  await expect(page.locator("#view")).toContainText("84 samples created in 12 reaction groups");
});

test("create wizard: create a construct and a sequencing run the sheet names", async ({ page }) => {
  await open(page, `#/p/${P}/import?step=source`);
  await page.getByRole("button", { name: "List folder and pair reads" }).click();
  await page.getByRole("link", { name: /Extract from names/ }).first().click();
  await page.getByRole("button", { name: "Apply to table" }).click();
  const view = page.locator("#view");
  await page.getByRole("link", { name: /Fill details/ }).first().click();
  await expect(view).toContainText("Not in this experiment or the lab registry yet");
  await page.getByRole("button", { name: /Create construct/ }).first().click();
  const dialog = page.getByRole("dialog", { name: "New construct" });
  await dialog.getByLabel(/^family/).fill("EKC");
  await dialog.getByLabel(/^version/).fill("1");
  await dialog.getByLabel(/^sequence/).fill("ggaaACGUUCGAcgcuu");
  await dialog.getByRole("button", { name: "Number from the sequence" }).click();
  await expect(dialog).toContainText("17 bases · 4 5' primer · 8 target · 5 3' primer");
  await dialog.screenshot({ path: "test-results/new-construct.png" });
  await dialog.getByRole("button", { name: "Add construct" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(view).toContainText("New in this import:");
  await page.getByRole("button", { name: "＋ Sequencing run" }).click();
  const run = page.getByRole("dialog", { name: "New sequencing run" });
  for (const [f, v] of [["run_name", "MiSeq_261207"], ["date", "261207"], ["sequencer", "MiSeq"], ["run_manager", "EKC"]]) await run.getByLabel(new RegExp(`^${f}`)).fill(v);
  await run.getByRole("button", { name: "Add sequencing run" }).click();
  await expect(view).toContainText("MiSeq_261207");
  await page.screenshot({ path: "test-results/details-step.png", fullPage: true });
});

test("create wizard: assign an existing construct, and add entries from files", async ({ page }) => {
  await open(page, `#/p/${P}/import?step=source`);
  await page.getByRole("button", { name: "List folder and pair reads" }).click();
  await page.getByRole("link", { name: /Extract from names/ }).first().click();
  await page.getByRole("button", { name: "Apply to table" }).click();
  const view = page.locator("#view");
  await page.getByRole("link", { name: /Fill details/ }).first().click();
  await page.getByRole("button", { name: /Use an existing construct/ }).first().click();
  const dialog = page.getByRole("dialog", { name: "New construct" });
  await expect(dialog.getByRole("tab", { name: "Use an existing construct" })).toHaveAttribute("aria-selected", "true");
  await dialog.getByLabel("Search constructs").fill("hiv");
  await dialog.getByRole("button", { name: "Construct HIV_wt" }).click();
  await expect(dialog).toContainText("from 01.075.probe_more_HIV");
  await dialog.screenshot({ path: "test-results/use-existing-construct.png" });
  await dialog.getByRole("button", { name: "Use HIV_wt for these samples" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(view).not.toContainText("Not in this experiment or the lab registry yet");
  await expect(view).toContainText("New in this import:");

  await page.getByRole("button", { name: /From files/ }).click();
  await page.getByLabel("Entry files or folder").fill("~/entries");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect(view).toContainText("DEL14");
  await expect(view).toContainText("nt_info base 31 is G");
});

test("create wizard: use an existing buffer for a name the lab doesn't know", async ({ page }) => {
  await open(page, `#/p/${P}/import?step=source`);
  await page.getByRole("button", { name: "List folder and pair reads" }).click();
  await page.getByRole("link", { name: /Extract from names/ }).first().click();
  await page.getByRole("button", { name: "Apply to table" }).click();
  const view = page.locator("#view");
  await page.getByRole("link", { name: /Fill details/ }).first().click();
  await view.locator(".fillbar select").selectOption("buffer");
  await view.locator(".fillbar input").fill("pH6.4_old");
  await page.getByRole("button", { name: "Set on all rows" }).click();
  await page.getByRole("button", { name: "Use an existing buffer…" }).click();
  const dialog = page.getByRole("dialog", { name: "New buffer" });
  await expect(dialog.getByRole("tab", { name: "Use an existing buffer" })).toHaveAttribute("aria-selected", "true");
  await dialog.getByRole("button", { name: "Buffer HIV_pH6.4" }).click();
  await expect(dialog).toContainText("150 mM bis-tris, 25 mM NaCl");
  await dialog.screenshot({ path: "test-results/use-existing-buffer.png" });
  await dialog.getByRole("button", { name: "Use HIV_pH6.4 for these samples" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(view).toContainText("New in this import:");
  await expect(view.locator(".tag", { hasText: "HIV_pH6.4" })).toHaveCount(1);
});

test("sidebar: the open experiment and its group collapse, and open again when you go to another group", async ({ page }) => {
  await open(page, `#/p/${P}/group?g=10_1&d=1`);
  const pj = page.locator("#ltree .pj.cur");
  await expect(pj).toContainText("049 · 3.3 h");
  await pj.getByRole("button", { name: "Collapse" }).nth(1).click();
  await expect(pj).not.toContainText("049 · 3.3 h");
  await pj.locator(".pjh .tc").click();
  await expect(pj.locator(".ti")).toHaveCount(1);
  await pj.locator(".pjh .tc").click();
  await expect(pj.locator(".pjh .tc")).toHaveText("▾");
  await open(page, `#/p/${P}/group?g=15_1&d=1`);
  await expect(pj.getByRole("button", { name: "Collapse" })).toHaveCount(2);
});

test("mutation count: select every sequencing sample shown, then clear", async ({ page }) => {
  await open(page, `#/p/${P}/count`);
  const all = page.getByRole("checkbox", { name: "Select every sequencing sample shown" });
  const rows = page.locator("#view tbody tr.click input[type=checkbox]");
  // The table fills in as the experiment loads: wait for every row.
  await expect(rows).toHaveCount(96);
  const n = 96;
  await all.check();
  await expect(page.locator("#view tbody tr.click input[type=checkbox]:checked")).toHaveCount(n);
  await rows.first().uncheck();
  await expect(all).toHaveJSProperty("indeterminate", true);
  await all.check();
  await all.uncheck();
  await expect(page.locator("#view tbody tr.click input[type=checkbox]:checked")).toHaveCount(0);
  // Under a filter it selects only the rows shown.
  await page.getByRole("button", { name: /Not run/ }).click();
  await expect.poll(() => rows.count()).toBeLessThan(n);
  const shown = await rows.count();
  await all.check();
  await expect(page.locator("#view tbody tr.click input[type=checkbox]:checked")).toHaveCount(shown);
});

test("lab registry: add a sequencing run", async ({ page }) => {
  await open(page, "#/lab?tab=registry&kind=seqruns");
  await page.getByRole("button", { name: "Add sequencing run…" }).click();
  for (const [f, v] of [["Run name", "261207_M05164"], ["Date (YYMMDD)", "261207"], ["Sequencer", "MiSeq"], ["Run manager", "EKC"]]) await page.getByLabel(f).fill(v);
  await page.getByRole("button", { name: "Add to the lab registry" }).click();
  await expect(page.locator("#view")).toContainText("261207_M05164");
});

test("interpret compare: tick two, compare", async ({ page }) => {
  await open(page, `#/p/${P}/interpret`);
  const ticks = page.locator("#view .icard input[type=checkbox]");
  await ticks.nth(1).check();
  await ticks.nth(2).check();
  await page.locator("#actionbar, .actionbar, body").getByRole("link", { name: "Compare", exact: true }).click();
  await expect(page.locator("#view h1")).toHaveText("Compare");
  await expect(page.locator("#view")).toContainText("Settings");
});

test("mutation count on Quest: the Tasks panel shows where each sample is", async ({ page }) => {
  await open(page, `#/p/${P}/count`);
  const rows = page.locator("#view tbody tr.click input[type=checkbox]");
  await expect(rows).toHaveCount(96);
  await rows.nth(0).check();
  await rows.nth(1).check();
  await rows.nth(2).check();
  await page.getByRole("button", { name: /^Run mut/i }).click();
  const sheet = page.getByRole("dialog", { name: "Run" });
  await sheet.getByRole("button", { name: "Quest", exact: true }).click();
  await sheet.getByRole("button", { name: "Run on Quest" }).click();
  const samples = page.getByRole("list", { name: "Samples" }).first();
  await expect(samples.locator("li")).toHaveCount(3);
  await expect(samples.locator("li[data-stage=aligning]")).toHaveCount(1, { timeout: 10_000 });
  await expect(samples).toContainText("ShapeMapper aligning");
  await expect(samples).toContainText("waiting for the samples before it");
  // The Mutation count table says the same for each sample's row.
  await expect(page.locator("#view tbody [data-stage=aligning]")).toHaveCount(1);
  await expect(page.locator("#view tbody [data-stage=waiting]")).toHaveCount(2);
  // An open task log follows the task.
  await page.locator(".trow", { has: samples }).locator(".row").first().click();
  await expect(page.locator(".trow pre.log")).toContainText(": aligning");
  await expect(samples.locator("li[data-stage=counted]")).toHaveCount(1, { timeout: 10_000 });
  await expect(samples).toContainText("ShapeMapper counting");
  await expect(page.locator(".trow pre.log")).toContainText(": counted", { timeout: 10_000 });
  await expect(page.locator("#view tbody [data-stage=counting]")).toHaveCount(1);
  await page.screenshot({ path: "test-results/quest-stages.png" });
  await expect(samples.locator("li[data-stage=fetching]")).toHaveCount(3, { timeout: 10_000 });
});

test("the sidebar shows the nerd version", async ({ page }) => {
  await open(page, "#/");
  await expect(page.locator(".lb-top .logo .ver")).toHaveText(/^v\d+\.\d+\.\d+/);
  await page.locator(".lb-top").screenshot({ path: "test-results/version.png" });
});

test("group fit: choose the global round's sites by base and round-1 R²", async ({ page }) => {
  await open(page, `#/p/${P}/group?run=timecourse&on=group/25_4,group/37_4`);
  const box = page.getByRole("region", { name: "Global fit sites" });
  await expect(box).toBeVisible();
  const rows = box.locator(".gsprev tr");
  await expect(rows).toHaveCount(2);
  await expect(rows.first()).toContainText(/\d+ of \d+ sites/);
  const all = Number((await rows.first().locator("td.tabnum").innerText()).match(/of (\d+)/)![1]);
  await box.getByRole("button", { name: "A/C only", exact: true }).click();
  await expect(box.getByRole("button", { name: "A", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(box.getByRole("button", { name: "G", exact: true })).toHaveAttribute("aria-pressed", "false");
  const ac = Number((await rows.first().locator("td.tabnum b").innerText()));
  expect(ac).toBeLessThan(all);
  await box.getByLabel("Minimum round-1 R²").fill("0.99");
  await expect.poll(async () => Number(await rows.first().locator("td.tabnum b").innerText())).toBeLessThanOrEqual(ac);
  await expect(page.locator(".sh-foot")).toContainText("engine_options.global_filters.bases=A,C");
  await expect(page.locator(".sh-foot")).toContainText("engine_options.global_filters.r2_threshold=0.99");
  await box.screenshot({ path: "test-results/global-sites.png" });
});

test("mutation count on Quest: cancel the rest, keeping what finished", async ({ page }) => {
  await open(page, `#/p/${P}/count`);
  const rows = page.locator("#view tbody tr.click input[type=checkbox]");
  await expect(rows).toHaveCount(96);
  for (const i of [0, 1, 2, 3]) await rows.nth(i).check();
  await page.getByRole("button", { name: /^Run mut/i }).click();
  const sheet = page.getByRole("dialog", { name: "Run" });
  await sheet.getByRole("button", { name: "Quest", exact: true }).click();
  await sheet.getByRole("button", { name: "Run on Quest" }).click();
  const samples = page.getByRole("list", { name: "Samples" }).first();
  await expect(samples.locator("li[data-stage=counted]")).toHaveCount(1, { timeout: 10_000 });
  page.once("dialog", (d) => { expect(d.message()).toContain("3 of 4 samples have not finished"); d.accept(); });
  await page.locator(".trow", { has: samples }).getByRole("button", { name: "Cancel" }).click();
  await expect(page.locator(".toasts, body")).toContainText("Task cancelled");
  const after = page.locator(".trow", { hasText: "Cancelled; what it finished is kept" }).getByRole("list", { name: "Samples" });
  await expect(after.locator("li[data-stage=done]")).toHaveCount(1);
  await expect(after.locator("li[data-stage=not_run]")).toHaveCount(3);
  await expect(after).toContainText("not run (cancelled before its turn)");
});

test("count page: mutations per read, every mutation and G→A", async ({ page }) => {
  await open(page, `#/p/${P}/count`);
  await page.locator("#view tbody tr.click").nth(3).locator("td").nth(2).click();
  await expect(page.getByText("Mutations per read")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("rect[data-series=modrate]").first()).toBeVisible();
  await expect(page.locator("rect[data-series=GAmodrate]").first()).toBeVisible();
  await expect(page.locator(".legend span", { hasText: "G→A only (N7)" })).toBeVisible();
  await page.locator("rect[data-series=modrate]").first().scrollIntoViewIfNeeded();
  await page.screenshot({ path: "test-results/muthist.png" });
});
