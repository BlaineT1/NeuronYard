// Drives the real app with Playwright and saves screenshots.
//
//   node scripts/ui-test.mjs <work dir> train      existing AI: open it, train the next version, compare, ask
//   node scripts/ui-test.mjs <work dir> create     full Create AI wizard with Claude (needs an API key)
//
// The app gets its own settings folder inside <work dir>, so your real list of AIs is untouched.
// Run `npm run build` first.
import { _electron as electron } from "playwright-core";
import { mkdirSync, writeFileSync, existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const work = resolve(process.argv[2] ?? "ui-test-work");
const mode = process.argv[3] ?? "train";
const shots = join(work, "screenshots");
const userData = join(work, "userdata");
mkdirSync(shots, { recursive: true });
mkdirSync(userData, { recursive: true });

let n = 0;
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

async function main() {
  if (mode === "train" || mode === "resume") {
    const aiDir = process.argv[4];
    if (!aiDir || !existsSync(join(aiDir, "neuronyard.json"))) throw new Error("train mode needs the AI folder as 3rd argument");
    writeFileSync(join(userData, "registry.json"), JSON.stringify({ ais: [{ id: "test-ai", dir: aiDir }] }));
  }
  const app = await electron.launch({ args: ["."], env: { ...process.env, NY_USER_DATA: userData } });
  const page = await app.firstWindow();
  page.on("console", (m) => m.type() === "error" && log("console error:", m.text()));
  page.on("pageerror", (e) => log("page error:", e.message));
  await page.setViewportSize({ width: 1440, height: 920 }).catch(() => {});
  const shot = async (name) => {
    const p = join(shots, `${String(++n).padStart(2, "0")}-${name}.png`);
    await page.screenshot({ path: p });
    log("screenshot", p);
  };
  try {
    await page.locator(".page-head h1", { hasText: "Your AIs" }).waitFor({ timeout: 30000 });
    await page.waitForTimeout(2500); // first GPU stats
    await shot("home");
    if (mode === "train") await trainFlow(page, shot);
    else if (mode === "resume") await resumeFlow(page, shot);
    else await createFlow(page, shot);
  } finally {
    await app.close();
  }
}

async function trainFlow(page, shot) {
  await page.locator(".ai-card").first().click();
  await page.locator(".tabs").waitFor();
  await page.waitForTimeout(500);
  await shot("versions");
  await page.locator(".ai-hero").getByRole("button", { name: /^Train V\d+/ }).click();
  await page.getByText("Start from").waitFor();
  const steps = page.locator(".modal label", { hasText: "Steps" }).locator("input");
  await steps.fill(process.env.NY_TEST_STEPS ?? "3000");
  await shot("train-dialog");
  await page.locator(".modal").getByRole("button", { name: /^Start V\d+/ }).click();
  await page.locator(".dash").waitFor();
  await page.waitForFunction(() => document.querySelectorAll(".compare-row").length > 0 || parseInt(document.querySelector(".ring-pct")?.textContent ?? "0") > 0, null, { timeout: 60000 });
  await page.waitForTimeout(6000);
  await shot("training-live");
  await page.waitForTimeout(6000);
  await shot("training-live-2");
  await page.locator(".hero .badge.tone-good, .hero .badge.tone-bad").first().waitFor({ timeout: 15 * 60 * 1000 });
  await page.waitForTimeout(1500);
  await shot("training-done");
  await page.locator(".dash").screenshot({ path: join(shots, `${String(++n).padStart(2, "0")}-dashboard-full.png`) });
  const askBtn = page.getByRole("button", { name: /^Talk to V/ });
  if (await askBtn.count()) {
    await askBtn.first().click();
    await page.locator(".ask-input input").fill("Hi! Who are you?");
    await page.getByRole("button", { name: "Send" }).click();
    await page.locator(".turn.ai .text:not(.typing)").first().waitFor({ timeout: 120000 });
    await shot("ask");
  }
  await page.locator(".tabs button", { hasText: "Versions" }).click();
  await page.waitForTimeout(800);
  await shot("versions-after");
  await page.locator(".tabs button", { hasText: "Code" }).click();
  await page.waitForTimeout(800);
  await shot("code");
}

/** Start a run, Stop & save it partway (accepting the confirm), then Resume it to the end. */
async function resumeFlow(page, shot) {
  page.on("dialog", (d) => {
    log("dialog:", d.message().split("\n")[0]);
    void d.accept();
  });
  await page.locator(".ai-card").first().click();
  await page.locator(".tabs").waitFor();
  await page.locator(".ai-hero").getByRole("button", { name: /^Train V\d+/ }).click();
  await page.getByText("Start from").waitFor();
  await page.locator(".modal label", { hasText: "Steps" }).locator("input").fill(process.env.NY_TEST_STEPS ?? "1200");
  await page.locator(".modal label", { hasText: "Evaluate every" }).locator("input").fill("200");
  await page.locator(".modal").getByRole("button", { name: /^Start V\d+/ }).click();
  await page.locator(".dash").waitFor();
  // Wait until it is past the first evaluation (so a checkpoint exists), then stop it.
  await page.waitForFunction(() => parseInt(document.querySelector(".ring-pct")?.textContent ?? "0") >= 25 || !!document.querySelector(".hero .badge.tone-bad"), null, { timeout: 10 * 60 * 1000 });
  if (await page.locator(".hero .badge.tone-bad").count()) {
    await shot("run-failed");
    throw new Error("the run failed before it could be stopped: " + (await page.locator(".alert.bad").first().innerText().catch(() => "")));
  }
  await shot("before-stop");
  await page.locator(".hero").getByRole("button", { name: /Stop/ }).click();
  await page.locator(".hero .badge.tone-warn, .hero .badge.tone-good, .hero .badge.tone-bad").first().waitFor({ timeout: 5 * 60 * 1000 });
  await page.waitForTimeout(1500);
  await shot("stopped");
  const resume = page.locator(".ai-hero").getByRole("button", { name: /^Resume V\d+/ });
  await resume.waitFor({ timeout: 30000 });
  await shot("resume-offered");
  await resume.click();
  await page.locator(".dash").waitFor();
  await page.waitForTimeout(5000);
  await shot("resumed-live");
  await page.locator(".hero .badge.tone-good, .hero .badge.tone-bad").first().waitFor({ timeout: 15 * 60 * 1000 });
  await page.waitForTimeout(1500);
  await shot("resumed-done");
  await page.locator(".tabs button", { hasText: "Versions" }).click();
  await page.waitForTimeout(800);
  await shot("versions-after");
}

async function createFlow(page, shot) {
  const name = process.env.NY_TEST_NAME ?? "TestBot";
  const dataPath = process.env.NY_TEST_DATA;
  const folder = join(work, "ais", name);
  if (!dataPath) throw new Error("set NY_TEST_DATA to a data file");
  await page.locator(".side-create").click();
  await page.getByPlaceholder("e.g. Kevin").fill(name);
  await page.locator(".kind", { hasText: process.env.NY_TEST_KIND ?? "Chatbot" }).click();
  await page.locator("textarea").first().fill(process.env.NY_TEST_DESC ?? "A friendly little helper that answers short questions.");
  await shot("wizard-1");
  await page.getByRole("button", { name: "Next" }).click();
  const folderInput = page.locator(".wizard-body input.mono").first();
  await folderInput.fill(folder);
  await shot("wizard-2");
  await page.getByRole("button", { name: "Next" }).click();
  await page.getByPlaceholder("C:\\path\\to\\data").fill(dataPath);
  await shot("wizard-3");
  await page.getByRole("button", { name: "Next" }).click();
  if (process.env.NY_TEST_FINETUNE) await page.locator(".kind", { hasText: "From a small open model" }).click();
  const steps = page.locator(".form-grid label", { hasText: "Steps" }).locator("input");
  await steps.fill(process.env.NY_TEST_STEPS ?? "1500");
  await page.waitForTimeout(300);
  await shot("wizard-4");
  await page.getByRole("button", { name: "Next" }).click();
  await shot("wizard-5");
  await page.getByRole("button", { name: "Generate code" }).click();
  await page.locator(".codegen").waitFor({ timeout: 30000 });
  await page.waitForTimeout(20000);
  await shot("codegen-writing");
  await page.locator(".codegen-hero:not(.is-live)").waitFor({ timeout: 15 * 60 * 1000 });
  await shot("codegen-result");
  const train = page.locator(".codegen").getByRole("button", { name: "Train V1" });
  if (!(await train.count())) throw new Error("code generation failed; see the screenshot");
  await train.click();
  await page.locator(".dash").waitFor();
  await page.waitForTimeout(8000);
  await shot("v1-training");
  await page.locator(".hero .badge.tone-good, .hero .badge.tone-bad").first().waitFor({ timeout: 20 * 60 * 1000 });
  await page.waitForTimeout(1500);
  await shot("v1-done");
  // Train V2, continuing from V1.
  await page.locator(".dash").getByRole("button", { name: "Train V2" }).click();
  await page.locator(".modal").getByRole("button", { name: "Start V2" }).click();
  await page.waitForTimeout(8000);
  await shot("v2-training");
  await page.locator(".hero .badge.tone-good, .hero .badge.tone-bad").first().waitFor({ timeout: 20 * 60 * 1000 });
  await page.waitForTimeout(1500);
  await shot("v2-done");
  await page.locator(".dash").screenshot({ path: join(shots, `${String(++n).padStart(2, "0")}-v2-dashboard-full.png`) });
  const ask = page.getByRole("button", { name: /^Talk to V/ });
  if (await ask.count()) {
    await ask.first().click();
    await page.locator(".ask-input input").fill("Hi! Who are you?");
    await page.getByRole("button", { name: "Send" }).click();
    await page.locator(".turn.ai .text:not(.typing)").first().waitFor({ timeout: 180000 });
    await shot("ask");
  }
  const settings = JSON.parse(readFileSync(join(folder, "neuronyard.json"), "utf8"));
  log("codegen:", JSON.stringify(settings.codegen));
}

main().catch((e) => {
  console.error("UI TEST FAILED:", e);
  process.exit(1);
});
