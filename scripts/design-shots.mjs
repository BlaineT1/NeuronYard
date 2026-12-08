// Full-resolution screenshots of the UI preview (npm run preview:ui) using Edge.
//   node scripts/design-shots.mjs <out dir> <url path>=<name> ...
import { chromium } from "playwright-core";
import { join } from "node:path";
const [out, ...pages] = process.argv.slice(2);
const browser = await chromium.launch({ channel: "msedge" });
const page = await browser.newPage({ viewport: { width: Number(process.env.W ?? 1440), height: Number(process.env.H ?? 900) }, deviceScaleFactor: 1 });
page.on("pageerror", (e) => console.log("page error:", e.message));
for (const spec of pages) {
  const [path, name, ...actions] = spec.split("|");
  await page.goto("http://localhost:5199" + path);
  await page.waitForTimeout(1500);
  for (const a of actions) {
    if (a.startsWith("click:")) await page.locator(a.slice(6)).first().click();
    else if (a.startsWith("text:")) await page.getByText(a.slice(5), { exact: true }).first().click();
    else if (a.startsWith("wait:")) await page.waitForTimeout(Number(a.slice(5)));
    else if (a.startsWith("fill:")) { const [sel, val] = a.slice(5).split("="); await page.locator(sel).first().fill(val); }
    else if (a.startsWith("scroll:")) await page.locator(".content").evaluate((el, y) => el.scrollTo(0, y), Number(a.slice(7)));
  }
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(400);
  await page.screenshot({ path: join(out, name + ".png") });
  console.log("saved", name);
}
await browser.close();
