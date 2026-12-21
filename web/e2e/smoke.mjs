// End-to-end smoke test: every page renders, its main feature works, no console errors, works on mobile width.
//   node web/e2e/smoke.mjs http://127.0.0.1:8765/      (needs `npm i playwright` and `npx playwright install chromium`)
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const BASE = (process.argv[2] || 'http://127.0.0.1:8765/').replace(/\/?$/, '/');
const PUBLIC = process.argv.includes('--public');
const SLOW = process.argv.includes('--slow');         // delay every data file, as on a slow network (catches renders racing navigation)   // public licence profile: restricted features must show a withheld notice
const results = [];
const check = async (name, fn) => { try { await fn(); results.push(['ok', name]); } catch (e) { results.push(['FAIL', name, String(e.message).split('\n')[0]]); } };
const expect = (c, m) => { if (!c) throw new Error(m); };

const browser = await chromium.launch();
for (const vp of [{ width: 1366, height: 900, label: 'desktop' }, { width: 390, height: 844, label: 'mobile' }]) {
  const page = await browser.newPage({ viewport: vp });
  if (SLOW) await page.route('**/data/*.json', async (r) => { await new Promise((ok) => setTimeout(ok, 700)); await r.continue(); });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  const go = async (r) => { await page.goto(`${BASE}#/${r}`); await page.waitForFunction(() => !document.querySelector('main .loading'), null, { timeout: 30000 }); };
  const L = vp.label;
  await check(`${L}: overview renders headline, KPIs and charts`, async () => {
    await go('overview'); expect(await page.locator('main h1').count() === 1, 'no h1');
    expect(await page.locator('.kpi').count() >= 4, 'KPIs missing');
    expect(await page.locator('#spreadChart svg').count() >= 1 || (await page.locator('main').innerText()).includes('In this public build'), 'no spread chart or public-build summary');
  });
  await check(`${L}: map draws countries, layer switch and country search open details`, async () => {
    await go('map'); const n = await page.locator('#mapBox path.country').count(); expect(n > 150, `only ${n} countries`);
    await page.selectOption('#layer', 'named');
    await page.fill('#countrySearch', 'Mexico'); await page.dispatchEvent('#countrySearch', 'change');
    await page.waitForSelector('#countryPanel h2:text("Mexico")', { timeout: 5000 });
  });
  await check(`${L}: World Bank tariff layer shades most economies and fills the country panel`, async () => {
    await go('map'); const v = await page.locator('#layer option[value^="wdi:simple_mean:"]').first().getAttribute('value');
    expect(v, 'no World Bank tariff layer'); await page.selectOption('#layer', v);
    const shaded = await page.locator('#mapBox path.country').evaluateAll((ps) => ps.filter((x) => x.getAttribute('fill') && !x.getAttribute('fill').includes('panel2')).length);
    expect(shaded > 100, `only ${shaded} countries shaded`);
    await page.fill('#countrySearch', 'Brazil'); await page.dispatchEvent('#countrySearch', 'change');
    await page.waitForSelector('#countryPanel h2:text("Brazil")', { timeout: 5000 });
    expect((await page.locator('#countryPanel').innerText()).includes('Applied tariff, simple mean'), 'no World Bank row in panel');
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click('[data-dl="wdi_tariff_rates"][data-fmt="csv"]')]);
    expect(/\.csv$/.test(dl.suggestedFilename()), 'bad WDI filename');
  });
  await check(`${L}: dollar index chart (Federal Reserve Board) renders on the timeline`, async () => {
    await go('timeline'); expect(await page.locator('#dollarChart svg path').count() >= 1, 'no dollar chart');
    expect((await page.locator('main').innerText()).includes('Federal Reserve Board'), 'no Fed source badge');
  });
  await check(`${L}: navigation calls the search "Source search", not an AI assistant`, async () => {
    const nav = await page.locator('nav').first().innerText(); expect(nav.includes('Source search'), 'nav label');
    await go('research'); expect((await page.locator('main').innerText()).includes('not generative AI'), 'no not-generative notice');
  });
  await check(`${L}: company page shows 10-K data and switches company`, async () => {
    await go('companies'); expect(await page.locator('.hit blockquote').count() >= 1, 'no quotes');
    await page.selectOption('#co', { index: 3 }); expect(await page.locator('#coBody h2').count() === 1, 'company not shown');
  });
  await check(`${L}: timeline filters by text and links to official sources`, async () => {
    await go('timeline'); const all = await page.locator('.tl-item').count(); expect(all >= 10, `only ${all} events`);
    await page.fill('#q', 'steel'); const f = await page.locator('.tl-item').count(); expect(f >= 1 && f < all, `filter gave ${f}`);
    expect(await page.locator('.tl-item a[href^="https://www.federalregister.gov"]').count() >= 1, 'no FR link');
  });
  if (PUBLIC) {
    await check(`${L}: industry impact (BLS prices) shows a table, a CI chart, filters and the index chart`, async () => {
      await go('industries'); expect((await page.locator('main h1').innerText()).includes('prices'), 'not the price version');
      expect(await page.locator('#pTbl tbody tr').count() >= 20, 'too few industries');
      expect(await page.locator('#pChart circle').count() >= 20, 'CI chart missing');
      await page.selectOption('#pgrp', 'origin'); expect(await page.locator('#pTbl tbody tr').count() >= 5, 'origin group empty');
      await page.selectOption('#pser', 'PCU331110331110'); expect(await page.locator('#pTbl tbody tr').count() >= 10, 'per-index view missing events');
      expect(await page.locator('#pLine svg path').count() >= 1, 'index chart missing');
      const [dl] = await Promise.all([page.waitForEvent('download'), page.click('[data-dl="price_effects"][data-fmt="csv"]')]);
      expect(/\.csv$/.test(dl.suggestedFilename()), 'bad filename');
    });
    await check(`${L}: what-if (BLS prices) gives a labelled scenario and warns on extrapolation`, async () => {
      await go('whatif'); expect((await page.locator('main').innerText()).includes('not a forecast'), 'no disclaimer');
      expect(await page.locator('#wiTbl tbody tr').count() >= 20, 'no scenario rows');
      await page.fill('#wr', '60'); await page.click('#wgo');
      expect((await page.locator('#wiWarn').innerText()).includes('extrapolation'), 'no extrapolation warning');
      await page.fill('#wr', '0'); await page.click('#wgo');
      expect((await page.locator('#wiWarn').innerText()).includes('above 0'), 'no error on zero rate');
    });
    await check(`${L}: company page links each company to its industry's BLS prices`, async () => {
      await go('companies'); await page.selectOption('#co', { index: 6 });
      expect(await page.locator('#coPrices tbody tr').count() >= 10, 'no industry price rows');
      expect((await page.locator('#coPrices').innerText()).includes('Iron and steel'), 'Nucor not linked to steel');
    });
    await check(`${L}: source search answers, scopes to a named company, and declines off-topic questions`, async () => {
      await go('research'); await page.waitForSelector('#rBody .badges', { timeout: 30000 });
      await page.fill('#rq', 'What tariff rate did Proclamation 9705 set on imports of steel?'); await page.click('#rgo');
      expect((await page.locator('#rBody').innerText()).toLowerCase().includes('25 percent'), 'steel rate not found');
      await page.fill('#rq', 'Nike tariffs on footwear'); await page.click('#rgo');
      expect((await page.locator('#rBody').innerText()).includes('only the 10-K of NKE'), 'not scoped to Nike');
      await page.fill('#rq', 'What is the best recipe for chocolate chip cookies?'); await page.click('#rgo');
      expect((await page.locator('#rBody').innerText()).includes('No supported answer'), 'did not decline');
    });
  } else {
  await check(`${L}: industry impact table + CI chart, industry filter`, async () => {
    await go('industries'); expect(await page.locator('#carTbl tbody tr').count() >= 40, 'too few industries');
    expect(await page.locator('#carChart circle').count() >= 40, 'chart missing');
    await page.selectOption('#ind', { index: 1 }); expect(await page.locator('#carTbl tbody tr').count() >= 10, 'industry view missing events');
  });
  await check(`${L}: what-if produces a labelled scenario and warns on extrapolation`, async () => {
    await go('whatif'); expect((await page.locator('main').innerText()).includes('not a forecast'), 'no disclaimer');
    await page.fill('#wr', '60'); await page.click('#wgo');
    expect(await page.locator('#wiTbl tbody tr').count() >= 5, 'no scenario rows');
    expect((await page.locator('#wiWarn').innerText()).includes('extrapolation'), 'no extrapolation warning');
  });
  }
  await check(`${L}: research returns cited passages and refuses nonsense`, async () => {
    await go('overview'); await go('research'); await page.waitForSelector('#rBody .badges', { timeout: 30000 });
    await page.fill('#rq', 'additional duty on products of China'); await page.click('#rgo');
    expect(await page.locator('.hit').count() >= 1, 'no hits'); expect(await page.locator('.hit a[href^="https://"]').count() >= 1, 'no citation link');
    await page.fill('#rq', 'zebra quokka xylophone'); await page.click('#rgo');
    expect((await page.locator('#rBody').innerText()).includes('No supported answer'), 'did not refuse');
  });
  await check(`${L}: no page is wider than the screen`, async () => {
    for (const r of ['overview', 'map', 'timeline', 'industries', 'companies', 'whatif', 'research', 'methodology']) {
      await go(r); const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(over <= 1, `${r} overflows by ${over}px`);
    }
  });
  await check(`${L}: methodology lists every dataset with licence`, async () => {
    await go('methodology'); expect(await page.locator('main table tbody tr').count() >= 5, 'dataset table short');
  });
  await check(`${L}: theme toggle switches and persists`, async () => {
    const before = await page.getAttribute('html', 'data-theme'); await page.click('#themeBtn');
    const after = await page.getAttribute('html', 'data-theme'); expect(before !== after, 'theme did not change');
    await page.reload(); expect(await page.getAttribute('html', 'data-theme') === after, 'theme not persisted');
  });
  await check(`${L}: CSV download works`, async () => {
    await go('timeline'); const [dl] = await Promise.all([page.waitForEvent('download'), page.click('[data-dl="events"][data-fmt="csv"]')]);
    expect(/\.csv$/.test(dl.suggestedFilename()), 'bad filename');
  });
  await check(`${L}: no console errors`, async () => { expect(!errors.length, errors.slice(0, 3).join(' | ')); });
  await page.close();
}
await browser.close();
for (const r of results) console.log(r.join(' · '));
const failed = results.filter((r) => r[0] === 'FAIL').length;
console.log(`# e2e ${results.length - failed}/${results.length} passed`);
process.exit(failed ? 1 : 0);
