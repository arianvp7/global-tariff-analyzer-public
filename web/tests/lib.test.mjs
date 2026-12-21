import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pct, signif, toCSV, filterRows, stem, terms, buildIndex, search, exposureFor, project, latestDate } from '../js/lib.mjs';

const DATA = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'data');
const read = (n) => (fs.existsSync(path.join(DATA, `${n}.json`)) ? JSON.parse(fs.readFileSync(path.join(DATA, `${n}.json`), 'utf8')) : null);

test('formatters and significance', () => {
  assert.equal(pct(0.01234), '1.23%'); assert.equal(pct(null), '—'); assert.equal(pct(NaN), '—');
  assert.equal(signif(0.01, 0.02), true); assert.equal(signif(-0.02, -0.01), true); assert.equal(signif(-0.01, 0.01), false);
});

test('CSV escapes quotes, commas and newlines', () => {
  const csv = toCSV([{ a: 'x,y', b: 'he said "hi"', c: 'l1\nl2', d: null }]);
  assert.equal(csv, 'a,b,c,d\n"x,y","he said ""hi""","l1\nl2",\n');
  assert.equal(toCSV([]), '');
});

test('filters by event, industry and date range', () => {
  const rows = [{ event_id: 'E1', industry: 'A', date: '2018-03-01' }, { event_id: 'E2', industry: 'B', date: '2019-05-10' }];
  assert.equal(filterRows(rows, { eventIds: ['E2'] }).length, 1);
  assert.equal(filterRows(rows, { industries: ['A'] })[0].event_id, 'E1');
  assert.equal(filterRows(rows, { from: '2019-01-01' }).length, 1);
  assert.equal(filterRows(rows, { to: '2018-12-31' })[0].event_id, 'E1');
});

test('stemming and stopwords', () => {
  assert.equal(stem('tariffs'), 'tariff'); assert.equal(stem('duties'), 'duty'); assert.equal(stem('imported'), 'import');
  assert.deepEqual(terms('What is the duty on the steel?'), ['duty', 'steel']);
});

test('BM25 ranks the passage with the rare matching term first, refuses unsupported queries', () => {
  const ps = [{ s: 'A', t: 'tariff on steel imports from all countries' }, { s: 'B', t: 'tariff tariff on furniture' }, { s: 'C', t: 'weather report' }];
  const idx = buildIndex(ps);
  const r = search(idx, ps, 'steel tariff', { minScore: 0 });
  assert.equal(r.hits[0].i, 0);
  assert.equal(search(idx, ps, 'quantum chromodynamics').hits.length, 0);
  assert.equal(search(idx, ps, 'the of and').terms.length, 0);
  assert.equal(search(idx, ps, 'tariff', { minScore: 0, sourceFilter: (s) => s === 'B' }).hits[0].i, 1);
});

const sens = { rows: [{ per_point: 0.001 }, { per_point: -0.001 }, { per_point: 0.0005 }, { per_point: 0.0 }], mean: 0.000125, low: -0.002, high: 0.002, n: 4, rate_min: 10, rate_max: 25, china_code: 156 };
test('what-if: exposure adds across chapters; projection scales by exposure x rate; warnings', () => {
  const rows = [{ partner_code: 156, industry: 'X', hs_chapter: '84', share: 0.2 }, { partner_code: 156, industry: 'X', hs_chapter: '85', share: 0.1 },
    { partner_code: 484, industry: 'X', hs_chapter: '84', share: 0.5 }];
  const all = exposureFor(rows, 156, []); assert.ok(Math.abs(all.get('X') - 0.3) < 1e-12);
  assert.ok(Math.abs(exposureFor(rows, 156, ['85']).get('X') - 0.1) < 1e-12);
  const p = project(sens, all, 20, 156);
  assert.ok(Math.abs(p.rows[0].central - 0.3 * 20 * sens.mean) < 1e-12);
  assert.ok(Math.abs(p.rows[0].low - 0.3 * 20 * sens.low) < 1e-12);
  assert.equal(p.rows[0].tag, 'scenario'); assert.equal(p.warnings.length, 0);
  const q = project(sens, exposureFor(rows, 484, []), 50, 484);
  assert.equal(q.warnings.length, 2);   // outside past rates + non-China partner
  assert.throws(() => project(sens, all, 0, 156), /positive/);
  assert.equal(project({ ...sens, n: 3 }, all, 20, 156).warnings.length, 1);
});

test('exported what-if matches the Python scenario module for China, all chapters (golden values)', { skip: !read('scenario_exposure') && 'no full-profile export' }, () => {
  const ex = read('scenario_exposure').data, s = read('scenario_sensitivity').data;
  const golden = JSON.parse(fs.readFileSync(path.join(DATA, '..', 'tests', 'golden_scenario.json'), 'utf8'));
  const out = project(s, exposureFor(ex.rows, 156, []), 25, 156);
  const by = Object.fromEntries(out.rows.map((r) => [r.industry, r]));
  for (const g of golden.rows) {
    assert.ok(by[g.industry], `missing ${g.industry}`);
    assert.ok(Math.abs(by[g.industry].exposure - g.exposure) < 1e-5, `${g.industry} exposure ${by[g.industry].exposure} vs ${g.exposure}`);
    assert.ok(Math.abs(by[g.industry].central - g.central) < 1e-6, `${g.industry} central`);
  }
});

test('manifest: every dataset has kind, licence and source; no raw Comtrade/Yahoo values', () => {
  const m = read('manifest'); if (!m) return;
  for (const [k, v] of Object.entries(m.datasets)) {
    assert.ok(['observed', 'estimate', 'scenario-input'].includes(v.kind), k);
    assert.ok(['public-domain', 'open', 'unclear', 'no-redistribution'].includes(v.licence), k);
    assert.ok(v.source && v.source_url.startsWith('https://'), k);
    if (v.licence === 'no-redistribution') assert.equal(v.derived, true, `${k} must be derived statistics only`);
  }
  for (const f of fs.readdirSync(DATA)) assert.doesNotMatch(fs.readFileSync(path.join(DATA, f), 'utf8').slice(0, 2e6), /"value_usd"|"adjclose"|"close"\s*:/, f);
  assert.ok(latestDate(m));
});
