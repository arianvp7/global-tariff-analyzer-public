// Pure functions used by the app and tested with `node --test web/tests`. No DOM, no network.

// ---------- formatting ----------
export const pct = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d)}%`);
export const pp = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : `${v.toFixed(d)} pp`);
export const num = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
export const signif = (lo, hi) => (lo == null || hi == null ? false : lo > 0 || hi < 0);

// ---------- CSV ----------
export function toCSV(rows, columns) {
  if (!rows.length) return '';
  const cols = columns || Object.keys(rows[0]);
  const esc = (v) => {
    if (v == null) return '';
    const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n') + '\n';
}

// ---------- filters ----------
export function filterRows(rows, { eventIds, industries, from, to, dateOf } = {}) {
  return rows.filter((r) => {
    if (eventIds && eventIds.length && !eventIds.includes(r.event_id)) return false;
    if (industries && industries.length && !industries.includes(r.industry)) return false;
    const d = dateOf ? dateOf(r) : r.date;
    if (from && d && d < from) return false;
    if (to && d && d > to) return false;
    return true;
  });
}

// ---------- cited passage search (BM25, retrieval only) ----------
export const STOPWORDS = new Set(('a an and are as at be by for from has have how i in is it its of on or that the this to ' +
  'was were what when where which who why will with does did do can could would should about into than then there their ' +
  'they them these those our we you your not no any all more most other such only also may might us').split(' '));

// Light suffix stripping so "tariffs"/"tariff" and "imported"/"imports" meet; deterministic and tested.
export function stem(w) {
  for (const s of ['ations', 'ation', 'ings', 'ing', 'edly', 'ies', 'ied', 'ed', 'es', 's']) {
    if (w.length > s.length + 2 && w.endsWith(s)) return s === 'ies' || s === 'ied' ? w.slice(0, -s.length) + 'y' : w.slice(0, -s.length);
  }
  return w;
}
export const terms = (text) => (String(text).toLowerCase().match(/[a-z0-9]+(?:[.-][a-z0-9]+)*/g) || [])
  .filter((w) => !STOPWORDS.has(w) && w.length > 1).map(stem);

export function buildIndex(passages) {
  const docs = passages.map((p) => terms(p.t));
  const df = new Map();
  docs.forEach((ts) => new Set(ts).forEach((t) => df.set(t, (df.get(t) || 0) + 1)));
  const avg = docs.reduce((a, d) => a + d.length, 0) / Math.max(1, docs.length);
  const post = new Map();
  docs.forEach((ts, i) => new Set(ts).forEach((t) => { if (!post.has(t)) post.set(t, []); post.get(t).push(i); }));
  return { docs, df, avg, n: docs.length, post };
}

// ---------- source search v2: the study's coverage rule (port of tariffstudy.assistant.Assistant.ask) ----------
// BM25 ranks something first even when nothing answers the question, so each of the `candidates` best BM25 passages
// gets a coverage score: the share of the question's terms it contains, each weighted by its BM25 idf (a term in no
// passage counts most). A term in a Federal Register document's header but not in the passage counts at
// `headerWeight`. Passages with fewer than `minTerms` terms are dropped; if the best covers less than `minCoverage`
// the search refuses; otherwise the `k` passages with the highest coverage are returned, ties broken by BM25.
// A question naming one of the 15 companies is searched in that company's 10-K only.
export function namedCompanies(question, companyNames = {}) {
  let text = String(question).toLowerCase(); const found = [];
  for (const [ticker, names] of Object.entries(companyNames)) {
    for (const name of names) {
      const re = new RegExp(`\\b${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:'s|s')?\\b`, 'g');
      if (re.test(text)) { if (!found.includes(ticker)) found.push(ticker); text = text.replace(re, ' '); }
    }
  }
  return { tickers: found, rest: text };
}
export function searchCoverage(index, passages, query, { sources = [], companyNames = {}, minCoverage = 0.62, headerWeight = 0.5,
  minTerms = 2, candidates = 200, k = 5, k1 = 1.2, b = 0.75, sourceFilter } = {}) {
  const { tickers, rest } = namedCompanies(query, companyNames);
  const q = [...new Set(terms(rest))];
  if (!q.length) return { terms: q, hits: [], best: 0, missing: [], tickers };
  const scope = new Set(tickers.map((t) => `10-K ${t}`));
  const inScope = (i) => (!scope.size || scope.has(passages[i].s)) && (!sourceFilter || sourceFilter(passages[i].s));
  const bySource = new Map(); passages.forEach((p, i) => { if (!bySource.has(p.s)) bySource.set(p.s, []); bySource.get(p.s).push(i); });
  const headTerms = new Map(sources.map((s) => [s.id, new Set(terms(s.header || ''))]));
  const inText = new Map(q.map((t) => [t, new Set((index.post.get(t) || []).filter(inScope))]));
  const inHead = new Map(q.map((t) => {
    const set = new Set();
    if (headerWeight > 0) for (const [sid, hs] of headTerms) if (hs.has(t)) for (const i of bySource.get(sid) || []) if (inScope(i) && !inText.get(t).has(i)) set.add(i);
    return [t, set];
  }));
  const holders = new Map(q.map((t) => [t, new Set([...inText.get(t), ...inHead.get(t)])]));
  const idf = (df) => Math.log((index.n - df + 0.5) / (df + 0.5) + 1);
  const weight = new Map(q.map((t) => [t, idf(holders.get(t).size)]));
  const total = [...weight.values()].reduce((a, v) => a + v, 0);
  const missing = q.filter((t) => !holders.get(t).size);
  const scored = [];
  const cand = new Set(); for (const t of q) for (const i of inText.get(t)) cand.add(i);
  for (const i of cand) {
    const d = index.docs[i]; const tf = new Map(); d.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    let s = 0;
    for (const t of q) { const f = tf.get(t); if (!f) continue; const n = index.df.get(t) || 0;
      s += Math.log(1 + (index.n - n + 0.5) / (n + 0.5)) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * d.length / index.avg)); }
    scored.push({ i, bm25: s });
  }
  scored.sort((x, y) => y.bm25 - x.bm25 || x.i - y.i);
  const need = Math.min(minTerms, q.length); const cands = [];
  for (const { i, bm25 } of scored.slice(0, candidates)) {
    const matched = q.filter((t) => holders.get(t).has(i));
    if (matched.length < need) continue;
    const cov = matched.reduce((a, t) => a + weight.get(t) * (inHead.get(t).has(i) ? headerWeight : 1), 0) / total;
    cands.push({ i, score: cov, coverage: cov, bm25, matched });
  }
  const best = cands.reduce((a, c) => Math.max(a, c.coverage), 0);
  if (best < minCoverage) return { terms: q, hits: [], best, missing, tickers };
  cands.sort((x, y) => Math.round((y.coverage - x.coverage) * 1e9) || y.bm25 - x.bm25 || x.i - y.i);
  return { terms: q, hits: cands.slice(0, k), best, missing, tickers };
}

export function search(index, passages, query, { k1 = 1.2, b = 0.75, limit = 5, minScore = 1.0, sourceFilter } = {}) {
  const q = [...new Set(terms(query))];
  if (!q.length) return { terms: q, hits: [] };
  const scores = [];
  index.docs.forEach((d, i) => {
    if (sourceFilter && !sourceFilter(passages[i].s)) return;
    let s = 0, matched = 0;
    const tf = new Map(); d.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    for (const t of q) {
      const f = tf.get(t); if (!f) continue; matched++;
      const n = index.df.get(t) || 0;
      const idf = Math.log(1 + (index.n - n + 0.5) / (n + 0.5));
      s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * d.length / index.avg));
    }
    if (matched) scores.push({ i, score: s, matched });
  });
  scores.sort((x, y) => y.score - x.score || x.i - y.i);
  return { terms: q, hits: scores.filter((h) => h.score >= minScore).slice(0, limit) };
}

// ---------- what-if scenario (port of tariffstudy.scenario.project; hypothetical, not a forecast) ----------
// exposure(industry) = sum over chosen chapters of the share of the industry's US imports that come from the partner
// in that chapter (shares exported by scripts/export_web.py; the denominators are the same, so they add).
export function exposureFor(rows, partnerCode, chapters) {
  const want = chapters && chapters.length ? new Set(chapters) : null;
  const out = new Map();
  for (const r of rows) {
    if (r.partner_code !== partnerCode) continue;
    if (want && !want.has(r.hs_chapter)) continue;
    out.set(r.industry, (out.get(r.industry) || 0) + r.share);
  }
  return out;
}

export function project(sens, exposure, ratePP, partnerCode, names = {}) {
  if (!(ratePP > 0)) throw new Error('The proposed rate must be positive.');
  const perPoint = sens.rows.map((r) => r.per_point);
  const pastLo = Math.min(...perPoint), pastHi = Math.max(...perPoint);
  const rows = [...exposure.entries()].filter(([, e]) => e > 0).map(([industry, e]) => {
    const k = e * ratePP;
    return { industry, industry_name: names[industry] || industry, exposure: e, central: k * sens.mean,
      low: k * sens.low, high: k * sens.high, past_low: k * pastLo, past_high: k * pastHi, tag: 'scenario' };
  }).sort((a, b) => b.exposure - a.exposure || a.industry.localeCompare(b.industry));
  const warnings = [];
  if (ratePP < sens.rate_min || ratePP > sens.rate_max) {
    const past = sens.rate_min === sens.rate_max ? `${sens.rate_min}` : `${sens.rate_min} to ${sens.rate_max}`;
    warnings.push(`The proposed rate of ${ratePP} points is outside the ${past} points of the past actions, so the range is a straight-line extrapolation.`);
  }
  if (partnerCode !== sens.china_code) warnings.push('The sensitivities come from actions on China; applying them to another partner assumes markets react to an industry\'s import share from that partner the same way.');
  if (sens.n < 4) warnings.push(`Only ${sens.n} past events back the range, so it is very wide.`);
  return { rows, warnings };
}

// ---------- misc ----------
export function latestDate(manifest) {
  return Object.values(manifest.datasets || {}).map((d) => d.latest_date).filter(Boolean).sort().at(-1) || null;
}
export const KIND_LABEL = { observed: 'Observed data', estimate: 'Historical estimate', 'scenario-input': 'Scenario input', scenario: 'Hypothetical scenario' };

// ---------- price what-if (public build; mirrors tariffstudy.pricestudy.project) ----------
// row: {mean, sd, multiplier, n} per-tariff-point sensitivity of an index; returns abnormal log change for `rate` points.
export function priceProject(row, rate) {
  if (!(rate > 0)) throw new Error('Enter an added tariff above 0 percentage points.');
  const central = rate * row.mean, half = Math.abs(rate) * row.multiplier * row.sd;
  return { low: central - half, central, high: central + half };
}
export function priceWarnings(rate, rmin, rmax) {
  const w = [];
  if (rate < rmin || rate > rmax) w.push(`An added rate of ${rate} points is outside the ${rmin}–${rmax} point range of the past actions: this is extrapolation, and the linear scaling may not hold.`);
  return w;
}
