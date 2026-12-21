// Global Tariff Analyzer: static single-page app. Every number comes from web/data/*.json (scripts/export_web.py).
import { pct, pp, num, signif, toCSV, filterRows, buildIndex, search, exposureFor, project, latestDate, KIND_LABEL, terms, priceProject, priceWarnings, searchCoverage } from './lib.mjs';
// Coverage threshold for the browser search, chosen on the dev questions only (web/tests/eval_search.mjs); the JS
// stemmer differs from the study's Porter stemmer, so the study's 0.62 was re-tuned here. Header weight as in the study.
const SEARCH_MIN_COVERAGE = 0.5;

const d3 = window.d3;
const $host = document.getElementById('main');
// Each navigation renders into a fresh view; a page that finishes loading after the user left writes into a detached view and is discarded.
let $main = $host;
const tip = document.getElementById('tip');
const cache = new Map();
let manifest = null;

// ---------- utilities ----------
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const safeUrl = (u) => (/^https:\/\//.test(String(u || '')) ? esc(u) : '#');
async function load(name) {
  if (cache.has(name)) return cache.get(name);
  const p = (async () => {
    if (manifest && !manifest.datasets[name] && name !== 'manifest') return null;   // withheld by licence profile
    const r = await fetch(`data/${name}.json`, { cache: 'no-cache' });
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`data/${name}.json: HTTP ${r.status}`);
    return r.json();
  })();
  cache.set(name, p);
  return p;
}
function badges(meta) {
  if (!meta) return '';
  const lic = meta.licence;
  return `<div class="badges"><span class="badge ${esc(meta.kind)}">${esc(KIND_LABEL[meta.kind] || meta.kind)}</span>` +
    `<span class="badge lic-${esc(lic)}" title="Licence status of the underlying source">licence: ${esc(lic)}</span>` +
    (meta.derived ? '<span class="badge" title="Statistics computed from the source, not its own values">derived statistics</span>' : '') +
    `<a class="badge" href="${safeUrl(meta.source_url)}" target="_blank" rel="noopener noreferrer">${esc(meta.source)}</a></div>`;
}
const withheld = (name, what) => `<div class="state" role="note">${esc(what)} is not included in this build of the site.<br>
  <span class="muted">${esc(manifest?.withheld?.[name] || 'Dataset not exported.')} See <a href="#/methodology">Methodology &amp; data</a>.</span>
  ${String(manifest?.profile || '').startsWith('public') ? '<br><span class="muted">The code is open: you can download the source data yourself under its provider\'s terms and run <code>python scripts/export_web.py --profile full</code> to see this panel on your own computer.</span>' : ''}</div>`;
function download(filename, text, type = 'text/csv') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function dlButtons(id) {
  return `<div class="controls no-print"><button class="btn" data-dl="${id}" data-fmt="csv">Download CSV</button>
    <button class="btn" data-dl="${id}" data-fmt="json">Download JSON</button><button class="btn" data-print>Print report</button></div>`;
}
const tables = new Map();   // id -> rows currently shown (for downloads)
document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-dl]');
  if (b) { const rows = tables.get(b.dataset.dl) || []; b.dataset.fmt === 'csv' ? download(`${b.dataset.dl}.csv`, toCSV(rows)) : download(`${b.dataset.dl}.json`, JSON.stringify(rows, null, 1), 'application/json'); }
  if (e.target.closest('[data-print]')) window.print();
});
function showTip(ev, html) { tip.innerHTML = html; tip.hidden = false; tip.style.left = `${Math.min(ev.clientX + 14, innerWidth - 310)}px`; tip.style.top = `${ev.clientY + 14}px`; }
const hideTip = () => { tip.hidden = true; };
const cls = (v) => (v == null ? '' : v < 0 ? 'neg' : 'pos');

// ---------- pages ----------
const pages = {
  async overview() {
    const [ev, sp, summ, paths] = await Promise.all([load('events'), load('spread'), load('event_summaries'), load('group_paths')]);
    const events = ev.data; const L = Object.fromEntries(events.map((e) => [e.event_id, e]));
    let html = `<h1>${sp ? "US tariff announcements and how industries reacted" : "US tariff announcements, tariff rates and company exposure"}</h1>
      <p class="sub">${sp ? `${events.length} dated US tariff announcements (2018–2019, 2025) from the Federal Register and USTR, US trade exposure
      by partner and product, and the historical stock-market reaction of 49 industries, measured with an event study.` : `${events.length} dated US tariff announcements (2018–2019, 2025) from the Federal Register and USTR,
      applied tariff rates of every economy from the World Bank, the trade-weighted dollar from the Federal Reserve Board, and the tariff
      exposure that 15 US companies describe in their 10-K filings.`}
      Every panel says whether it shows <b>observed data</b>, a <b>historical estimate</b> with its uncertainty, or a <b>hypothetical scenario</b>.</p>
      <div class="grid">
      <div class="card span-3 kpi"><div class="v">${events.length}</div><div class="l">tariff announcements</div></div>
      <div class="card span-3 kpi"><div class="v">${events.filter((e) => e.direction === 'escalation').length}</div><div class="l">escalations</div></div>
      <div class="card span-3 kpi"><div class="v">${Object.keys(manifest.datasets).length}</div><div class="l">datasets in this build</div></div>
      <div class="card span-3 kpi"><div class="v">${esc(latestDate(manifest) || '—')}</div><div class="l">latest data point</div></div>`;
    if (sp) {
      const rows = sp.data.map((r) => ({ ...r, label: L[r.event_id]?.label || 'All events pooled', date: L[r.event_id]?.date || '' }));
      tables.set('exposure_spread', rows);
      html += `<div class="card span-8"><h2>Did more China-exposed industries react differently?</h2>${badges(sp.meta)}
        <p class="sub">High-minus-low exposure spread in cumulative abnormal return (CAR, days 0 to +1). The interval is a 95% bootstrap
        interval; an interval that crosses zero means no detectable difference.</p><div id="spreadChart"></div>${dlButtons('exposure_spread')}</div>`;
    } else {
      const [wdiM, co, ps] = [manifest.datasets.wdi_tariff_rates, manifest.datasets.companies, manifest.datasets.passages];
      html += `<div class="card span-8"><h2>In this public build</h2><p class="sub">Only data whose terms allow republishing are included.
        The stock-return event study needs Ken French returns, which may not be redistributed; here the industry, company and what-if pages use
        public-domain BLS price indexes and their own, separately documented calculation instead.</p>
        <ul class="plain">
        ${wdiM ? `<li><a href="#/map">Global map</a>: applied tariff rates of every economy with World Bank data (${esc(String(wdiM.rows))} country-year values, CC BY 4.0).</li>` : ''}
        ${manifest.datasets.price_effects ? `<li><a href="#/industries">Industry impact</a>: how producer prices of 32 industry indexes and import prices from 5 partners moved after each announcement (BLS, public domain).</li>
        <li><a href="#/whatif">What-if simulator</a>: industry price response to a hypothetical added tariff on China, scaled from past actions, with a 95% prediction range.</li>` : ''}
        <li><a href="#/timeline">Timeline</a>: ${events.length} announcements with their Federal Register documents, quoted rates and the Federal Reserve Board dollar index.</li>
        ${co ? `<li><a href="#/companies">Company exposure</a>: ${esc(String(co.rows))} companies' revenue by geography and tariff language from their 10-K filings (SEC).</li>` : ''}
        ${ps ? `<li><a href="#/research">Source search</a>: verbatim, cited passages from the Federal Register notices and the 10-K filings (keyword search, not generative AI).</li>` : ''}
        </ul><p class="muted">Not in this build: the stock-return event study and exposure spread (Ken French returns) and partner trade shares (UN Comtrade). See <a href="#/methodology">Methodology &amp; data</a>.</p></div>`;
    }
    if (summ) {
      html += `<div class="card span-4"><h2>Market on announcement days</h2>${badges(summ.meta)}<div class="tbl"><table><thead><tr><th>Event</th><th class="n">Market</th><th class="n">Median CAR</th><th class="n">Sig. −/+</th></tr></thead><tbody>
      ${summ.data.map((s) => `<tr><td title="${esc(L[s.event_id]?.label)}">${esc(s.event_id)} <span class="muted">${esc(L[s.event_id]?.date)}</span></td><td class="n ${cls(s.market_return)}">${pct(s.market_return)}</td><td class="n ${cls(s.median_car)}">${pct(s.median_car)}</td><td class="n">${s.n_sig_neg}/${s.n_sig_pos}</td></tr>`).join('')}
      </tbody></table></div></div>`;
    }
    if (paths) html += `<div class="card"><h2>CAR path around the announcement: high vs low exposure</h2>${badges(paths.meta)}
      <div class="controls"><label>Event<select id="pathEvent">${[...new Set(paths.data.rows.map((r) => r.event_id))].map((id) => `<option value="${id}">${id} · ${esc(L[id]?.date)} · ${esc((L[id]?.label || '').slice(0, 70))}</option>`).join('')}</select></label></div>
      <div id="pathChart"></div><p class="muted">Grey band: 95% range of the same spread on random non-event days (placebo), relative-day by relative-day.</p></div>`;
    html += '</div>';
    $main.innerHTML = html;
    if (sp) ciChart('#spreadChart', tables.get('exposure_spread'), { y: (r) => (r.date ? `${r.event_id} ${r.date}` : 'All events (pooled)'), v: 'spread', lo: 'ci_low', hi: 'ci_high', title: (r) => r.label });
    if (paths) {
      const sel = document.getElementById('pathEvent');
      const lead = paths.data.rows.some((r) => r.event_id === 'E09') ? 'E09' : sel.value; sel.value = lead;
      const draw = () => pathChart('#pathChart', paths.data.rows.filter((r) => r.event_id === sel.value), paths.data.band);
      sel.addEventListener('change', draw); draw();
    }
  },

  async map() {
    const [world, shares, acts, tchap, chapters, wdi] = await Promise.all([load('world'), load('partner_import_shares'), load('partner_actions'), load('tariff_rates_by_chapter'), load('hs_chapters'), load('wdi_tariff_rates')]);
    const wYears = wdi ? [...new Set(wdi.data.map((r) => r.year))].sort().reverse() : [];
    if (wdi) tables.set('wdi_tariff_rates', wdi.data);
    const years = shares ? [...new Set(shares.data.map((r) => r.year))].sort().reverse() : [];
    const chs = chapters ? chapters.data : [];
    $main.innerHTML = `<h1>Global map</h1><p class="sub">Applied tariff rates of every economy (World Bank), US goods trade by partner, partners named in US tariff actions, and US tariff rates by product where the data cover them.
      Coverage is shown honestly: shading appears only where a source provides a value.</p>
      <div class="grid"><div class="card span-8">
      <div class="controls"><label>Layer<select id="layer">
        ${shares ? years.map((y) => `<option value="share:${y}">Share of US goods imports, ${y}</option>`).join('') : ''}
        ${wdi ? wYears.slice(0, 8).map((y) => `<option value="wdi:simple_mean:${y}">Applied tariff rate, simple mean, ${y} (World Bank)</option>`).join('') + wYears.slice(0, 3).map((y) => `<option value="wdi:weighted_mean:${y}">Applied tariff rate, trade-weighted mean, ${y} (World Bank)</option>`).join('') : ''}
        <option value="named">Named in a US tariff action (count)</option></select></label>
        <label>Search country<input id="countrySearch" list="countryList" placeholder="e.g. Mexico" autocomplete="off"></label><datalist id="countryList"></datalist>
        <button class="btn" id="resetZoom">Reset zoom</button></div>
      <div id="layerBadges"></div><div id="mapBox" role="group" aria-label="World map; use the country search to select a country"></div>
      <div class="legend" id="legend"></div>${wdi ? dlButtons('wdi_tariff_rates') : ''}
      ${shares ? '' : '<div class="note">Trade shares by partner come from UN Comtrade, whose licence forbids redistribution, so this public build leaves them out. The tariff layers use World Bank data (CC BY 4.0).</div>'}
      </div><div class="card span-4" id="countryPanel"><h2>Country details</h2><p class="muted">Click a country, or search for one.</p></div>
      <div class="card"><h2>US applied tariff by product (HS chapter)</h2>
      ${tchap ? `${badges(tchap.meta)}<p class="note">Simple averages of ad valorem HS6 rates. Excludes Section 232/301 and IEEPA duties, so post-2018 actions are <b>not</b> in these numbers. Partners covered: World (MFN), Canada, Mexico, Korea.</p>
      <div class="controls"><label>Product category<select id="chapterSel"><option value="">All chapters (table below)</option>${chs.map((c) => `<option value="${esc(c.hs_chapter)}">${esc(c.hs_chapter)} · ${esc(String(c.description).slice(0, 60))}</option>`).join('')}</select></label>
      <label>Year<select id="tyear">${[...new Set(tchap.data.map((r) => r.year))].sort().reverse().map((y) => `<option>${y}</option>`).join('')}</select></label></div><div class="tbl" id="tariffTbl"></div>${dlButtons('tariff_by_chapter')}`
        : withheld('tariff_rates_by_chapter', 'US tariff rates by product from WITS/TRAINS (no confirmed redistribution permission)') + (wdi ? '<p class="muted">Country-level applied tariff rates from the World Bank are on the map above.</p>' : '')}</div></div>`;
    if (!world) { document.getElementById('mapBox').innerHTML = '<div class="state error">Map geometry missing.</div>'; return; }
    // d3-geo wants clockwise exterior rings: reverse any polygon that would otherwise cover most of the sphere
    const fixPoly = (p) => (d3.geoArea({ type: 'Polygon', coordinates: p }) > 2 * Math.PI ? p.map((r) => [...r].reverse()) : p);
    const feats = world.data.features.map((f) => ({ ...f, geometry: { ...f.geometry, coordinates: f.geometry.coordinates.map(fixPoly) } }));
    const byN3 = new Map(feats.map((f) => [Number(f.properties.iso_n3), f]));
    const W = 900, H = 470;
    const svg = d3.select('#mapBox').append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('role', 'img').attr('aria-label', 'World choropleth');
    const proj = d3.geoEqualEarth().fitSize([W, H], { type: 'FeatureCollection', features: feats });
    const path = d3.geoPath(proj); const g = svg.append('g');
    const actBy = new Map((acts?.data || []).map((a) => [a.partner_code, a]));
    const countries = g.selectAll('path').data(feats).join('path').attr('class', 'country').attr('d', path).attr('tabindex', 0)
      .attr('aria-label', (f) => f.properties.name);
    const zoom = d3.zoom().scaleExtent([1, 8]).on('zoom', (e) => g.attr('transform', e.transform));
    svg.call(zoom);
    document.getElementById('resetZoom').onclick = () => svg.transition().call(zoom.transform, d3.zoomIdentity);
    document.getElementById('countryList').innerHTML = feats.map((f) => `<option value="${esc(f.properties.name)}">`).join('');
    const shareOf = (code, y) => shares?.data.find((r) => r.partner_code === code && r.year === y)?.share_of_us_imports;
    const tRates = (iso3) => (tchap ? tchap.data : []).filter((r) => ({ CAN: 'Canada', MEX: 'Mexico', KOR: 'Rep. of Korea' }[iso3] === r.partner));
    const wLatest = (iso3, m) => { const r = (wdi?.data || []).filter((q) => q.iso3 === iso3 && q.measure === m); return r.length ? r.reduce((a, b) => (b.year > a.year ? b : a)) : null; };
    const wRow = (iso3, m, label) => { if (!wdi) return ''; const r = wLatest(iso3, m); return `<tr><td>${label} (${r ? r.year : '—'})</td><td class="n">${r ? num(r.rate_pct) + '%' : '<span class="muted">no World Bank value</span>'}</td></tr>`; };
    function panel(f) {
      const n3 = Number(f.properties.iso_n3); const a = actBy.get(n3);
      const rows = years.map((y) => `<tr><td>Share of US imports ${y}</td><td class="n">${pct(shareOf(n3, y), 3)}</td></tr>`).join('');
      const tr = tRates(f.properties.iso3); const ly = tr.length ? Math.max(...tr.map((r) => r.year)) : null;
      const avg = ly ? d3.mean(tr.filter((r) => r.year === ly), (r) => r.rate) : null;
      document.getElementById('countryPanel').innerHTML = `<h2>${esc(f.properties.name)}</h2><p class="muted">${esc(f.properties.continent)} · ISO ${esc(f.properties.iso3)}</p>
        <table><tbody>${rows || '<tr><td colspan="2" class="muted">Trade shares not in this build.</td></tr>'}
        <tr><td>US actions naming it</td><td class="n">${a ? esc(a.named_actions || '—') : '<span class="muted">not in the partner list</span>'}</td></tr>
        <tr><td>All-partner actions</td><td class="n">${a ? esc(a.all_partner_actions || '—') : '—'}</td></tr>
        ${wRow(f.properties.iso3, 'simple_mean', 'Applied tariff, simple mean')}${wRow(f.properties.iso3, 'weighted_mean', 'Applied tariff, trade-weighted mean')}
        <tr><td>US preferential rate, mean of chapters (${ly ?? '—'})</td><td class="n">${avg == null ? '<span class="muted">no WITS series</span>' : num(avg) + '%'}</td></tr></tbody></table>
        <p><a href="#/timeline">See the announcements</a> · <a href="#/whatif">Try a what-if</a></p>`;
    }
    countries.on('click', (e, f) => panel(f)).on('keydown', (e, f) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); panel(f); } })
      .on('mousemove', (e, f) => showTip(e, `<b>${esc(f.properties.name)}</b><br>${esc(f.__label || 'no data')}`)).on('mouseleave', hideTip);
    document.getElementById('countrySearch').addEventListener('change', (e) => {
      const f = feats.find((x) => x.properties.name.toLowerCase() === e.target.value.trim().toLowerCase()); if (!f) return;
      panel(f); const [[x0, y0], [x1, y1]] = path.bounds(f); const k = Math.min(8, 0.8 / Math.max((x1 - x0) / W, (y1 - y0) / H));
      svg.transition().call(zoom.transform, d3.zoomIdentity.translate(W / 2, H / 2).scale(k).translate(-(x0 + x1) / 2, -(y0 + y1) / 2));
    });
    function draw() {
      const v = document.getElementById('layer').value; const legend = document.getElementById('legend');
      if (v.startsWith('share:')) {
        const y = Number(v.split(':')[1]); const vals = shares.data.filter((r) => r.year === y && r.share_of_us_imports > 0);
        const col = d3.scaleSequentialLog(d3.interpolateViridis).domain([d3.min(vals, (r) => r.share_of_us_imports), d3.max(vals, (r) => r.share_of_us_imports)]);
        const m = new Map(vals.map((r) => [r.partner_code, r.share_of_us_imports]));
        countries.attr('fill', (f) => { const s = m.get(Number(f.properties.iso_n3)); f.__label = s ? `${pct(s, 3)} of US imports (${y})` : 'no Comtrade value'; return s ? col(s) : 'var(--panel2)'; })
          .classed('named', false);
        document.getElementById('layerBadges').innerHTML = badges(shares.meta);
        legend.innerHTML = `<span>${pct(col.domain()[0], 3)}</span><span class="ramp" style="background:linear-gradient(90deg,${d3.range(0, 1.01, .25).map((t) => d3.interpolateViridis(t)).join(',')})"></span><span>${pct(col.domain()[1], 1)}</span><span>· log scale · grey = no value</span>`;
      } else if (v.startsWith('wdi:')) {
        const [, meas, ys] = v.split(':'); const y = Number(ys);
        const vals = wdi.data.filter((r) => r.year === y && r.measure === meas);
        const m = new Map(vals.map((r) => [r.iso3, r.rate_pct]));
        const hi = d3.quantile(vals.map((r) => r.rate_pct).sort(d3.ascending), 0.98) || 1;
        const col = d3.scaleSequential(d3.interpolateYlOrRd).domain([0, hi]).clamp(true);
        countries.attr('fill', (f) => { const s = m.get(f.properties.iso3); f.__label = s == null ? `no World Bank value for ${y}` : `${num(s)}% applied tariff (${meas === 'simple_mean' ? 'simple' : 'trade-weighted'} mean, ${y})`; return s == null ? 'var(--panel2)' : col(s); })
          .classed('named', false);
        document.getElementById('layerBadges').innerHTML = badges(wdi.meta);
        legend.innerHTML = `<span>0%</span><span class="ramp" style="background:linear-gradient(90deg,${d3.range(0, 1.01, .25).map((t) => d3.interpolateYlOrRd(t)).join(',')})"></span><span>${num(hi)}%+</span><span>· ${vals.length} economies · grey = no value · tariffs a country applies to its imports</span>`;
      } else {
        const col = d3.scaleSequential(d3.interpolateOrRd).domain([0, d3.max(acts?.data || [], (a) => a.n_named) || 1]);
        countries.attr('fill', (f) => { const a = actBy.get(Number(f.properties.iso_n3)); f.__label = a ? `${a.n_named} action(s) naming it; ${a.n_all_partner} all-partner` : 'not among the covered partners'; return a && a.n_named ? col(a.n_named) : 'var(--panel2)'; })
          .classed('named', (f) => !!actBy.get(Number(f.properties.iso_n3))?.n_named);
        document.getElementById('layerBadges').innerHTML = badges(acts?.meta);
        legend.innerHTML = `<span>0</span><span class="ramp" style="background:linear-gradient(90deg,${d3.range(0, 1.01, .25).map((t) => d3.interpolateOrRd(t)).join(',')})"></span><span>${col.domain()[1]} actions</span><span>· covered partners only: ${(acts?.data || []).map((a) => a.iso3).filter(Boolean).join(', ')}</span>`;
      }
    }
    document.getElementById('layer').addEventListener('change', draw); draw();
    if (tchap) {
      const draw2 = () => {
        const ch = document.getElementById('chapterSel').value, y = Number(document.getElementById('tyear').value);
        const rows = tchap.data.filter((r) => r.year === y && (!ch || r.hs_chapter === ch));
        tables.set('tariff_by_chapter', rows);
        const desc = Object.fromEntries(chs.map((c) => [c.hs_chapter, c.description]));
        document.getElementById('tariffTbl').innerHTML = rows.length ? `<table><thead><tr><th>Chapter</th><th>Product category</th><th>Partner</th><th>Type</th><th class="n">Rate</th><th class="n">HS6 products</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(r.hs_chapter)}</td><td>${esc(String(desc[r.hs_chapter] || '').slice(0, 70))}</td><td>${esc(r.partner)}</td><td>${esc(r.rate_type)}</td><td class="n">${num(r.rate)}%</td><td class="n">${r.products}</td></tr>`).join('')}</tbody></table>` : '<div class="state">No rate for this chapter and year.</div>';
      };
      document.getElementById('chapterSel').addEventListener('change', draw2); document.getElementById('tyear').addEventListener('change', draw2); draw2();
    }
  },

  async timeline() {
    const [ev, rates, dollar, moves] = await Promise.all([load('events'), load('announced_rates'), load('dollar_index'), load('dollar_moves')]);
    const R = Object.fromEntries((rates?.data || []).map((r) => [r.event_id, r])); const M = Object.fromEntries((moves?.data || []).map((m) => [m.event_id, m]));
    $main.innerHTML = `<h1>Tariff announcement timeline</h1><p class="sub">Each date comes from an official source (Federal Register signing date or USTR press release), linked below.</p>
      <div class="controls"><label>From<input type="date" id="from"></label><label>To<input type="date" id="to"></label>
      <label>Direction<select id="dir"><option value="">All</option><option>escalation</option><option>de-escalation</option></select></label>
      <label>Search<input id="q" placeholder="China, steel, Mexico…"></label></div>
      ${badges(ev.meta)}<div class="grid"><div class="card span-8"><div class="timeline" id="tl"></div></div>
      <div class="card span-4"><h2>Trade-weighted dollar</h2>${dollar ? badges(dollar.meta) + '<div id="dollarChart"></div><p class="muted">Dots: announcement dates.</p>' : withheld('dollar_index', 'The Federal Reserve Board dollar index')}</div></div>${dlButtons('events')}`;
    const render = () => {
      const from = document.getElementById('from').value, to = document.getElementById('to').value, dir = document.getElementById('dir').value, q = document.getElementById('q').value.toLowerCase();
      const rows = filterRows(ev.data, { from, to }).filter((e) => (!dir || e.direction === dir) && (!q || `${e.label} ${e.scope}`.toLowerCase().includes(q)));
      tables.set('events', rows.map((e) => ({ ...e, documents: e.documents.map((d) => d.number).join(';') })));
      document.getElementById('tl').innerHTML = rows.length ? rows.map((e) => `<div class="tl-item ${esc(e.direction)}"><div class="tl-date">${esc(e.date)} · ${esc(e.event_id)}</div>
        <div><b>${esc(e.label)}</b></div><div class="muted">Scope: ${esc(e.scope)} · ${esc(e.direction)}${R[e.event_id] ? ` · added rate ${R[e.event_id].added_rate_pp} pp (“${esc(R[e.event_id].quote)}”)` : ''}</div>
        <div class="muted">${e.anticipated ? 'Anticipated by markets. ' : ''}${e.confounded ? 'Confounded by other news. ' : ''}${esc(e.confounds)}</div>
        ${M[e.event_id] ? `<div class="muted">Dollar index over the window: ${num(M[e.event_id].change, 3)}</div>` : ''}
        <div>Sources: <a href="${safeUrl(e.date_source_url)}" target="_blank" rel="noopener noreferrer">date source</a>${e.documents.map((d) => ` · <a href="${safeUrl(d.url)}" target="_blank" rel="noopener noreferrer">FR ${esc(d.number)}</a>`).join('')}</div></div>`).join('')
        : '<div class="state">No announcements match these filters.</div>';
    };
    ['from', 'to', 'dir', 'q'].forEach((id) => document.getElementById(id).addEventListener('input', render)); render();
    if (dollar) lineChart('#dollarChart', dollar.data.map((r) => ({ x: new Date(r.date), y: r.value })), ev.data.map((e) => new Date(e.date)));
  },

  async industries() {
    const [cars, ev] = await Promise.all([load('industry_cars'), load('events')]);
    if (!cars) return pricesIndustries(ev);
    const L = Object.fromEntries(ev.data.map((e) => [e.event_id, e]));
    const inds = [...new Map(cars.data.map((r) => [r.industry, r.industry_name])).entries()].sort((a, b) => a[1].localeCompare(b[1]));
    $main.innerHTML = `<h1>Industry impact</h1><p class="sub">Cumulative abnormal return (CAR) over days 0 to +1 for each of the 49 Fama-French industries:
      the return beyond what each industry's market model predicts. These are <b>historical estimates</b> with 95% confidence intervals, not predictions.</p>
      ${badges(cars.meta)}<div class="controls"><label>Event<select id="ev">${ev.data.map((e) => `<option value="${e.event_id}">${e.event_id} · ${e.date} · ${esc(e.label.slice(0, 60))}</option>`).join('')}</select></label>
      <label>Industry<select id="ind"><option value="">All industries</option>${inds.map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join('')}</select></label>
      <label>Sort<select id="sort"><option value="car">CAR (low to high)</option><option value="-car">CAR (high to low)</option><option value="name">Industry</option></select></label>
      <label><span><input type="checkbox" id="sig"> Significant only</span></label></div>
      <div class="grid"><div class="card span-6"><div id="carChart"></div></div><div class="card span-6"><div class="tbl" id="carTbl"></div>${dlButtons('industry_cars')}</div></div>`;
    const render = () => {
      const evId = document.getElementById('ev').value, ind = document.getElementById('ind').value, sort = document.getElementById('sort').value, sig = document.getElementById('sig').checked;
      let rows = ind ? filterRows(cars.data, { industries: [ind] }) : filterRows(cars.data, { eventIds: [evId] });
      if (sig) rows = rows.filter((r) => signif(r.ci_low, r.ci_high));
      rows = [...rows].sort(sort === 'name' ? (a, b) => a.industry_name.localeCompare(b.industry_name) : sort === '-car' ? (a, b) => b.car - a.car : (a, b) => a.car - b.car);
      tables.set('industry_cars', rows);
      document.getElementById('carTbl').innerHTML = rows.length ? `<table><thead><tr><th>${ind ? 'Event' : 'Industry'}</th><th class="n">CAR</th><th class="n">95% CI</th><th class="n">t</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${ind ? `${esc(r.event_id)} <span class="muted">${esc(L[r.event_id]?.date)}</span>` : esc(r.industry_name)}</td><td class="n ${signif(r.ci_low, r.ci_high) ? cls(r.car) : 'muted'}">${pct(r.car)}</td><td class="n">${pct(r.ci_low)} to ${pct(r.ci_high)}</td><td class="n">${num(r.t)}</td></tr>`).join('')}</tbody></table>` : '<div class="state">No rows match.</div>';
      ciChart('#carChart', rows.slice(0, 60), { y: (r) => (ind ? `${r.event_id} ${L[r.event_id]?.date}` : r.industry_name), v: 'car', lo: 'ci_low', hi: 'ci_high' });
      document.getElementById('ev').disabled = !!ind;
    };
    ['ev', 'ind', 'sort', 'sig'].forEach((id) => document.getElementById(id).addEventListener('change', render)); render();
  },

  async companies() {
    const [co, cc, ev, links, peff, pser] = await Promise.all([load('companies'), load('company_industry_cars'), load('events'), load('company_price_links'), load('price_effects'), load('price_series')]);
    const L = Object.fromEntries(ev.data.map((e) => [e.event_id, e]));
    $main.innerHTML = `<h1>Company exposure</h1><p class="sub">Fifteen US companies chosen for visible tariff exposure. Revenue geography and tariff language come from each company's latest 10-K on SEC EDGAR.
      ${cc ? "The CAR column is the company's <b>industry portfolio</b>, not its own stock." : "The price panel shows its <b>industry's producer prices</b> (BLS), not the company's own prices or stock."}</p>${badges(co.meta)}
      <div class="controls"><label>Company<select id="co">${co.data.map((c, i) => `<option value="${i}">${esc(c.ticker)} · ${esc(c.name)}</option>`).join('')}</select></label></div><div id="coBody"></div>`;
    const render = () => {
      const c = co.data[Number(document.getElementById('co').value)];
      const cars = (cc?.data || []).filter((r) => r.ticker === c.ticker);
      const link = (links?.data || []).find((l) => l.ticker === c.ticker);
      const pe = link && peff ? peff.data.filter((r) => r.series_id === link.series_id && r.window_months === 3) : [];
      const sname = link && pser ? (pser.data.series.find((x) => x.series_id === link.series_id)?.label || link.series_id) : '';
      tables.set('company_prices', pe.map((r) => ({ ticker: c.ticker, ...r })));
      const priceCard = link && peff ? `<div class="card" id="coPrices"><h3>Prices in its industry after each announcement (BLS producer price index)</h3>${badges(peff.meta)}
        <p class="muted">Index: <b>${esc(sname)}</b> (${esc(link.series_id)}); matched by hand: ${esc(link.basis)}. Abnormal change over the announcement month and the next two, versus the index's own trend over the previous 24 months.
        These are industry prices, not the company's own prices or its stock.</p>
        <div class="tbl"><table><thead><tr><th>Event</th><th class="n">Abnormal price change</th><th class="n">95% interval</th></tr></thead><tbody>${pe.map((r) => `<tr><td>${esc(r.event_id)} <span class="muted">${esc(L[r.event_id]?.date)} ${esc((L[r.event_id]?.label || '').slice(0, 60))}</span></td><td class="n ${signif(r.ci_low, r.ci_high) ? cls(r.abnormal) : 'muted'}">${pct(r.abnormal)}</td><td class="n">${pct(r.ci_low)} to ${pct(r.ci_high)}</td></tr>`).join('')}</tbody></table></div>${dlButtons('company_prices')}</div>` : '';
      tables.set('company', [{ ticker: c.ticker, name: c.name, industry: c.industry_name, us_share: c.us_share, filing_url: c.filing_url }, ...c.geo.map((g) => ({ ticker: c.ticker, member: g.member, share: g.share }))]);
      document.getElementById('coBody').innerHTML = `<div class="grid"><div class="card span-6"><h2>${esc(c.name)} (${esc(c.ticker)})</h2>
        <p class="muted">${esc(c.why)} · SIC ${esc(c.sic)} ${esc(c.sic_description)} · industry: ${esc(c.industry_name)} · <a href="${safeUrl(c.filing_url)}" target="_blank" rel="noopener noreferrer">10-K filed ${esc(c.filing_date)}</a></p>
        <h3>Revenue by geography (10-K)</h3><div id="geoChart"></div>${c.geo.length ? '' : '<div class="state">The 10-K does not break revenue down by country.</div>'}</div>
        <div class="card span-6"><h3>Tariff language in the 10-K (${c.tariff_sentences} sentences mention tariffs)</h3>${c.quotes.length ? c.quotes.map((q) => `<div class="hit"><span class="badge">${esc(q.kind)}</span><blockquote>${esc(q.text)}</blockquote></div>`).join('') : '<div class="state">No tariff sentence quoted.</div>'}</div>
        <div class="card"><h3>Industry portfolio CAR around each announcement</h3>${cc ? badges(cc.meta) + `<div class="tbl"><table><thead><tr><th>Event</th><th class="n">Industry CAR</th><th class="n">95% CI</th></tr></thead><tbody>${cars.map((r) => `<tr><td>${esc(r.event_id)} <span class="muted">${esc(L[r.event_id]?.date)} ${esc((L[r.event_id]?.label || '').slice(0, 60))}</span></td><td class="n ${signif(r.ci_low, r.ci_high) ? cls(r.car) : 'muted'}">${pct(r.car)}</td><td class="n">${pct(r.ci_low)} to ${pct(r.ci_high)}</td></tr>`).join('')}</tbody></table></div>` : priceCard ? '' : withheld('company_industry_cars', 'Industry CARs (derived from Ken French returns)')}${dlButtons('company')}</div>${priceCard}</div>`;
      if (c.geo.length) barChart('#geoChart', c.geo.map((g) => ({ k: g.member, v: g.share })), pct);
    };
    document.getElementById('co').addEventListener('change', render); render();
  },

  async whatif() {
    const [sens, expo, chapters] = await Promise.all([load('scenario_sensitivity'), load('scenario_exposure'), load('hs_chapters')]);
    if (!sens || !expo) return pricesWhatif();
    $main.innerHTML = `<h1>What-if simulator</h1><div class="note"><b>Hypothetical scenario — not a forecast.</b> It scales how industry returns reacted to past
      US–China tariff announcements by each industry's import exposure to the partner and products you choose. The range is a 95% prediction range for one more announcement
      like the past ones; it says nothing about prices beyond two trading days or about any single stock.</div><div id="wiBody"></div>`;
    const S = { ...sens.data };
    const partnersList = [...new Map(expo.data.rows.map((r) => [r.partner_code, r.iso3])).entries()];
    const chs = chapters.data;
    document.getElementById('wiBody').innerHTML = `${badges(sens.meta)}${badges(expo.meta)}<div class="grid"><div class="card span-4"><h2>Proposal</h2>
      <div class="controls" style="flex-direction:column;flex-wrap:nowrap;align-items:stretch">
      <label>Partner<select id="wp">${partnersList.map(([c, i]) => `<option value="${c}" ${c === S.china_code ? 'selected' : ''}>${esc(i)}</option>`).join('')}</select></label>
      <label>Product categories (HS chapters; none = all)<select id="wc" multiple size="8">${chs.map((c) => `<option value="${esc(c.hs_chapter)}">${esc(c.hs_chapter)} · ${esc(String(c.description).slice(0, 50))}</option>`).join('')}</select></label>
      <label>Added tariff (percentage points)<input id="wr" type="number" min="0.5" max="200" step="0.5" value="25"></label>
      <button class="btn primary" id="wgo">Run scenario</button></div>
      <p class="muted">Sensitivity per point of tariff per unit of import share: mean ${num(S.mean * 1e4, 3)} bp, 95% range ${num(S.low * 1e4, 3)} to ${num(S.high * 1e4, 3)} bp, from ${S.n} past China actions (${S.rows.map((r) => r.event_id).join(', ')}).
      Base year for exposure: ${expo.data.year}.</p></div>
      <div class="card span-8"><div id="wiWarn"></div><div id="wiChart"></div><div class="tbl" id="wiTbl"></div>${dlButtons('scenario')}</div></div>`;
    const run = () => {
      const code = Number(document.getElementById('wp').value), rate = Number(document.getElementById('wr').value);
      const chosen = [...document.getElementById('wc').selectedOptions].map((o) => o.value);
      let out; try { out = project(S, exposureFor(expo.data.rows, code, chosen), rate, code, expo.data.industry_names); }
      catch (e) { document.getElementById('wiWarn').innerHTML = `<div class="state error">${esc(e.message)}</div>`; return; }
      tables.set('scenario', out.rows.map((r) => ({ ...r, partner_code: code, rate_pp: rate, chapters: chosen.join(';') || 'all' })));
      document.getElementById('wiWarn').innerHTML = out.warnings.map((w) => `<div class="note">${esc(w)}</div>`).join('');
      if (!out.rows.length) { document.getElementById('wiTbl').innerHTML = '<div class="state">No industry imports these products from this partner.</div>'; document.getElementById('wiChart').innerHTML = ''; return; }
      ciChart('#wiChart', out.rows.slice(0, 20), { y: (r) => r.industry_name, v: 'central', lo: 'low', hi: 'high', color: 'var(--scn)' });
      document.getElementById('wiTbl').innerHTML = `<table><thead><tr><th>Industry</th><th class="n">Exposure</th><th class="n">Central</th><th class="n">95% range</th><th class="n">Past-event range</th></tr></thead><tbody>${out.rows.map((r) => `<tr><td>${esc(r.industry_name)}</td><td class="n">${pct(r.exposure, 1)}</td><td class="n">${pct(r.central, 3)}</td><td class="n">${pct(r.low, 3)} to ${pct(r.high, 3)}</td><td class="n">${pct(r.past_low, 3)} to ${pct(r.past_high, 3)}</td></tr>`).join('')}</tbody></table>`;
    };
    document.getElementById('wgo').addEventListener('click', run); run();
  },

  async research() {
    $main.innerHTML = `<h1>Source search</h1><p class="sub"><b>Source-based search, not generative AI.</b> Nothing is written by a model. Answers are verbatim paragraphs from the
      16 Federal Register documents and 15 company 10-K filings, each with its citation. A passage must contain enough of the question's important words
      (weighted by how rare they are) to be shown, otherwise the search says it has no supported answer. On 120 hand-written test questions it answers 53 of 59
      answerable ones and declines 36 of 50 it cannot answer (<a href="#/methodology">details</a>).</p>
      <div class="controls"><label style="flex:1;min-width:240px">Question<input id="rq" placeholder="What duty applies to Chinese products on list 3?" style="width:100%"></label>
      <label>Sources<select id="rs"><option value="">All</option><option value="FR">Federal Register</option><option value="10-K">10-K filings</option></select></label>
      <button class="btn primary" id="rgo">Search</button></div>
      <div class="chips" aria-label="Example questions">${['What rate applies to steel imports?', 'Apple manufacturing in China risk', 'exclusion process for Section 301 duties', 'reciprocal tariff on Vietnam', 'Nike tariffs on footwear'].map((q) => `<button class="btn chip">${esc(q)}</button>`).join('')}</div>
      <div id="rBody" style="margin-top:14px"><div class="state loading" role="status">Loading the passage index…</div></div>`;
    const ps = await load('passages');
    if (!ps) { document.getElementById('rBody').innerHTML = withheld('passages', 'The passage corpus'); return; }
    const S = Object.fromEntries(ps.data.sources.map((s) => [s.id, s]));
    const idx = buildIndex(ps.data.rows);
    document.getElementById('rBody').innerHTML = `${badges(ps.meta)}<div class="muted">${ps.data.rows.length.toLocaleString()} passages from ${ps.data.sources.length} documents indexed in your browser.</div>`;
    const go = () => {
      const q = document.getElementById('rq').value, src = document.getElementById('rs').value;
      const rule = ps.data.rule || {};
      const r = searchCoverage(idx, ps.data.rows, q, { sources: ps.data.sources, companyNames: ps.data.company_names || {}, minCoverage: SEARCH_MIN_COVERAGE,
        headerWeight: rule.header_weight ?? 0.5, minTerms: rule.min_terms ?? 2, candidates: rule.candidates ?? 200, k: rule.top_k ?? 5,
        sourceFilter: src ? (id) => (src === 'FR' ? id.startsWith('FR ') : !id.startsWith('FR ')) : null });
      const hl = (t) => { let h = esc(t); for (const w of new Set(r.terms)) h = h.replace(new RegExp(`\\b(${w.replace(/[^a-z0-9]/g, '')}[a-z]*)`, 'gi'), '<mark>$1</mark>'); return h; };
      document.getElementById('rBody').innerHTML = !r.terms.length ? '<div class="state">Type a question with at least one content word.</div>'
        : !r.hits.length ? `<div class="state">No supported answer: no passage in the corpus matches “${esc(q)}” well enough.<br><span class="muted">The best passage covered ${pct(r.best, 0)} of the question's weighted terms (needs ${pct(SEARCH_MIN_COVERAGE, 0)}).${r.missing.length ? ` Not found anywhere: ${esc(r.missing.join(', '))}.` : ''}</span></div>`
        : (r.tickers.length ? `<div class="muted">Searching only the 10-K of ${esc(r.tickers.join(', '))}.</div>` : '') + r.hits.map((h) => { const p = ps.data.rows[h.i], s = S[p.s] || {}; return `<div class="hit"><div><b>${esc(s.title || p.s)}</b> <span class="muted">· ${esc(s.citation || s.kind)} · covers ${pct(h.coverage, 0)} of the question (${esc(h.matched.join(', '))})</span></div><blockquote>${hl(p.t)}</blockquote><a href="${safeUrl(s.url)}" target="_blank" rel="noopener noreferrer">Open the source document</a></div>`; }).join('');
      tables.set('research', r.hits.map((h) => ({ source: ps.data.rows[h.i].s, coverage: h.coverage, bm25: h.bm25, passage: ps.data.rows[h.i].t })));
    };
    document.getElementById('rgo').addEventListener('click', go);
    document.getElementById('rq').addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    document.querySelectorAll('.chip').forEach((b) => b.addEventListener('click', () => { document.getElementById('rq').value = b.textContent; go(); }));
  },

  async methodology() {
    const ds = Object.entries(manifest.datasets);
    tables.set('manifest', ds.map(([k, v]) => ({ dataset: k, ...v })));
    $main.innerHTML = `<h1>Methodology &amp; data</h1><div class="grid"><div class="card span-6"><h2>Definitions</h2><dl class="defs">
      <dt>Observed data</dt><dd>Values recorded by the source: announcement dates, tariff rates, trade shares, the dollar index, 10-K text.</dd>
      <dt>Historical estimate</dt><dd>A statistic computed from observed data with its uncertainty (standard error, 95% interval). It describes the past.</dd>
      <dt>Hypothetical scenario</dt><dd>What the historical estimates imply for a proposal you enter. Not a forecast.</dd>
      <dt>Abnormal return (AR)</dt><dd>Industry return minus what its market model (α + β·market), estimated on trading days −250 to −30, predicts.</dd>
      <dt>CAR</dt><dd>Sum of ARs over the event window, here days 0 to +1 around the announcement date.</dd>
      <dt>Exposure</dt><dd>Share of an industry's US imports that come from a partner (UN Comtrade, mapped from HS chapters to industries by a hand-written crosswalk).</dd>
      <dt>Spread</dt><dd>Average CAR of high-exposure industries minus low-exposure industries, with a bootstrap interval; compared with the same spread on random placebo days.</dd>
      ${manifest.datasets.price_effects ? `<dt>Abnormal price change (public build)</dt><dd>A BLS price index's log change from the month before an announcement to the end of a 3- or 6-month window,
        minus its own average monthly change over the previous 24 months times the window length. 95% interval from the spread of those 24 changes:
        se = sd·√(k + k²/24). Code: <code>src/tariffstudy/pricestudy.py</code>, unit-tested against hand calculations.</dd>
      <dt>Price what-if (public build)</dt><dd>Abnormal price change per tariff point over the past China actions with a quoted added rate; a new rate R gives R × mean, with the 95%
        prediction range R × (mean ± t·sd·√(1 + 1/n)). The JavaScript version is tested to equal the Python one.</dd>` : ''}
      <dt>Source search</dt><dd>Keyword retrieval, not generative AI. Each candidate passage is scored by coverage: the share of the question's words it contains, weighted by
        rarity (BM25 idf; words in a Federal Register document's title count half). Below 50% coverage the search declines. The threshold was chosen on 24 development questions only;
        on all 120 hand-written questions it answers 53 of 59 answerable ones and declines 36 of 50 unanswerable ones (the earlier pure-BM25 search: 48 and 0).
        A question naming one of the 15 companies searches only that company's 10-K.</dd></dl></div>
      <div class="card span-6"><h2>Method and limitations</h2><ul>
      <li>Daily value-weighted returns of the 49 Fama-French industries; market model with the Fama-French market factor; robustness with other models and windows in the study code.</li>
      <li>Announcement dates come from the Federal Register signing date or the USTR press release, each linked on the timeline.</li>
      <li>Several announcements were anticipated or confounded by other news; these are flagged, and estimates around them are less clean.</li>
      <li>Industry-level results do not describe any single company; the company page shows the industry portfolio, not the stock.</li>
      <li>Applied tariff rates exclude Section 232/301 and IEEPA duties. Trade data cover 2017 and 2024. Partner coverage is limited and shown on the map.</li>
      <li>The what-if simulator extrapolates linearly from ${'six'} past China actions; outside the 10–25 point range it is an extrapolation and is labelled so.</li>
      <li>Source search is keyword retrieval (BM25 ranking), not generative AI. It does not generate text and can miss passages that use different words.</li></ul></div>
      <div class="card"><h2>Sources, licences and freshness</h2><p class="muted">Build profile: <b>${esc(manifest.profile)}</b> · generated ${esc(manifest.generated_at)}</p>
      <div class="tbl"><table><thead><tr><th>Dataset</th><th>Kind</th><th>Licence</th><th>Source</th><th class="n">Rows</th><th>Latest date</th><th>Description</th></tr></thead><tbody>
      ${ds.map(([k, v]) => `<tr><td>${esc(k)}</td><td><span class="badge ${esc(v.kind)}">${esc(KIND_LABEL[v.kind] || v.kind)}</span></td><td><span class="badge lic-${esc(v.licence)}">${esc(v.licence)}${v.derived ? ' (derived)' : ''}</span></td><td><a href="${safeUrl(v.source_url)}" target="_blank" rel="noopener noreferrer">${esc(v.source)}</a></td><td class="n">${v.rows ?? '—'}</td><td>${esc(v.latest_date || '—')}</td><td>${esc(v.description)}</td></tr>`).join('')}
      </tbody></table></div>${Object.keys(manifest.withheld || {}).length ? `<h3 style="margin-top:14px">Withheld from this build</h3><ul>${Object.entries(manifest.withheld).map(([k, v]) => `<li>${esc(k)}: ${esc(v)}</li>`).join('')}</ul>` : ''}
      ${dlButtons('manifest')}</div></div>`;
  },
};

// ---------- charts ----------
// ---------- public-build analyses on BLS price indexes (tariffstudy/pricestudy.py) ----------
const METHOD_NOTE = `Abnormal change = the index's log change from the month before the announcement to the end of the window, minus its own
  average monthly change over the previous 24 months times the window length. The 95% interval uses the spread of those 24 monthly changes.
  Indexes are not seasonally adjusted; windows of nearby announcements overlap (Feb–Apr 2025 especially); an index covers many products not named in a tariff action.`;
async function pricesIndustries(ev) {
  const [eff, ser] = await Promise.all([load('price_effects'), load('price_series')]);
  if (!eff || !ser) { $main.innerHTML = `<h1>Industry impact</h1>${withheld('price_effects', 'The BLS price analysis')}`; return; }
  const L = Object.fromEntries(ev.data.map((e) => [e.event_id, e]));
  const S = Object.fromEntries(ser.data.series.map((x) => [x.series_id, x]));
  const groups = { industry: 'Producer prices by industry (PPI)', commodity: 'Producer prices by industry (PPI)', origin: 'Import prices by country of origin' };
  $main.innerHTML = `<h1>Industry impact: prices after each announcement</h1><p class="sub">How US producer prices by industry, and the prices of imports from each partner,
    moved in the months after each announcement compared with their own recent trend. <b>Historical estimates</b> with 95% intervals, from public-domain
    BLS price indexes. They describe prices, not stock returns, and are not predictions.</p>${badges(eff.meta)}
    <details class="note"><summary>How it is calculated</summary>${METHOD_NOTE} Code: <code>src/tariffstudy/pricestudy.py</code>.</details>
    <div class="controls"><label>Event<select id="pev">${ev.data.map((e) => `<option value="${e.event_id}">${e.event_id} · ${e.date} · ${esc(e.label.slice(0, 60))}</option>`).join('')}</select></label>
    <label>Index<select id="pser"><option value="">All indexes</option>${ser.data.series.map((x) => `<option value="${esc(x.series_id)}">${esc(x.label)}</option>`).join('')}</select></label>
    <label>Group<select id="pgrp"><option value="ppi">Producer prices (industries)</option><option value="origin">Import prices by origin</option></select></label>
    <label>Window<select id="pwin"><option value="3">3 months</option><option value="6">6 months</option></select></label>
    <label>Sort<select id="psort"><option value="ab">Change (low to high)</option><option value="-ab">Change (high to low)</option><option value="name">Name</option></select></label>
    <label><span><input type="checkbox" id="psig"> Interval excludes zero only</span></label></div>
    <div class="grid"><div class="card span-6"><div id="pChart"></div></div><div class="card span-6"><div class="tbl" id="pTbl"></div>${dlButtons('price_effects')}</div>
    <div class="card"><h3 id="pLineTitle">Index level</h3><div id="pLine"></div><p class="muted">Monthly index (BLS, not seasonally adjusted). Dots: announcement months.</p></div></div>`;
  const render = () => {
    const evId = document.getElementById('pev').value, sid = document.getElementById('pser').value, grp = document.getElementById('pgrp').value;
    const k = Number(document.getElementById('pwin').value), sort = document.getElementById('psort').value, sig = document.getElementById('psig').checked;
    let rows = eff.data.filter((r) => r.window_months === k && (sid ? r.series_id === sid : r.event_id === evId && ((S[r.series_id]?.group === 'origin') === (grp === 'origin'))));
    if (sig) rows = rows.filter((r) => signif(r.ci_low, r.ci_high));
    const name = (r) => (sid ? `${r.event_id} ${L[r.event_id]?.date}` : S[r.series_id]?.label || r.series_id);
    rows = [...rows].sort(sort === 'name' ? (a, b) => name(a).localeCompare(name(b)) : sort === '-ab' ? (a, b) => b.abnormal - a.abnormal : (a, b) => a.abnormal - b.abnormal);
    tables.set('price_effects', rows.map((r) => ({ ...r, label: S[r.series_id]?.label })));
    document.getElementById('pTbl').innerHTML = rows.length ? `<table><thead><tr><th>${sid ? 'Event' : 'Index'}</th><th class="n">Abnormal change</th><th class="n">95% interval</th><th class="n">t</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(name(r))}</td><td class="n ${signif(r.ci_low, r.ci_high) ? cls(r.abnormal) : 'muted'}">${pct(r.abnormal)}</td><td class="n">${pct(r.ci_low)} to ${pct(r.ci_high)}</td><td class="n">${num(r.t)}</td></tr>`).join('')}</tbody></table>` : '<div class="state">No rows match.</div>';
    ciChart('#pChart', rows.slice(0, 60), { y: name, v: 'abnormal', lo: 'ci_low', hi: 'ci_high' });
    document.getElementById('pev').disabled = !!sid; document.getElementById('pgrp').disabled = !!sid;
    const lineId = sid || (rows[0]?.series_id); const pts = ser.data.rows.filter((r) => r.series_id === lineId);
    document.getElementById('pLineTitle').textContent = `Index level: ${S[lineId]?.label || ''}`;
    lineChart('#pLine', pts.map((r) => ({ x: new Date(r.date + '-01'), y: r.value })), ev.data.map((e) => new Date(e.date.slice(0, 7) + '-01')));
  };
  ['pev', 'pser', 'pgrp', 'pwin', 'psort', 'psig'].forEach((id) => document.getElementById(id).addEventListener('change', render)); render();
}

async function pricesWhatif() {
  const [sc, ser] = await Promise.all([load('price_scenario'), load('price_series')]);
  $main.innerHTML = `<h1>What-if simulator</h1><div class="note"><b>Hypothetical scenario — not a forecast.</b> It scales how each industry's producer prices moved after
    past US tariff actions on China that quoted an added rate, per point of tariff, to the rate you enter. The range is a 95% prediction range for one more action like
    the past ones. It is linear in the rate and says nothing about any single product or company.</div><div id="wiBody"></div>`;
  if (!sc || !ser) { document.getElementById('wiBody').innerHTML = withheld('price_scenario', 'The simulator inputs'); return; }
  const S = Object.fromEntries(ser.data.series.map((x) => [x.series_id, x]));
  const R = sc.data;
  document.getElementById('wiBody').innerHTML = `${badges(sc.meta)}<div class="grid"><div class="card span-4"><h2>Proposal</h2>
    <div class="controls" style="flex-direction:column;flex-wrap:nowrap;align-items:stretch">
    <label>Added tariff on imports from China (percentage points)<input id="wr" type="number" min="0.5" max="200" step="0.5" value="25"></label>
    <label>Window<select id="wwin"><option value="3">3 months</option><option value="6">6 months</option></select></label>
    <label>Industry<select id="wind"><option value="">All industries</option>${[...new Set(R.rows.map((r) => r.series_id))].map((id) => `<option value="${esc(id)}">${esc(S[id]?.label || id)}</option>`).join('')}</select></label>
    <button class="btn primary" id="wgo">Run scenario</button></div>
    <p class="muted">Based on ${R.rates.length} past China actions with a quoted added rate: ${R.rates.map((r) => `${esc(r.event_id)} (+${r.added_rate_pp})`).join(', ')}.
    Rates are quoted from the Federal Register (Timeline page). ${METHOD_NOTE}</p></div>
    <div class="card span-8"><div id="wiWarn"></div><div id="wiChart"></div><div class="tbl" id="wiTbl"></div>${dlButtons('scenario')}</div></div>`;
  const run = () => {
    const rate = Number(document.getElementById('wr').value), k = Number(document.getElementById('wwin').value), only = document.getElementById('wind').value;
    let out;
    try { out = R.rows.filter((r) => r.window_months === k && (!only || r.series_id === only)).map((r) => ({ series_id: r.series_id, label: S[r.series_id]?.label || r.series_id, n: r.n, ...priceProject(r, rate) })); }
    catch (e) { document.getElementById('wiWarn').innerHTML = `<div class="state error">${esc(e.message)}</div>`; return; }
    out.sort((a, b) => b.central - a.central);
    tables.set('scenario', out.map((r) => ({ ...r, rate_pp: rate, window_months: k })));
    document.getElementById('wiWarn').innerHTML = priceWarnings(rate, R.rate_min, R.rate_max).map((w) => `<div class="note">${esc(w)}</div>`).join('') +
      '<div class="note">Most ranges include zero: past actions did not move most industry price indexes by a detectable amount.</div>';
    ciChart('#wiChart', out.slice(0, 20), { y: (r) => r.label, v: 'central', lo: 'low', hi: 'high', color: 'var(--scn)' });
    document.getElementById('wiTbl').innerHTML = `<table><thead><tr><th>Industry price index</th><th class="n">Central</th><th class="n">95% prediction range</th><th class="n">Events</th></tr></thead><tbody>${out.map((r) => `<tr><td>${esc(r.label)}</td><td class="n">${pct(r.central, 2)}</td><td class="n">${pct(r.low, 2)} to ${pct(r.high, 2)}</td><td class="n">${r.n}</td></tr>`).join('')}</tbody></table>`;
  };
  document.getElementById('wgo').addEventListener('click', run); run();
}

function ciChart(sel, rows, { y, v, lo, hi, title, color }) {
  const el = document.querySelector(sel); if (!el) return; el.innerHTML = '';
  if (!rows.length) { el.innerHTML = '<div class="state">Nothing to chart.</div>'; return; }
  const W = 640, rh = 18, m = { t: 10, r: 16, b: 28, l: 190 }, H = m.t + m.b + rows.length * rh;
  const vals = rows.flatMap((r) => [r[lo], r[hi], r[v]]).filter((x) => x != null);
  const x = d3.scaleLinear().domain(d3.extent([0, ...vals])).nice().range([m.l, W - m.r]);
  const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('role', 'img').attr('aria-label', 'Estimates with 95% intervals');
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(6).tickFormat((t) => `${(t * 100).toFixed(1)}%`));
  svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', 'var(--muted)').attr('stroke-dasharray', '3 3');
  const g = svg.selectAll('g.row').data(rows).join('g').attr('transform', (r, i) => `translate(0,${m.t + i * rh + rh / 2})`);
  g.append('text').attr('x', m.l - 8).attr('dy', '0.32em').attr('text-anchor', 'end').text((r) => String(y(r)).slice(0, 30));
  g.append('line').attr('x1', (r) => x(r[lo] ?? r[v])).attr('x2', (r) => x(r[hi] ?? r[v])).attr('stroke', color || 'var(--est)').attr('stroke-width', 2);
  g.append('circle').attr('cx', (r) => x(r[v])).attr('r', 4).attr('fill', (r) => color || (signif(r[lo], r[hi]) ? (r[v] < 0 ? 'var(--neg)' : 'var(--pos)') : 'var(--muted)'))
    .on('mousemove', (e, r) => showTip(e, `<b>${esc(y(r))}</b><br>${esc(title ? title(r) : '')}<br>${pct(r[v], 3)} (95%: ${pct(r[lo], 3)} to ${pct(r[hi], 3)})`)).on('mouseleave', hideTip);
}
function pathChart(sel, rows, band) {
  const el = document.querySelector(sel); el.innerHTML = '';
  const W = 900, H = 280, m = { t: 14, r: 20, b: 30, l: 56 };
  const x = d3.scaleLinear().domain(d3.extent(rows, (r) => r.rel_day)).range([m.l, W - m.r]);
  const ys = rows.flatMap((r) => [r.high, r.low, r.spread]).concat(band.flatMap((b) => [b.p2_5, b.p97_5]));
  const y = d3.scaleLinear().domain(d3.extent(ys)).nice().range([H - m.b, m.t]);
  const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('role', 'img').attr('aria-label', 'CAR paths of high and low exposure groups');
  svg.append('path').datum(band).attr('fill', 'var(--line)').attr('opacity', .6).attr('d', d3.area().x((b) => x(b.rel_day)).y0((b) => y(b.p2_5)).y1((b) => y(b.p97_5)));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(11));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat((t) => `${(t * 100).toFixed(1)}%`));
  [['high', 'var(--neg)', 'High exposure'], ['low', 'var(--accent)', 'Low exposure'], ['spread', 'var(--est)', 'Spread']].forEach(([k, c, lab], i) => {
    svg.append('path').datum(rows).attr('fill', 'none').attr('stroke', c).attr('stroke-width', 2).attr('d', d3.line().x((r) => x(r.rel_day)).y((r) => y(r[k])));
    svg.append('text').attr('x', m.l + 10 + i * 120).attr('y', m.t + 8).style('fill', c).text(lab);
  });
}
function lineChart(sel, pts, marks) {
  const el = document.querySelector(sel); const W = 420, H = 220, m = { t: 10, r: 10, b: 26, l: 40 };
  const x = d3.scaleTime().domain(d3.extent(pts, (p) => p.x)).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain(d3.extent(pts, (p) => p.y)).nice().range([H - m.b, m.t]);
  const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('role', 'img').attr('aria-label', 'Dollar index over time');
  svg.append('path').datum(pts).attr('fill', 'none').attr('stroke', 'var(--accent2)').attr('stroke-width', 1.2).attr('d', d3.line().x((p) => x(p.x)).y((p) => y(p.y)));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
  const bis = d3.bisector((p) => p.x).left;
  svg.selectAll('circle').data(marks).join('circle').attr('r', 3.5).attr('fill', 'var(--warn)').attr('cx', (d) => x(d)).attr('cy', (d) => { const p = pts[Math.min(pts.length - 1, bis(pts, d))]; return y(p.y); });
}
function barChart(sel, data, fmt) {
  const el = document.querySelector(sel); const W = 520, rh = 22, m = { t: 6, r: 60, b: 6, l: 90 }, H = m.t + m.b + data.length * rh;
  const x = d3.scaleLinear().domain([0, d3.max(data, (d) => d.v) || 1]).range([m.l, W - m.r]);
  const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('role', 'img').attr('aria-label', 'Revenue share by geography');
  const g = svg.selectAll('g').data(data).join('g').attr('transform', (d, i) => `translate(0,${m.t + i * rh})`);
  g.append('rect').attr('x', m.l).attr('height', rh - 6).attr('width', (d) => x(d.v) - m.l).attr('fill', 'var(--accent)').attr('rx', 3);
  g.append('text').attr('x', m.l - 6).attr('y', (rh - 6) / 2).attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => d.k);
  g.append('text').attr('x', (d) => x(d.v) + 6).attr('y', (rh - 6) / 2).attr('dy', '0.32em').text((d) => fmt(d.v));
}

// ---------- router + shell ----------
async function route() {
  const name = (location.hash.replace(/^#\/?/, '') || 'overview').split('?')[0];
  const fn = pages[name] || pages.overview;
  document.querySelectorAll('.side a').forEach((a) => (a.dataset.route === name ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  document.getElementById('nav').classList.remove('open'); document.getElementById('menuBtn').setAttribute('aria-expanded', 'false');
  const view = document.createElement('div'); $host.replaceChildren(view); $main = view;
  $main.innerHTML = '<div class="state loading" role="status">Loading…</div>'; hideTip();
  try { await fn(); if (view !== $main) return; document.title = `${document.querySelector('main h1')?.textContent || 'Overview'} · Global Tariff Analyzer`; }
  catch (e) { if (view !== $main) return; console.error(e); $main.innerHTML = `<div class="state error" role="alert">This page could not load its data: ${esc(e.message)}. <a href="#/methodology">Data status</a></div>`; }
  $host.focus({ preventScroll: true });
}
document.getElementById('themeBtn').addEventListener('click', () => {
  const t = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', t); try { localStorage.setItem('gta-theme', t); } catch { /* ignore */ }
});
document.getElementById('menuBtn').addEventListener('click', () => {
  const nav = document.getElementById('nav'); const open = nav.classList.toggle('open');
  document.getElementById('menuBtn').setAttribute('aria-expanded', String(open));
});
(async () => {
  try {
    manifest = await (await fetch('data/manifest.json', { cache: 'no-cache' })).json();
    manifest.datasets.world = manifest.datasets['world.geojson'];
    cache.set('world', fetch('data/world.geojson').then((r) => (r.ok ? r.json() : null)).then((g) => g && { meta: manifest.datasets.world, data: g }));
    document.getElementById('freshness').textContent = `Data through ${latestDate(manifest) || '—'} · ${manifest.profile} build`;
  } catch (e) { $main.innerHTML = `<div class="state error" role="alert">Could not load data/manifest.json (${esc(e.message)}). Run scripts/export_web.py.</div>`; return; }
  window.addEventListener('hashchange', route); route();
})();
export { terms };
