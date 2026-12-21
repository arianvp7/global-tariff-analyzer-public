// Evaluates the browser source search on the hand-written question sets (data/assistant_questions.csv and
// data/assistant_holdout.csv). A question with expected sources counts as answered when one of the top 5 passages
// comes from an expected source and contains the answer phrase; a "refuse" question counts as correct when the
// search returns nothing. Usage: node web/tests/eval_search.mjs [--json]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as lib from '../js/lib.mjs';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
function parseCSV(text) {
  const rows = []; let row = [], f = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true; else if (c === ',') { row.push(f); f = ''; } else if (c === '\n') { row.push(f); rows.push(row); row = []; f = ''; } else if (c !== '\r') f += c;
  }
  if (f || row.length) { row.push(f); rows.push(row); }
  return rows;
}
function load(file) {
  const lines = fs.readFileSync(path.join(ROOT, 'data', file), 'utf8').split('\n').filter((l) => !l.startsWith('#')).join('\n');
  const [head, ...rest] = parseCSV(lines).filter((r) => r.length > 1);
  return rest.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ''])));
}
export function evaluate(searchFn, passages) {
  const sets = { questions: load('assistant_questions.csv'), holdout: load('assistant_holdout.csv') };
  const out = {};
  for (const [name, qs] of Object.entries(sets)) {
    for (const q of qs) {
      const key = `${name}:${q.split || 'all'}`; const o = (out[key] ||= { answerable: 0, answered: 0, refuse: 0, refused: 0 });
      const hits = searchFn(q.question).slice(0, 5);
      if (q.expect.trim() === 'refuse') { o.refuse++; if (!hits.length) o.refused++; continue; }
      o.answerable++;
      const want = new Set(q.expect.split(';').map((s) => s.trim()));
      const phrase = (q.answer_contains || '').toLowerCase();
      if (hits.some((h) => want.has(passages[h.i].s) && (!phrase || passages[h.i].t.toLowerCase().includes(phrase)))) o.answered++;
    }
  }
  return out;
}
if (import.meta.url === `file://${process.argv[1]}`) {
  const ps = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'data', 'passages.json'), 'utf8')).data.rows;
  const idx = lib.buildIndex(ps);
  const res = evaluate((q) => lib.search(idx, ps, q).hits, ps);
  if (process.argv.includes('--json')) console.log(JSON.stringify(res));
  else for (const [k, o] of Object.entries(res)) console.log(`${k.padEnd(18)} answered ${o.answered}/${o.answerable}  refused ${o.refused}/${o.refuse}`);
}
