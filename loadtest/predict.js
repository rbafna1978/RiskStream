// Open-model load test for POST /predict: requests start on schedule whether or not
// earlier ones finished, so server queueing shows up in the percentiles.
//   RATES=50,100,200  STEP=20 (seconds per rate)  URL=http://api:8000  OUT=results/x.json
import http from 'k6/http';
import { check } from 'k6';
import { SharedArray } from 'k6/data';

const RATES = (__ENV.RATES || '50').split(',').map(Number);
const STEP = Number(__ENV.STEP || 20);
const URL = __ENV.URL || 'http://localhost:8000';
const GAP = 3;
const WARMUP = 5;

const data = new SharedArray('payloads', () => {
  const p = JSON.parse(open('./payloads.json'));
  return p.rows.map((r) => ({ ...r, base_ms: p.base_ms }));
});

const scenarios = {
  warmup: { executor: 'constant-arrival-rate', rate: 20, duration: `${WARMUP}s`, preAllocatedVUs: 20 },
};
const thresholds = {};
RATES.forEach((rate, i) => {
  const name = `r${rate}`;
  scenarios[name] = {
    executor: 'constant-arrival-rate', rate, timeUnit: '1s', duration: `${STEP}s`,
    startTime: `${WARMUP + GAP + i * (STEP + GAP)}s`, gracefulStop: `${GAP - 1}s`,
    preAllocatedVUs: Math.min(500, Math.max(20, rate)), maxVUs: 1000,
  };
  // Naming a tagged metric here is how k6 is told to report it per scenario.
  thresholds[`http_req_duration{scenario:${name}}`] = ['max>=0'];
  thresholds[`http_reqs{scenario:${name}}`] = ['count>=0'];
  thresholds[`http_req_failed{scenario:${name}}`] = ['rate>=0'];
});
if (__ENV.MAX_P99) thresholds[`http_req_duration{scenario:r${RATES[RATES.length - 1]}}`] = [`p(99)<${__ENV.MAX_P99}`];
if (__ENV.MAX_P99) thresholds.checks = ['rate==1'];

export const options = {
  scenarios, thresholds,
  summaryTrendStats: ['min', 'med', 'p(95)', 'p(99)', 'max', 'count'],
};

function uuid() {
  return 'xxxxxxxx-xxxx-4xxx-8xxx-xxxxxxxxxxxx'.replace(/x/g, () => Math.floor(Math.random() * 16).toString(16));
}

const t0 = Date.now();
export default function () {
  const { base_ms, ...row } = data[Math.floor(Math.random() * data.length)];
  const body = { ...row, transaction_id: uuid(), timestamp: new Date(base_ms + 1000 + Date.now() - t0).toISOString() };
  const res = http.post(`${URL}/predict`, JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } });
  check(res, { 'status 200': (r) => r.status === 200 });
}

export function handleSummary(d) {
  const rows = RATES.map((rate) => {
    const get = (m) => (d.metrics[`${m}{scenario:r${rate}}`] || { values: {} }).values;
    const t = get('http_req_duration');
    const n = get('http_reqs').count || 0;
    return { target_rps: rate, achieved_rps: n / STEP, requests: n, failed: get('http_req_failed').rate,
      p50_ms: t.med, p95_ms: t['p(95)'], p99_ms: t['p(99)'], max_ms: t.max };
  });
  const f = (x) => (x === undefined ? '-' : x.toFixed(2)).padStart(10);
  const table = ['target_rps achieved_rps   failed    p50_ms    p95_ms    p99_ms    max_ms']
    .concat(rows.map((r) => String(r.target_rps).padStart(10) + [r.achieved_rps, r.failed, r.p50_ms, r.p95_ms, r.p99_ms, r.max_ms].map(f).join('')));
  const out = { stdout: table.join('\n') + '\n' };
  if (__ENV.OUT) out[__ENV.OUT] = JSON.stringify({ step_seconds: STEP, url: URL, rows }, null, 2);
  return out;
}
