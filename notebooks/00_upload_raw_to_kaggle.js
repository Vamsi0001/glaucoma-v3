// Phase 0: create the PRIVATE Kaggle dataset vamsidharreddy51/glaucoma-v3-raw
// using the Kaggle REST API and kaggle.json. Needs only Node.js 18+ (no Python).
// Uploads the 4 checked raw zips (read only). Log: glaucoma-v3/logs/kaggle_upload_log.txt
const fs = require('fs');
const path = require('path');

const SEM3 = 'C:\\Users\\kvams\\Desktop\\sem3';
const RAW = path.join(SEM3, 'main_project', 'dataset');
const FILES = [
  path.join(RAW, 'Acrima', 'Acrima.zip'),
  path.join(RAW, 'dristi.zip'),
  path.join(RAW, 'lag', 'LAG.zip'),
  path.join(SEM3, 'glaucoma-v3', 'data', 'LAG_extra_maps.zip'),
];
const OWNER = 'vamsidharreddy51';
const SLUG = 'glaucoma-v3-raw';
const API = 'https://www.kaggle.com/api/v1';
const LOG = path.join(SEM3, 'glaucoma-v3', 'logs', 'kaggle_upload_log.txt');

function log(msg) {
  const line = `[${new Date().toISOString()}] ${msg}`;
  console.log(line);
  fs.appendFileSync(LOG, line + '\n');
}

const cred = JSON.parse(fs.readFileSync(path.join(SEM3, 'kaggle.json'), 'utf8'));
const AUTH = 'Basic ' + Buffer.from(`${cred.username}:${cred.key}`).toString('base64');

async function api(method, url, body) {
  const r = await fetch(API + url, {
    method,
    headers: { Authorization: AUTH, 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch (e) {}
  return { status: r.status, json, text };
}

async function uploadOne(file) {
  const stat = fs.statSync(file);
  const name = path.basename(file);
  log(`Start ${name} (${(stat.size / 1e6).toFixed(1)} MB)`);
  const lastMod = Math.floor(stat.mtimeMs / 1000);
  // 1) ask Kaggle for an upload URL
  let res = await api('POST', '/blobs/upload', {
    type: 'dataset', name, contentLength: stat.size,
    contentType: 'application/zip', lastModifiedEpochSeconds: lastMod,
  });
  if (res.status !== 200 || !res.json) {
    log(`blobs/upload -> ${res.status} ${res.text.slice(0, 300)}; trying legacy endpoint`);
    res = await api('POST', `/datasets/upload/file/${stat.size}/${lastMod}?fileName=${encodeURIComponent(name)}`);
  }
  const j = res.json || {};
  const createUrl = j.createUrl || j.create_url;
  const token = j.token;
  if (!createUrl || !token) throw new Error(`No upload URL for ${name}: ${res.status} ${res.text.slice(0, 500)}`);
  // 2) send the bytes
  const data = fs.readFileSync(file);
  const put = await fetch(createUrl, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/zip', 'Content-Length': String(data.length) },
    body: data,
  });
  if (put.status !== 200 && put.status !== 201) {
    throw new Error(`Upload of ${name} failed: ${put.status} ${(await put.text()).slice(0, 500)}`);
  }
  log(`Done  ${name}`);
  return token;
}

(async () => {
  try {
    fs.mkdirSync(path.dirname(LOG), { recursive: true });
    log('==== Kaggle upload started ====');
    const st = await api('GET', `/datasets/status/${OWNER}/${SLUG}`);
    if (st.status === 200 && st.json && st.json.status) {
      log(`Dataset already exists (status ${st.json.status}). Not creating again. STOP.`);
      return;
    }
    const tokens = [];
    for (const f of FILES) tokens.push(await uploadOne(f));
    log('All files sent. Creating the private dataset ...');
    const res = await api('POST', '/datasets/create/new', {
      ownerSlug: OWNER, slug: SLUG, title: 'Glaucoma v3 raw',
      subtitle: 'ACRIMA, DRISHTI-GS and LAG raw files for glaucoma-v3',
      description: 'Raw zips: Acrima.zip (705), dristi.zip (101), LAG.zip (4854), LAG_extra_maps.zip (21 test attention maps).',
      licenseName: 'unknown', isPrivate: true, convertToCsv: false, categoryIds: [],
      files: tokens.map(t => ({ token: t })),
    });
    log(`create/new -> ${res.status} ${res.text.slice(0, 800)}`);
    const err = res.json && res.json.error;
    if (res.status !== 200 || err) log('RESULT: FAILED');
    else log(`RESULT: OK  https://www.kaggle.com/datasets/${OWNER}/${SLUG}`);
  } catch (e) {
    log('RESULT: FAILED  ' + (e && e.stack ? e.stack : e));
  }
})();
