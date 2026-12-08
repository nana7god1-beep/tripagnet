// Browser-level load check. The local app uses the reviewed offline scenario.
const { spawn } = require('node:child_process');
const { mkdtemp, mkdir, readFile, rm, writeFile } = require('node:fs/promises');
const { createServer } = require('node:net');
const { tmpdir } = require('node:os');
const { dirname, join, resolve } = require('node:path');
const { performance } = require('node:perf_hooks');
const { setTimeout: sleep } = require('node:timers/promises');
const { chromium } = require('playwright');

const root = resolve(__dirname, '..');
const count = Number(process.env.TRIP_WEB_USERS || '8');
const requestedPort = Number(process.env.TRIP_WEB_PORT || '0');
const python = process.env.TRIP_PYTHON || join(root, '.venv/bin/python');
const output = resolve(process.env.TRIP_WEB_REPORT || join(root, '.runtime/web-load.json'));

async function browserJourney(browser, url, index) {
    const city = index % 2 === 0 ? '杭州' : '上海';
    const museum = city === '杭州' ? '杭州西湖博物馆·西博馆区' : '上海博物馆东馆';
    const context = await browser.newContext();
    const page = await context.newPage();
    page.setDefaultTimeout(30000);
    const stageMs = {};
    let stage = 'page_open';
    let start = performance.now();

    const finish = (next) => {
        stageMs[stage] = Math.round(performance.now() - start);
        stage = next;
        start = performance.now();
    };
    const metric = (version) => page.getByTestId('stMetricValue').getByText(`第 ${version} 版`, { exact: true });

    try {
        await page.goto(`${url}/?city=${encodeURIComponent(city)}`);
        await page.getByRole('heading', { name: '旅游助手 Agent' }).waitFor();
        const original = page.getByRole('button', { name: '生成原始行程' });
        await original.waitFor();
        if (await metric(1).count()) throw new Error('新浏览器会话出现其他人的版本');
        finish('initial_plan');

        await original.click();
        await metric(1).waitFor();
        await page.getByText(museum, { exact: false }).first().waitFor();
        finish('initial_adoption');

        await page.getByRole('button', { name: '确认采用此行程' }).click();
        await page.getByText('第 1 版已采用', { exact: true }).waitFor();
        finish('replan');

        await page.getByRole('button', { name: '模拟晚点至 16:40' }).click();
        await metric(2).waitFor();
        await page.getByText('保留已订酒店', { exact: false }).first().waitFor();
        await page.getByText('第 1 版已采用，最新条件有变化，出行前待复核。', { exact: true }).waitFor();
        finish('restore');

        const trip = new URL(page.url()).searchParams.get('trip');
        if (!trip) throw new Error('页签缺少可恢复的会话标识');
        await page.reload();
        await metric(2).waitFor();
        await page.getByText('保留已订酒店', { exact: false }).first().waitFor();
        await page.getByText('Agent 执行轨迹', { exact: true }).click();
        await page.getByTestId('stDownloadButton').first().waitFor({ state: 'visible' });
        finish('replan_adoption');

        await page.getByRole('button', { name: '确认采用此行程' }).click();
        await page.getByText('第 2 版已采用', { exact: true }).waitFor();
        finish('export');

        await page.getByText('试用记录', { exact: true }).click();
        const download = async (label) => {
            const [file] = await Promise.all([
                page.waitForEvent('download'), page.getByText(label, { exact: true }).click(),
            ]);
            return readFile(await file.path(), 'utf8');
        };
        const record = JSON.parse(await download('下载试用记录 JSON'));
        const report = await download('下载试用记录 Markdown');
        if (record.city !== city || record.initial_version !== 1 || record.adopted_version !== 2
                || record.adoptions.map(({ version }) => version).join(',') !== '1,2'
                || record.versions[1].changes.arrival.after !== '2026-12-07T16:40:00'
                || !report.includes('模拟列车晚点') || !report.includes('当前采用 · 第 2 版')) {
            throw new Error('下载记录与页面行程不一致');
        }
        finish('done');
        return { worker: index, city, trip, stage_ms: stageMs, status: 'passed' };
    } catch (error) {
        return { worker: index, city, stage_ms: stageMs, stage, status: 'failed',
            error: error.message.split('\n')[0] };
    } finally {
        await context.close();
    }
}

function p95(values) {
    const sorted = values.slice().sort((left, right) => left - right);
    return sorted.length ? sorted[Math.ceil(sorted.length * .95) - 1] : null;
}

async function availableLoopbackPort() {
    return new Promise((accept, reject) => {
        const probe = createServer();
        probe.once('error', reject);
        probe.listen(requestedPort, '127.0.0.1', () => {
            const port = probe.address().port;
            probe.close((error) => error ? reject(error) : accept(port));
        });
    });
}

async function waitForLocalApp(server, url, startupError) {
    for (let i = 0; i < 120; i++) {
        if (startupError()) throw startupError();
        if (server.exitCode !== null) throw new Error(`离线演示服务退出，代码 ${server.exitCode}`);
        try {
            if ((await fetch(`${url}/_stcore/health`, { signal: AbortSignal.timeout(500) })).ok) return;
        } catch {
            // The socket can be closed while Streamlit initializes.
        }
        await sleep(100);
    }
    throw new Error('本地演示服务未在预期时间内就绪');
}

async function run() {
    if (!Number.isInteger(count) || count < 1 || count > 32) throw new Error('TRIP_WEB_USERS 必须为 1–32 的整数');
    const port = await availableLoopbackPort();
    const url = `http://127.0.0.1:${port}`;
    const runtime = await mkdtemp(join(tmpdir(), 'trip-web-load-'));
    const env = { ...process.env, TRIP_RUNTIME_DIR: runtime };
    for (const name of ['DEEPSEEK_API_KEY', 'DASHSCOPE_API_KEY', 'AMAP_KEY']) delete env[name];
    const args = ['-m', 'streamlit', 'run', 'app.py', '--server.address=127.0.0.1',
        `--server.port=${port}`, '--server.headless=true', '--browser.gatherUsageStats=false'];
    const server = spawn(python, args, { cwd: root, env, stdio: ['ignore', 'ignore', 'inherit'] });
    let processError;
    server.once('error', (error) => { processError = error; });
    const exited = new Promise((done) => server.once('close', done));
    let browser;
    try {
        await waitForLocalApp(server, url, () => processError);
        browser = await chromium.launch({
            headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
        });
        const start = performance.now();
        const rows = await Promise.all(Array.from({ length: count }, (_, index) => browserJourney(browser, url, index)));
        const passed = rows.filter((row) => row.status === 'passed');
        const totals = {
            mode: 'offline_browser',
            concurrent_sessions: count,
            passed: passed.length,
            unique_sessions: new Set(passed.map((row) => row.trip)).size,
            wall_ms: Math.round(performance.now() - start),
            p95_ms: Object.fromEntries(['page_open', 'initial_plan', 'initial_adoption', 'replan', 'restore', 'replan_adoption', 'export'].map(
                (stage) => [stage, p95(passed.map((item) => item.stage_ms[stage]))])),
            rows: rows.map(({ trip, ...row }) => row),
        };
        await mkdir(dirname(output), { recursive: true });
        await writeFile(output, JSON.stringify(totals, null, 2) + '\n');
        console.log(`浏览器会话 ${totals.passed}/${count} 通过 · 唯一会话 ${totals.unique_sessions} 个`);
        console.log(`各阶段 P95 毫秒 ${JSON.stringify(totals.p95_ms)}`);
        console.log(`报告 ${output}`);
        if (totals.passed !== count || totals.unique_sessions !== count) process.exitCode = 1;
    } finally {
        if (browser) await browser.close();
        server.kill();
        await exited;
        await rm(runtime, { recursive: true, force: true });
    }
}

run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
