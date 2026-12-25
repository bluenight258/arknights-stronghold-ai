import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { PcapngTail } from '@ref/live/pcapng-tail';
import { LiveCapture, type CaptureBackend } from '@ref/live/capture';
import { SessionTracker, CAPTURE_PORTS_SPEC, type SidecarConfig } from './core';

let stdoutClosed = false;
let stderrClosed = false;

function isBrokenPipeError(err: any): boolean {
  const code = err && typeof err === 'object' ? String(err.code || '') : '';
  return code === 'EPIPE' || code === 'ERR_STREAM_DESTROYED' || code === 'EOF';
}

process.stdout.on('error', (err: NodeJS.ErrnoException) => {
  stdoutClosed = true;
  if (isBrokenPipeError(err)) return;
  logError(`stdout error: ${err && err.message ? err.message : err}`);
});
process.stdout.on('close', () => {
  stdoutClosed = true;
});

process.stderr.on('error', (err: NodeJS.ErrnoException) => {
  stderrClosed = true;
  if (isBrokenPipeError(err)) return;
});
process.stderr.on('close', () => {
  stderrClosed = true;
});

function send(obj: Record<string, unknown>): void {
  if (stdoutClosed || process.stdout.destroyed || process.stdout.writableEnded || !process.stdout.writable) {
    return;
  }
  try {
    process.stdout.write(JSON.stringify(obj) + '\n');
  } catch (err: any) {
    stdoutClosed = true;
    if (!isBrokenPipeError(err)) {
      logError(`stdout write error: ${err && err.message ? err.message : err}`);
    }
  }
}
function logInfo(msg: string, extra?: Record<string, unknown>): void {
  send({ type: 'log', level: 'info', message: msg, ts: Date.now(), ...(extra || {}) });
}
function logError(msg: string): void {
  if (stderrClosed || process.stderr.destroyed || process.stderr.writableEnded || !process.stderr.writable) {
    return;
  }
  try {
    process.stderr.write(msg + '\n');
  } catch {
    stderrClosed = true;
  }
}

function argVal(flag: string): string | null {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : null;
}
function hasFlag(flag: string): boolean { return process.argv.includes(flag); }

const defaultRefRoot = process.env.STRONGHOLD_REF_ROOT || path.resolve(__dirname, '..');
if (Number(process.versions.node.split('.')[0]) < 20) {
  send({ type: 'error', context: 'start', message: 'Node.js 需要 20 或更高版本' });
  process.exit(1);
}

// ---------- 离线 JSONL 回放模式 ----------
function runReplay(jsonlPath: string): void {
  const dataRoot = argVal('--data-root') || defaultRefRoot;
  const emitEvery = Number(argVal('--emit-every') || 0);
  const raw = fs.readFileSync(jsonlPath, 'utf8').split(/\r?\n/).filter(Boolean);
  const tracker = new SessionTracker({ dataRoot });
  let count = 0;
  let header: any = null;
  for (const line of raw) {
    let obj: any;
    try { obj = JSON.parse(line); } catch { continue; }
    if (obj.type === 'header') { header = obj; continue; }
    if (obj.type !== 'frame' || !obj.data) continue;
    const buf = Buffer.from(String(obj.data), 'base64');
    tracker.feedFrames([{ t: Number(obj.t) || 0, dir: obj.dir === 'c2s' ? 'c2s' : 's2c', msg: Number(obj.msg), data: buf }]);
    count++;
    if (emitEvery > 0 && count % emitEvery === 0) send(tracker.snapshot());
  }
  send({ ...tracker.snapshot(), replayFile: path.basename(jsonlPath), replayFrames: count, replaySeat: header?.seat ?? null });
}

// ---------- 实时服务模式 ----------
class LiveRunner {
  private tracker: SessionTracker | null = null;
  private capture: LiveCapture | null = null;
  private tail: PcapngTail | null = null;
  private pcapFile = '';
  private sessionDir = '';
  private timer: NodeJS.Timeout | null = null;
  private heartbeatTimer: NodeJS.Timeout | null = null;
  private stopping = false;
  private draining: Promise<void> | null = null;

  private async discardTemporaryCapture(): Promise<void> {
    // Only our new session's fixed output file. Never follow a replacement
    // directory or delete user-supplied recordings / neighboring sessions.
    const expected = path.join(this.sessionDir, 'battle.pcapng');
    if (!this.sessionDir || expected !== this.pcapFile) return;
    for (let attempt = 0; attempt <= 3; ++attempt) {
      try {
        if (!fs.lstatSync(this.sessionDir).isDirectory()) return;
        await fs.promises.unlink(expected);
        return;
      } catch (err: any) {
        if (err.code === 'ENOENT') return;
        if (!['EBUSY', 'EPERM', 'EACCES'].includes(err.code) || attempt === 3) {
          logError('temporary capture cleanup failed: ' + String(err.code || 'unknown'));
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 150));
      }
    }
  }

  async start(opts: Record<string, any>): Promise<void> {
    // 清理上一次抓包残留时绝不能传 exitAfter=true（否则进程会直接退出）
    if (this.capture || this.draining) await this.stop(false);
    this.stopping = false;
    const dataRoot = String(opts.dataRoot || opts.refRoot || process.env.STRONGHOLD_REF_ROOT || defaultRefRoot);
    const refRoot = String(opts.refRoot || dataRoot);
    const capturerPath = String(opts.capturerPath || path.resolve(__dirname, '..', 'bin', 'ak-cap.exe'));
    if (!fs.existsSync(capturerPath)) throw new Error(`找不到 ak-cap.exe: ${capturerPath}`);
    const baseDir = String(opts.dir || path.join(os.tmpdir(), 'stronghold-packet'));
    fs.mkdirSync(baseDir, { recursive: true });
    this.sessionDir = fs.mkdtempSync(path.join(path.resolve(baseDir), 's_' + process.pid + '_'));

    this.tracker = new SessionTracker({
      dataRoot,
      rowOffset: opts.rowOffset !== undefined ? Number(opts.rowOffset) : undefined,
      colOffset: opts.colOffset !== undefined ? Number(opts.colOffset) : undefined,
      benchReverse: opts.benchReverse !== undefined ? Boolean(opts.benchReverse) : undefined,
      equipSlotOffset: opts.equipSlotOffset !== undefined ? Number(opts.equipSlotOffset) : undefined,
    } as SidecarConfig);

    const backend = (String(opts.backend || 'auto') as CaptureBackend);
    this.capture = new LiveCapture({
      dir: this.sessionDir,
      tag: 'stronghold-ai',
      ifIndex: Number(opts.ifIndex || 0),
      ...(opts.iface ? { ifName: String(opts.iface) } : {}),
      ports: CAPTURE_PORTS_SPEC,
      backend,
      scriptPath: '',
      capturerPath,
      // Upstream uses this flag to choose direct spawn. That process keeps the
      // current token. Only explicit Npcap with standard access can opt in.
      elevated: opts.elevated === true || (backend === 'npcap' && opts.npcapDirect === true),
      ...(opts.parentHwnd ? { parentHwnd: String(opts.parentHwnd) } : {}),
      ...(opts.loopback ? { loopback: opts.loopback } : {}),
      ...(opts.proxyProc ? { proxyProc: String(opts.proxyProc) } : {}),
      ...(opts.proxyPid ? { proxyPid: Number(opts.proxyPid) } : {}),
    });
    const capture = this.capture;
    this.pcapFile = capture.pcapFile;
    try {
      capture.start();
      await capture.waitRunning(60000);
    } catch (err) {
      if (this.stopping || this.capture !== capture) return;
      await this.stop(false);
      throw err;
    }
    if (this.stopping || this.capture !== capture) return;
    this.tail = new PcapngTail(this.pcapFile);
    logInfo('capture running', { sessionDir: this.sessionDir, backend, iface: opts.iface || null, ports: CAPTURE_PORTS_SPEC, refRoot });
    send({ type: 'status', status: 'running', sessionDir: this.sessionDir, pcap: this.pcapFile });

    let lastEmit = 0;
    this.timer = setInterval(() => {
      if (!this.tail || !this.tracker || this.stopping) return;
      try {
        const pkts = this.tail.readNew();
        if (pkts.length) this.tracker.ingestPackets(pkts, Date.now());
        this.tracker.pump(Date.now());
        const now = Date.now();
        if (now - lastEmit >= 150 && this.tracker.consumeDirty()) {
          lastEmit = now;
          send(this.tracker.snapshot());
        }
      } catch (err: any) {
        logError(`pump error: ${err && err.stack ? err.stack : err}`);
      }
    }, 80);
    this.heartbeatTimer = setInterval(() => {
      if (!this.tracker || this.stopping || this.capture !== capture) return;
      const status = capture.status();
      if (status.status === 'stopped' || status.status === 'error') {
        send({ type: 'error', context: 'capture', message: status.detail || '采集器意外停止，已回退 OCR' });
        void this.stop(true);
        return;
      }
      send(this.tracker.snapshot());
    }, 1000);
  }

  async stop(exitAfter = false): Promise<void> {
    // quit, stdin EOF and a console signal can all arrive together.
    const pending = this.draining ??= this.finish();
    try {
      await pending;
    } finally {
      if (this.draining === pending) this.draining = null;
    }
    if (exitAfter) process.exit(0);
  }

  private async finish(): Promise<void> {
    this.stopping = true;
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    if (this.heartbeatTimer) { clearInterval(this.heartbeatTimer); this.heartbeatTimer = null; }
    if (this.capture) {
      let closed = false;
      try {
        const status = await this.capture.stop(10000);
        closed = status.status === 'stopped' || status.status === 'error';
      } catch (err) {
        logError('capture stop warning: ' + String(err));
      }
      if (this.tail && this.tracker) {
        try {
          const rest = this.tail.readNew();
          if (rest.length) this.tracker.ingestPackets(rest, Date.now());
          this.tracker.pump(Date.now());
          send(this.tracker.snapshot());
        } catch {}
      }
      if (closed) await this.discardTemporaryCapture();
      else if (fs.existsSync(this.pcapFile)) logError('capture still active, temporary file retained');
      this.capture = null;
      this.pcapFile = '';
    }
    this.tail = null;
    this.tracker = null;
    send({ type: 'status', status: 'stopped', sessionDir: this.sessionDir });
  }
}

if (hasFlag('--self-check')) {
  // Read only the shipped tables. No capture, device discovery or elevation.
  const dataRoot = argVal('--data-root') || path.resolve(__dirname, '..');
  const tracker = new SessionTracker({ dataRoot });
  tracker.snapshot();
  console.log('[OK] Node.js ' + process.version + ' | 抓包组件与协议表已加载');
} else if (hasFlag('--replay')) {
  const p = argVal('--replay')!;
  try { runReplay(p); process.exit(0); } catch (err: any) { logError(String(err && err.stack || err)); process.exit(1); }
} else {
  const runner = new LiveRunner();
  send({ type: 'hello', pid: process.pid, version: '0.1.0' });
  let buf = '';
  process.stdin.setEncoding('utf8');
  process.stdin.on('data', (chunk: string) => {
    buf += chunk;
    let idx: number;
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (!line) continue;
      let cmd: any;
      try { cmd = JSON.parse(line); } catch (e: any) { send({ type: 'error', message: `invalid json: ${e}` }); continue; }
      if (cmd.cmd === 'start') {
        runner.start(cmd.options || {}).catch((e: any) => {
          send({ type: 'error', context: 'start', message: String(e && e.message ? e.message : e) });
        });
      } else if (cmd.cmd === 'stop') {
        runner.stop(!!cmd.exit).catch((e: any) => logError(String(e)));
      } else if (cmd.cmd === 'quit') {
        runner.stop(true).catch(() => process.exit(0));
      } else if (cmd.cmd === 'ping') {
        send({ type: 'pong', ts: Date.now(), id: cmd.id ?? null });
      } else {
        send({ type: 'error', message: `unknown cmd: ${cmd.cmd}` });
      }
    }
  });
  process.stdin.on('end', () => { runner.stop(true).catch(() => process.exit(0)); });
  process.stdin.on('error', () => { runner.stop(true).catch(() => process.exit(0)); });
  process.on('SIGINT', () => { runner.stop(true).catch(() => process.exit(0)); });
  process.on('SIGTERM', () => { runner.stop(true).catch(() => process.exit(0)); });
}
