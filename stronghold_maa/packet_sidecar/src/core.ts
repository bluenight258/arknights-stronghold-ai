/**
 * 卫戍协议抓包信息 sidecar 核心（GPL-3.0-or-later）。
 * 复用上游 arknights-live 的 LiveEngine / FlowTracker / ProxyFlowRouter / BattleLifecycleDetector。
 * 本文件通过 esbuild 打包为纯 CommonJS，由本机 Node 运行；参考仓源码不修改、不复制入本仓。
 */
import { LiveEngine, type Frame } from '@ref/engine/engine';
import { loadChessData, type ChessData } from '@ref/engine/chess';
import { parseGamePhase } from '@ref/engine/parsers';
import { l3Of, tcpOf } from '@ref/engine/net';
import { ProxyFlowRouter } from '@ref/engine/proxy-flow';
import { FlowTracker, type FlowEvent } from '@ref/live/flows';
import { BattleLifecycleDetector } from '@ref/live/lifecycle';

export const CAPTURE_PORTS_SPEC = '6000-6009,6100-6109';
const BATTLE_PORTS_SPEC = '6100-6109';
const ROOM_PORTS_SPEC = '6000-6009';
const DIR_MAP: Record<number, string> = { 0: 'up', 1: 'right', 2: 'down', 3: 'left' };

export interface SidecarConfig {
  dataRoot: string;
  rowOffset?: number;
  colOffset?: number;
  benchReverse?: boolean;
  equipSlotOffset?: number;
}

function rawDeadlineOf(buf: Buffer): { be: number | null; hex: string } {
  if (!buf || buf.length < 11) return { be: null, hex: '' };
  const hex = buf.subarray(3, 11).toString('hex');
  try {
    const be = Number(buf.readBigUInt64BE(3));
    return { be: Number.isSafeInteger(be) && be > 0 ? be : null, hex };
  } catch {
    return { be: null, hex };
  }
}

export class SessionTracker {
  private data: ChessData;
  private engine: LiveEngine;
  private lifecycle = new BattleLifecycleDetector({ allowHeartbeatStart: true });
  private flows = new FlowTracker(BATTLE_PORTS_SPEC);
  private roomFlows = new FlowTracker(ROOM_PORTS_SPEC);
  private proxyFlows = new ProxyFlowRouter();
  private prematchLatest: Frame | null = null;
  private lastFrameAtEpochMs = 0;
  private lastPhase = '';
  private lastPrepEnterEpochMs = 0;
  private lastPrepEnterMonoMs = 0;
  private rawDeadlineBe: number | null = null;
  private rawDeadlineHex = '';
  private deadlineHistory: Array<{ epochMs: number; be: number; hex: string; phase: string; round: number }> = [];
  private endedFlowKeys = new Set<string>();
  private batch: Frame[] = [];
  private flowEvents: FlowEvent[] = [];
  private dirty = true;
  private framesPushed = 0;
  private lastError = '';
  private seqCounter = 0;
  private cfg: SidecarConfig;

  constructor(cfg: SidecarConfig) {
    this.cfg = cfg;
    this.data = loadChessData(cfg.dataRoot);
    this.engine = new LiveEngine(this.data, 4, false);
  }

  private resetEngine(replayPrematch: boolean): void {
    this.data = loadChessData(this.cfg.dataRoot);
    this.engine = new LiveEngine(this.data, 4, false);
    this.lastFrameAtEpochMs = 0;
    this.lastPrepEnterMonoMs = 0;
    this.lastPrepEnterEpochMs = 0;
    this.lastPhase = '';
    this.rawDeadlineBe = null;
    this.rawDeadlineHex = '';
    this.deadlineHistory = [];
    this.lastError = '';
    this.framesPushed = 0;
    const pending = this.prematchLatest;
    this.prematchLatest = null;
    if (replayPrematch && pending) this.feedOne(pending);
    this.dirty = true;
  }

  private feedOne(f: Frame): void {
    if (f.dir === 's2c' && f.msg === 302 && f.data && f.data.length >= 11) {
      const gp = parseGamePhase(f.data);
      if (gp && gp.phase === 'prep' && this.lastPhase !== 'prep') {
        this.lastPrepEnterEpochMs = Date.now();
        this.lastPrepEnterMonoMs = Date.now();
      }
      if (gp) {
        const d = rawDeadlineOf(f.data);
        this.rawDeadlineBe = d.be;
        this.rawDeadlineHex = d.hex;
        this.deadlineHistory.push({ epochMs: Date.now(), be: d.be ?? 0, hex: d.hex, phase: gp.phase, round: gp.round });
        if (this.deadlineHistory.length > 12) this.deadlineHistory.shift();
      }
    }
    try {
      this.engine.push(f);
      this.lastFrameAtEpochMs = Date.now();
      this.framesPushed++;
      this.dirty = true;
      const ph = this.engine.current.phase;
      if (f.dir === 's2c' && f.msg === 300) this.prematchLatest = null;
      if (ph === 'result' && ph !== this.lastPhase) this.prematchLatest = null;
      this.lastPhase = ph;
    } catch (err: any) {
      this.lastError = String(err && err.message ? err.message : err);
    }
  }

  /** 直接喂入已经解析好的协议帧（用于 JSONL 离线回放或测试注入）。 */
  feedFrames(frames: Frame[], opts?: { resetBefore?: boolean }): void {
    if (opts?.resetBefore) {
      this.flows = new FlowTracker(BATTLE_PORTS_SPEC);
      this.lifecycle = new BattleLifecycleDetector({ allowHeartbeatStart: true });
      this.resetEngine(false);
    }
    for (const f of frames) {
      if (f.dir === 's2c' && f.msg === 802 && this.engine.current.round <= 0) this.prematchLatest = f;
      this.feedOne(f);
    }
  }

  pushBattleFrames(frames: Frame[], events: FlowEvent[] = [], nowMs = Date.now()): void {
    const all = [...frames].sort((a, b) => a.t - b.t);
    let start = 0;
    for (const [index, f] of all.entries()) {
      if (f.dir === 's2c') {
        const hasOngoingOrEndedMatch = this.engine.current.round > 0 || this.lastPhase === 'result';
        if (f.msg === 802 && hasOngoingOrEndedMatch) {
          // Only a loadout seen *after* result or during an abandoned match can belong to a new match.
          this.prematchLatest = f;
          continue;
        }
        if (f.msg === 300 && hasOngoingOrEndedMatch) {
          // Back-to-back openings (after normal result OR early exit/surrender) may beat
          // the old detector's timeout. Keep the live connection and feed only the new match.
          start = index;
          this.lifecycle = new BattleLifecycleDetector({ allowHeartbeatStart: false });
          this.resetEngine(true);
        }
      }
      this.feedOne(f);
    }
    const activeCount = this.flows.activeFlowCount + this.proxyFlows.activeBattleFlowCount;
    const actions = this.lifecycle.ingest({
      frames: start ? all.slice(start) : all,
      flowEvents: events,
      hadBattleTraffic: all.length > 0,
      activeFlowCount: activeCount,
      now: nowMs,
    });
    for (const a of actions) if (a.type === 'end') this.handleLifecycleEnd();
  }

  private handleLifecycleEnd(): void {
    // 结算后不能将上一局的金币和商店随新一局的第一条心跳再次发给控制器。
    for (const k of this.flows.seenFlowKeys) this.endedFlowKeys.add(k);
    this.flows = new FlowTracker(BATTLE_PORTS_SPEC);
    this.proxyFlows.reset();
    this.lifecycle = new BattleLifecycleDetector({ allowHeartbeatStart: false });
    this.resetEngine((this.lastPhase === 'result' || this.engine.current.round > 0) && this.prematchLatest !== null);
  }

  ingestPackets(packets: Array<{ ts: number; linktype: number; data: Buffer }>, nowMs = Date.now()): void {
    const newRoomFrames: Frame[] = [];
    for (const pkt of packets) {
      const ip = l3Of(pkt.linktype, pkt.data);
      if (!ip) continue;
      const tcp = tcpOf(ip);
      if (!tcp) continue;
      if (!tcp.payload.length && (tcp.flags & 0x07) === 0) continue;
      const isWaiting = this.lifecycle.phase === 'waiting' || this.lastPhase === 'result';
      const toBattle = this.flows.ports.has(tcp.dport);
      const fromBattle = this.flows.ports.has(tcp.sport);
      if (!toBattle && !fromBattle) {
        const toRoom = this.roomFlows.ports.has(tcp.dport);
        const fromRoom = this.roomFlows.ports.has(tcp.sport);
        if ((toRoom || fromRoom) && isWaiting) {
          const tmp: Frame[] = [];
          this.roomFlows.push({ ts: pkt.ts, src: tcp.src, sport: tcp.sport, dst: tcp.dst, dport: tcp.dport, seq: tcp.seq, flags: tcp.flags, payload: tcp.payload }, tmp);
          for (const rf of tmp) if (rf.dir === 's2c' && rf.msg === 802) newRoomFrames.push(rf);
        }
        if (tcp.src.startsWith('127.') && tcp.dst.startsWith('127.')) {
          const res = this.proxyFlows.push({ ts: pkt.ts, src: tcp.src, sport: tcp.sport, dst: tcp.dst, dport: tcp.dport, seq: tcp.seq, flags: tcp.flags, payload: tcp.payload });
          if (res.battleFrames.length) this.batch.push(...res.battleFrames);
          if (res.battleEvents.length) this.flowEvents.push(...res.battleEvents);
          if (isWaiting) for (const rf of res.roomFrames) if (rf.msg === 802) newRoomFrames.push(rf);
        }
        continue;
      }
      const canonical = toBattle && !fromBattle ? `${tcp.src}:${tcp.sport}->${tcp.dst}:${tcp.dport}` : `${tcp.dst}:${tcp.dport}->${tcp.src}:${tcp.sport}`;
      if (this.endedFlowKeys.has(canonical)) {
        const isNewSyn = (tcp.flags & 0x02) !== 0 && (tcp.flags & 0x10) === 0;
        if (isNewSyn) this.endedFlowKeys.delete(canonical);
        else { if ((tcp.flags & 0x05) !== 0) this.endedFlowKeys.delete(canonical); continue; }
      }
      const matched = this.flows.push({ ts: pkt.ts, src: tcp.src, sport: tcp.sport, dst: tcp.dst, dport: tcp.dport, seq: tcp.seq, flags: tcp.flags, payload: tcp.payload }, this.batch, this.flowEvents);
      if (!matched && (tcp.flags & 0x05) !== 0) this.endedFlowKeys.add(canonical);
    }
    if (newRoomFrames.length) {
      const latest = newRoomFrames[newRoomFrames.length - 1];
      if (this.lastPhase === 'result') this.prematchLatest = latest;
      else if (this.engine.current.round <= 0) this.feedOne(latest);
    }
  }

  pump(nowMs = Date.now()): void {
    const frames = this.batch;
    const events = this.flowEvents;
    this.batch = [];
    this.flowEvents = [];
    if (frames.length || events.length) {
      this.pushBattleFrames(frames, events, nowMs);
    } else {
      const actions = this.lifecycle.tick(nowMs);
      for (const a of actions) if (a.type === 'end') this.handleLifecycleEnd();
    }
  }

  snapshot(): Record<string, unknown> {
    const st = this.engine.snapshot();
    const mySeat = st.mySeat ?? this.engine.seatUsed ?? 4;
    const rowOffset = this.cfg.rowOffset ?? 5;
    const colOffset = this.cfg.colOffset ?? 3;
    const benchReverse = this.cfg.benchReverse ?? false;
    const eqOff = this.cfg.equipSlotOffset ?? 0;

    let loadouts: readonly any[] = [];
    try { loadouts = this.engine.getPlayerLoadouts(mySeat) || []; } catch { loadouts = []; }
    const loadByChessKey = new Map<string, any>();
    const loadByChar = new Map<string, any>();
    for (const l of loadouts) {
      loadByChessKey.set(l.chessId, l);
      if (l.charId) loadByChar.set(l.charId, l);
    }
    const findLoadout = (chessNum: number, av: string) => {
      const key = this.data.charIds.get(chessNum) || '';
      const baseKey = (key && (this.data.upgradeOf.get(key) || key)) || '';
      const rawCharId = this.data.avatars.get(chessNum) || av || '';
      return (baseKey && loadByChessKey.get(baseKey)) || (rawCharId && loadByChar.get(rawCharId)) || null;
    };
    const enrichUnit = (u: any) => {
      const ld = findLoadout(Number(u.c), String(u.av || ''));
      const rawKey = this.data.charIds.get(Number(u.c)) || '';
      const baseKey = (rawKey && (this.data.upgradeOf.get(rawKey) || rawKey)) || '';
      const ldName = ld && ld.charId ? this.data.charNames.get(ld.charId) : undefined;
      const name = ld && (ld.charType === 1 || ld.charType === 3 || rawKey.includes('_diy')) && ldName ? ldName : u.n;
      return {
        entityId: u.id,
        name,
        chess: u.c,
        baseChessKey: baseKey,
        charId: (ld && ld.charId) || u.av || '',
        elite: u.star === 'b',
        star: u.star,
        tier: u.lv,
        equips: u.eqn && u.eqn.length ? u.eqn : (u.eq || []),
        potential: ld ? (ld.potentialRank ?? 0) + 1 : null,
        skill: ld && (ld.skillIndex ?? -1) >= 0 ? ld.skillIndex + 1 : null,
        moduleId: ld ? (ld.currentEquip || '') : '',
        bondList: ld ? (ld.bondList || []) : [],
      };
    };

    const board = (st.board || []).map((u: any) => ({
      ...enrichUnit(u),
      x: u.x,
      y: u.y,
      col: u.y - colOffset,
      row: rowOffset - u.x,
      dn: u.dn,
      facing: DIR_MAP[u.dn] ?? null,
      ...(u.isSummon || u.is_summon || u.f === 3 || u.kind === 'summon' ? { isSummon: true } : {}),
    }));
    const summons = Array.isArray((st as any).summons)
      ? (st as any).summons.map((s: any) => ({
          entityId: s.id ?? s.entityId,
          name: s.n || s.name || '',
          x: s.x,
          y: s.y,
          col: s.col !== undefined ? Number(s.col) : Number(s.y) - colOffset,
          row: s.row !== undefined ? Number(s.row) : rowOffset - Number(s.x),
          dn: s.dn,
          facing: DIR_MAP[s.dn] ?? s.facing ?? null,
        }))
      : undefined;
    const bench = (st.bench || []).map((u: any) => {
      const slotNum = benchReverse ? 9 - Number(u.slot) : Number(u.slot);
      return {
        ...enrichUnit(u),
        slot: slotNum,
        rawSlot: u.slot,
        ...(u.isSummon || u.is_summon || u.f === 3 || u.kind === 'summon' ? { isSummon: true } : {}),
      };
    });
    const isBeqElite = (e: any): boolean => {
      if (typeof e?.elite === 'boolean') return e.elite;
      if (typeof e?.golden === 'boolean') return e.golden;
      if (typeof e?.isGolden === 'boolean') return e.isGolden;
      if (e?.star === 'b' || e?.star === 'B' || e?.star === 2) return true;
      if (e?.star === 'a' || e?.star === 'A' || e?.star === 1) return false;
      const chessNum = Number(e?.c);
      const dataAny = this.data as any;
      const rawKey: string =
        (Number.isFinite(chessNum) && (
          dataAny?.itemIds?.get?.(chessNum) ||
          dataAny?.chessIds?.get?.(chessNum) ||
          this.data?.charIds?.get?.(chessNum)
        )) ||
        (typeof e?.chessId === 'string' ? e.chessId : '') ||
        (typeof e?.key === 'string' ? e.key : '') ||
        (typeof e?.c === 'string' ? e.c : '');
      if (!rawKey) return false;
      return Boolean(
        this.data?.upgradeOf?.has?.(rawKey) ||
        dataAny?.upgraded?.has?.(rawKey) ||
        rawKey.endsWith('_b')
      );
    };
    const beq = (st.beq || []).map((e: any) => ({
      entityId: e.id,
      name: e.full || e.n,
      shortName: e.n,
      chess: e.c,
      elite: isBeqElite(e),
      slot: Number(e.slot) + eqOff,
      rawSlot: e.slot,
    }));
    const shop = (st.shop || []).map((c: any) => ({
      slot: c.i,
      name: c.n,
      price: c.p,
      chess: c.chess,
      kind: c.kind === 'item' ? 'equipment' : 'operator',
      tier: c.tier || c.lv || 0,
      lock: !!c.lock,
    }));
    const covenants: Record<string, number> = {};
    for (const cv of st.covenants || []) {
      const nm = cv.name;
      const layers = cv.stack ? cv.stackCount : cv.count;
      if (nm && typeof layers === 'number' && layers > 0) covenants[nm] = layers;
    }
    const teammates = (st.players || []).map((p: any) => ({
      seat: p.seat,
      hp: p.hp,
      gold: p.gold,
      term: p.term,
      playerState: p.playerState,
      ready: p.playerState === 3,
    }));

    return {
      type: 'snapshot',
      seq: ++this.seqCounter,
      capturedAtEpochMs: Date.now(),
      lastFrameAtEpochMs: this.lastFrameAtEpochMs || null,
      lastFrameAgeMs: this.lastFrameAtEpochMs ? Math.max(0, Date.now() - this.lastFrameAtEpochMs) : null,
      lifecyclePhase: this.lifecycle.phase,
      phase: st.phase,
      round: st.round,
      mySeat: st.mySeat,
      mapId: st.mapId,
      modeId: st.modeId,
      gold: st.gold,
      term: st.term,
      price: st.price,
      shopSlots: st.shopSlots,
      hp: st.hp,
      maxHp: st.maxHp,
      note: st.note || '',
      options: st.options || null,
      picked: st.picked ?? null,
      shop,
      board,
      ...(summons !== undefined ? { summons } : {}),
      bench,
      beq,
      ...(typeof (st as any).deployCap === 'number' ? { deployCap: (st as any).deployCap } : {}),
      covenants,
      command: st.command,
      commandChoices: st.commandChoices || [],
      prepReady: st.prepReady ?? false,
      decision: st.decision,
      bounty: st.bounty,
      banPool: st.banPool,
      teammates,
      hasLoadouts: loadouts.length > 0,
      loadoutCount: loadouts.length,
      health: {
        gaps: this.flows.gaps + this.proxyFlows.gaps,
        resets: this.flows.resets + this.proxyFlows.resets,
        framesPushed: this.framesPushed,
        lastError: this.lastError,
      },
      timing: {
        lastPrepEnterEpochMs: this.lastPrepEnterEpochMs || null,
        rawDeadlineBe: this.rawDeadlineBe,
        rawDeadlineHex: this.rawDeadlineHex,
        deadlineHistory: this.deadlineHistory.slice(-6),
      },
    };
  }

  consumeDirty(): boolean {
    const d = this.dirty;
    this.dirty = false;
    return d;
  }
}
