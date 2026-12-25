// SPDX-License-Identifier: GPL-3.0-or-later
// Workbench adapter, 2026-12-16; model and rules updated for AlphaArk v0.3.2 on 2026-12-24. Use the original AlphaArk candidate generator,
// tokenizer, attention network, placement generator and scorer on an observed seat.
// No replay of a simulated shop, no networking and no input-device access here.
// The low-reposition build uses the archived v0.3.0 upstream checkout.
const LEGACY_ASSETS: bool = option_env!("STRONGHOLD_ALPHAARK_LEGACY").is_some();
const ECON_MODEL: &str = if LEGACY_ASSETS { "econ-v0.3.0" } else { "econ-v0.3.2" };
const PLACEMENT_MODEL: &str = if LEGACY_ASSETS { "placement-v0.1.0.genrs" } else { "placement-v0.2.0.genrs" };

use aa::diy::{BringSt, DiyPick, ViewGuard};
use aa::econ::{
    attn::{forward_toks, AttnWork},
    cands::{Act, EnumExtra},
    encode::St,
};
use aa::env::Shared;
use aa::game::{Dir, Game, Key, Kind, Loc, Offer, OfferSlot, Phase, Piece, Slot};
use aa::gen::{GenRs, ScorerRs};
use aa::teach::{self, Plan, WaveJs};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use stronghold_rs as aa;

type Result<T> = std::result::Result<T, String>;
fn arr(x: &Value) -> &[Value] {
    x.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn num(x: &Value, d: i64) -> i64 {
    x.as_i64().unwrap_or(d)
}
fn flag(x: &Value) -> bool {
    x.as_bool().unwrap_or(false)
}
fn text(x: &Value) -> &str {
    x.as_str().unwrap_or("")
}
fn uids(x: &Value) -> Vec<u32> {
    arr(x)
        .iter()
        .filter_map(|v| u32::try_from(v.as_u64()?).ok())
        .collect()
}
fn key(v: &Value) -> Result<Key> {
    let (c, r) = (num(&v[0], -99), num(&v[1], -99));
    if !(0..=6).contains(&c) || !(0..=3).contains(&r) {
        return Err("tile out of bounds".into());
    }
    Ok((12 - r as i32, 3 + c as i32))
}
fn plan_json(p: &Plan) -> Value {
    Value::Array(p.iter().map(|(u,(r,c),d)|json!({"uid":u,"cell":[c-3,12-r],"dir":d.as_str().to_ascii_lowercase()})).collect())
}
fn plan_to_rows(p: &Plan) -> Vec<Value> {
    p.iter()
        .map(|&(u, (r, c), d)| json!([u, format!("{},{}", r, c), d.as_str()]))
        .collect()
}
fn parse_plan(rows: &[Value]) -> Result<Plan> {
    rows.iter()
        .map(|v| {
            let uid = v[0]
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or("bad plan uid")?;
            let (a, b) = text(&v[1]).split_once(',').ok_or("bad plan tile")?;
            let k = (a.parse().map_err(|_| "row")?, b.parse().map_err(|_| "col")?);
            Ok((uid, k, Dir::parse(text(&v[2])).ok_or("bad direction")?))
        })
        .collect()
}

/// 等价干员签名：被 econ_links 关联的干员不参与互换；否则按精确 ID（含精锐区分）与装备 ID 序列匹配。
fn unit_equiv_sig(p: &Piece, linked_uids: &HashSet<u32>) -> (u32, u16, Vec<u16>) {
    let lock = if linked_uids.contains(&p.uid) { p.uid } else { 0 };
    let mut items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
    items.sort_unstable();
    (lock, p.id, items)
}

/// 标准 O(m^3) 精确 Kuhn-Munkres (Hungarian) 最小代价二分匹配。
/// 输入 m x m 非负代价矩阵，返回 ans[row] = col。
fn hungarian_min_cost(cost: &[Vec<i32>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return vec![];
    }
    let inf = i32::MAX / 4;
    let mut u = vec![0i32; n + 1];
    let mut v = vec![0i32; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![0usize; n];
    for j in 1..=n {
        if p[j] > 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

/// 对完全等价（同名、同精锐、同装备、未关联）的干员组做最小移动代价重新指派 UID，彻底消除无收益互换。
fn canonicalize_plan(
    plan: &Plan,
    chosen: &[Piece],
    cur_pos: &HashMap<u32, (Key, Dir)>,
    linked_uids: &HashSet<u32>,
) -> Plan {
    let mut groups: HashMap<(u32, u16, Vec<u16>), Vec<usize>> = HashMap::new();
    let by_uid: HashMap<u32, &Piece> = chosen.iter().map(|p| (p.uid, p)).collect();
    for (idx, &(uid, _, _)) in plan.iter().enumerate() {
        if let Some(p) = by_uid.get(&uid) {
            groups
                .entry(unit_equiv_sig(p, linked_uids))
                .or_default()
                .push(idx);
        }
    }
    let mut out = plan.clone();
    for indices in groups.values() {
        if indices.len() < 2 {
            continue;
        }
        let mut group_uids: Vec<u32> = indices.iter().map(|&i| plan[i].0).collect();
        group_uids.sort_unstable();
        let m = group_uids.len();
        let mut cost = vec![vec![10i32; m]; m];
        for (ri, &uid) in group_uids.iter().enumerate() {
            if let Some(&(ck, cd)) = cur_pos.get(&uid) {
                for (ci, &pidx) in indices.iter().enumerate() {
                    let (_, tk, td) = plan[pidx];
                    cost[ri][ci] = if ck == tk && cd == td {
                        0
                    } else if ck == tk {
                        2
                    } else {
                        10
                    };
                }
            } else {
                for ci in 0..m {
                    cost[ri][ci] = 0;
                }
            }
        }
        let assign = hungarian_min_cost(&cost);
        for (ri, &ci) in assign.iter().enumerate() {
            let pidx = indices[ci];
            out[pidx].0 = group_uids[ri];
        }
    }
    out
}

/// 统计方案相对当前实机站位的物理换位代价：(异格移动人数, 原地转向人数, 纯置换环个数)。
fn plan_move_cost(plan: &Plan, cur_pos: &HashMap<u32, (Key, Dir)>) -> (usize, usize, usize) {
    let mut moves = 0usize;
    let mut turns = 0usize;
    let mut move_edges: HashMap<Key, Key> = HashMap::new();
    for &(uid, dst, ddir) in plan {
        if let Some(&(src, sdir)) = cur_pos.get(&uid) {
            if src != dst {
                moves += 1;
                move_edges.insert(src, dst);
            } else if sdir != ddir {
                turns += 1;
            }
        }
    }
    // 每个纯置换环（有向图中出度均为 1 的封闭环）在实机 _reposition 中需要多 1 次中转格拖动。
    let mut visited: HashSet<Key> = HashSet::new();
    let mut cycles = 0usize;
    for &start in move_edges.keys() {
        if visited.contains(&start) {
            continue;
        }
        let mut chain: HashMap<Key, usize> = HashMap::new();
        let mut cur = start;
        while let Some(&nxt) = move_edges.get(&cur) {
            if visited.contains(&cur) {
                break;
            }
            if let Some(&pos) = chain.get(&cur) {
                if chain.len() - pos >= 2 {
                    cycles += 1;
                }
                break;
            }
            chain.insert(cur, chain.len());
            cur = nxt;
            if visited.contains(&cur) {
                break;
            }
            if let Some(&pos) = chain.get(&cur) {
                if chain.len() - pos >= 2 {
                    cycles += 1;
                }
                break;
            }
        }
        for k in chain.into_keys() {
            visited.insert(k);
        }
    }
    (moves, turns, cycles)
}

struct Engine {
    sh: Shared,
    gen: GenRs,
    scorer: ScorerRs,
    names: HashMap<String, u16>,
    items: HashMap<String, u16>,
}
impl Engine {
    fn new() -> Result<Self> {
        let sh = Shared::load(Some(ECON_MODEL));
        if sh.attn.is_none() {
            return Err("no attention weights".into());
        }
        let mut names = HashMap::new();
        for (i, r) in sh.d.chess.iter().enumerate() {
            if !r.is_diy && !r.is_golden && !r.name.is_empty() && r.visible {
                let prior = names.insert(r.name.clone(), i as u16);
                if let Some(old) = prior {
                    if sh.d.ch_raw(old).tier != r.tier {
                        return Err(format!("ambiguous {}", r.name));
                    }
                }
            }
        }
        let mut items = HashMap::new();
        for (i, r) in sh.d.items.iter().enumerate() {
            if !r.is_golden && !r.name.is_empty() {
                items.insert(r.name.clone(), i as u16);
            }
        }
        // Some enhanced items have a different display name from the base item.
        for (i, r) in sh.d.items.iter().enumerate() {
            if r.is_golden && !r.name.is_empty() {
                items.entry(r.name.clone()).or_insert(i as u16);
            }
        }
        Ok(Self {
            sh,
            gen: GenRs::load(PLACEMENT_MODEL)?,
            scorer: ScorerRs::load("placement-scorer-v0.1.0.bin")?,
            names,
            items,
        })
    }

    fn item(&self, v: &Value) -> Result<u16> {
        let name = v.as_str().unwrap_or(text(&v["name"]));
        let id = *self
            .items
            .get(name)
            .ok_or_else(|| format!("unknown item {}", name))?;
        if flag(&v["elite"]) {
            Ok(self.sh.d.it(id).golden.unwrap_or(id))
        } else {
            Ok(id)
        }
    }

    fn seat<'a>(&'a self, q: &Value) -> Result<Game<'a>> {
        let sh = &self.sh;
        let mut g = Game::new(&sh.d, 1);
        // Remove every randomized setup field read by the policy. A missing boss
        // stays unknown. No privileged map, future waves or simulated rolls.
        g.round = num(&q["round"], 1);
        g.shop.level = num(&q["level"], 1);
        if !(1..=15).contains(&g.round) || !(1..=6).contains(&g.shop.level) {
            return Err("bad round/level".into());
        }
        g.phase = Phase::Prep;
        g.real_battles = true;
        g.stage_id = match text(&q["map"]) {
            "" => None,
            id => {
                let s = format!("act3autochess_{}", id);
                if sh.d.rec("stages", &s).is_none() {
                    return Err(format!("unknown map {}", id));
                }
                Some(s)
            }
        };
        g.setup.stage_id = g.stage_id.clone();
        g.setup.factions.clear();
        g.setup.type_slots.clear();
        g.setup.picks.fill(None);
        g.boss_id = q["boss"]
            .as_str()
            .filter(|x| x.starts_with("boss_"))
            .map(str::to_owned);
        g.setup.boss_id = g.boss_id.clone();
        g.setup.hidden_boss_id = if g.round == 15 {
            g.boss_id.clone()
        } else {
            None
        };
        g.bond_choice = None;
        g.disabled_bonds.clear();
        g.static_inactive_bonds = sh.d.mode_inactive_bonds.clone();
        g.banned_chess.clear();
        let bid = |s: &str| {
            sh.d.bonds
                .iter()
                .position(|b| b.name == s || b.id == s)
                .map(|i| i as u8)
        };
        for name in arr(&q["bans"]) {
            if let Some(id) = bid(text(name)) {
                g.disabled_bonds.push(id);
            }
        }
        for (i, ch) in sh.d.chess.iter().enumerate() {
            if ch.bonds.iter().any(|b| g.disabled_bonds.contains(b)) {
                g.banned_chess.push(i as u16);
            }
        }
        g.pool = aa::pool::SharedPool::new(&sh.d, &g.banned_chess);
        if let Some(layers) = q["layers"].as_object() {
            for (k, v) in layers {
                if let Some(id) = bid(k) {
                    g.layers.push((id, num(v, 0).clamp(0, 999) as f64));
                }
            }
        }
        g.band_id = Some(
            q["band"]
                .as_str()
                .filter(|s| s.starts_with("band_"))
                .unwrap_or("band_bonus")
                .into(),
        );
        g.funds = num(&q["money"], 0).clamp(0, 999) as f64;
        g.lp = num(&q["hp"], 30).clamp(0, 999) as f64;
        g.shop.frozen = flag(&q["frozen"]);
        g.shop.free_refreshes = num(&q["free"], 0).clamp(0, 99);
        g.shop.upgrade_price = num(&q["upgrade"], 99).clamp(0, 999) as f64;
        g.deploy_cap_bonus = num(&q["cap"], 8).clamp(1, 12) - sh.d.deploy_cap();
        g.preps_ended = g.round - 1;
        let boss = g.round >= 14;
        let wave = aa::waves::Wave {
            template_id: None,
            spawns: vec![],
            time_limit: 0.,
            pick: None,
        };
        if boss {
            g.boss_wave = Some(wave);
        } else {
            g.wave = Some(wave);
        }
        let mut names = self.names.clone();
        if let Some(tab) = sh.diy {
            let mut st = BringSt {
                tier: 5,
                picks: vec![],
                used_owned: vec![],
                off: g.diy_off(),
                tab,
            };
            if let Some(ti) = tab.tier_ix(5) {
                let t = &tab.tiers[ti];
                for (ci, c) in t.cands.iter().enumerate() {
                    if st.picks.len() >= t.cap || names.contains_key(&c.name) {
                        continue;
                    }
                    let si = st.picks.len();
                    let base = t.slots[si];
                    let golden = sh.d.golden_chess(base).ok_or("invalid DIY slot")?;
                    names.insert(c.name.clone(), base);
                    st.picks.push(DiyPick {
                        base,
                        golden,
                        tier: 5,
                        ti,
                        ci,
                        si,
                    });
                }
            }
            // Only observed cards enter the seat, even with the T5 loadout installed.
            g.diy_apply(&st);
        }
        let op = |v: &Value| -> Result<u16> {
            let name = text(&v["name"]);
            let id = *names
                .get(name)
                .ok_or_else(|| format!("unknown operator {}", name))?;
            if flag(&v["elite"]) {
                Ok(sh.d.golden_chess(id).unwrap_or(id))
            } else {
                Ok(id)
            }
        };
        if let Some(tiles) = q["tiles"].as_array() {
            let mut dm = vec![];
            for t in tiles {
                let k = key(t)?;
                if dm.iter().any(|&(cell, _)| cell == k) {
                    return Err("duplicate map tile".into());
                }
                dm.push((k, !flag(&t[2])));
            }
            dm.sort_by_key(|x| x.0);
            g.deploy_map = Some(dm);
        }
        g.deploy_map_now();
        let mut ids = HashSet::new();
        g.uid_seq = 10000;
        for (area, max) in [("board", 24), ("bench", 10), ("bag", 5)] {
            if arr(&q[area]).len() > max {
                return Err("too many pieces".into());
            }
            for v in arr(&q[area]) {
                let uid = u32::try_from(num(&v["uid"], 0)).map_err(|_| "bad identity")?;
                if uid == 0 || uid >= 10000 || !ids.insert(uid) {
                    return Err("repeated identity".into());
                }
                let mut p = if area == "bag" {
                    g.new_piece(Kind::Item, self.item(v)?)
                } else {
                    let mut p = g.new_piece(Kind::Chess, op(v)?);
                    for it in arr(&v["items"]).iter().take(4) {
                        p.items.push(g.new_piece(Kind::Item, self.item(it)?));
                    }
                    p
                };
                p.uid = uid;
                if area == "board" {
                    let pos = key(&v["cell"])?;
                    if g.board.has(pos) {
                        return Err("two pieces on one tile".into());
                    }
                    p.dir = Some(
                        Dir::parse(&text(&v["dir"]).to_ascii_uppercase()).unwrap_or(Dir::Right),
                    );
                    g.board.set(pos, p);
                } else {
                    let idx = num(&v["slot"], -1) as usize;
                    if idx >= max {
                        return Err("invalid slot".into());
                    }
                    let target = if area == "bag" {
                        &mut g.temp[idx]
                    } else {
                        &mut g.hand[idx]
                    };
                    if target.is_some() {
                        return Err("duplicate slot".into());
                    }
                    *target = Some(p);
                }
            }
        }
        if g.deploy_count() > g.deploy_cap() {
            return Err("invalid field count".into());
        }
        // An unrecognised occupied slot is not an empty slot. Tokens block room
        // without becoming candidates for an anonymous sale.
        for (k, limit) in [("unknown_bench", 10), ("unknown_bag", 5)] {
            for n in arr(&q[k]) {
                let idx = num(n, -1) as usize;
                if idx >= limit {
                    return Err("invalid obscured slot".into());
                }
                let p = g.new_piece(Kind::Token, 0);
                let target = if k == "unknown_bench" {
                    &mut g.hand[idx]
                } else {
                    &mut g.temp[idx]
                };
                if target.is_none() {
                    *target = Some(p);
                }
            }
        }
        for v in arr(&q["links"]) {
            if let (Some(a), Some(b)) = (v[0].as_u64(), v[1].as_u64()) {
                if ids.contains(&(a as u32)) && ids.contains(&(b as u32)) {
                    g.econ_links.push((a as u32, b as u32));
                }
            }
        }
        g.bonds = g.compute_bonds();
        let promo = flag(&q["promo"]);
        let width = num(
            &q["width"],
            if promo {
                3
            } else {
                sh.d.shop_slots(g.shop.level).0 + 1
            },
        )
        .clamp(1, 6) as usize;
        g.shop.slots = vec![None; width];
        let mut offers = vec![];
        let mut seen_slots = HashSet::new();
        for v in arr(&q["shop"]) {
            let idx = num(&v["idx"], -1) as usize;
            if idx >= width || !seen_slots.insert(idx) {
                return Err("invalid shop index".into());
            }
            let (kind, id, default) = if text(&v["kind"]) == "equipment" {
                let id = self.item(v)?;
                (Kind::Item, id, sh.d.item_price(id))
            } else {
                let id = op(v)?;
                (Kind::Chess, id, sh.d.chess_price(id))
            };
            if promo {
                offers.push((
                    idx,
                    OfferSlot {
                        kind,
                        id,
                        price: 0.,
                        sold: false,
                    },
                ));
            } else {
                g.shop.slots[idx] = Some(Slot {
                    kind,
                    id,
                    base_price: v["price"].as_f64().unwrap_or(default),
                    frozen: g.shop.frozen,
                    sold: false,
                });
            }
        }
        if promo {
            offers.sort_by_key(|x| x.0);
            if offers.is_empty() || offers.iter().enumerate().any(|(i, x)| i != x.0) {
                return Err("unreadable free choice".into());
            }
            g.offers.push(Offer {
                tier: None,
                source: "merge".into(),
                label: None,
                slots: offers.into_iter().map(|x| x.1).collect(),
                picks: Some(1),
                taken: 0,
                due: g.round,
            });
        }
        Ok(g)
    }

    fn rank(&self, q: &Value, g: &mut Game, phase: &str) -> Result<Value> {
        let sh = &self.sh;
        let stats = St {
            refreshes: num(&q["refreshes"], 0),
            buys: num(&q["buys"], 0),
            sells: num(&q["sells"], 0),
            steps: num(&q["steps"], 0),
        };
        let ctx = g.cctx(&sh.tabs);
        let ex = EnumExtra {
            froze: flag(&q["froze"]),
            fielded: &uids(&q["fielded"]),
            benched: &uids(&q["benched"]),
            linked: &uids(&q["linked"]),
        };
        let mut cands = match phase {
            "offer" => g.enumerate_offer(&sh.tabs, &ctx),
            "econ" => g.enumerate_econ(&sh.tabs, &sh.gains, &ctx, &ex),
            "card" => {
                let cards = arr(&q["cards"]);
                if cards.is_empty() || cards.len() > 6 {
                    return Err("invalid number of reward cards".into());
                }
                let available: Vec<_> = (0..cards.len()).collect();
                g.enumerate_cards(&sh.tabs, cards, &available, &|g, k| g.bounty_kill_chance(k))
            }
            "diy" => {
                let tab = sh.diy.ok_or("missing T5 table")?;
                let st = BringSt {
                    tier: 5,
                    picks: vec![],
                    used_owned: vec![],
                    off: g.diy_off(),
                    tab,
                };
                g.diy_candidates(&sh.tabs, &st)
            }
            _ => return Err("unknown phase".into()),
        };
        let econ_no_link =
            flag(&q["no_link"]) || std::env::var("ECON_NO_LINK").as_deref() == Ok("1");
        if phase == "econ" && econ_no_link {
            let filtered: Vec<_> = cands
                .iter()
                .filter(|c| !matches!(c.act, Act::Link(_, _)))
                .cloned()
                .collect();
            if !filtered.is_empty() {
                cands = filtered;
            }
        }
        if phase == "econ" {
            let filtered: Vec<_> = cands
                .iter()
                .filter(|c| match c.act {
                    Act::Buy(slot) => g
                        .shop
                        .slots
                        .get(slot)
                        .and_then(|s| s.as_ref())
                        .map(|card| {
                            !(card.kind == Kind::Item
                                && sh
                                    .d
                                    .items
                                    .get(card.id as usize)
                                    .map(|it| it.name == "投机骰子")
                                    .unwrap_or(false))
                        })
                        .unwrap_or(true),
                    _ => true,
                })
                .cloned()
                .collect();
            if !filtered.is_empty() {
                cands = filtered;
            }
        }
        if cands.is_empty() {
            return Err("no legal choices".into());
        }
        let score = if phase == "diy" || phase == "card" {
            None
        } else {
            let s = g.score_lineup(&sh.tabs, &sh.score, num(&q["enemies"], 0) as f64);
            Some((s.total, s.dmg, s.surv, s.pen))
        };
        let tk = g.tokens(&sh.tabs, &ctx, &stats, phase, score, &cands);
        let (logits, value) = forward_toks(
            sh.attn.as_ref().ok_or("missing network")?,
            &mut AttnWork::default(),
            &tk,
            &cands,
        );
        if !value.is_finite()
            || logits.len() != cands.len()
            || !logits.iter().all(|x| x.is_finite())
        {
            return Err("invalid attention result".into());
        }
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|i, j| logits[*j].partial_cmp(&logits[*i]).unwrap());
        let mut ranked = Vec::new();
        for i in order {
            let act = &cands[i].act;
            let mut d: Value = serde_json::from_str(&act.json()).map_err(|e| e.to_string())?;
            d["logit"] = json!(logits[i]);
            d["index"] = json!(i);
            if let Act::Buy(slot) = act {
                let card = g.shop.slots[*slot].clone().ok_or("missing card")?;
                d["price"] = json!(g.price_of(&card) as i64);
            }
            if let Act::Diy(ti, ci) = act {
                if let Some(tab) = sh.diy {
                    d["name"] = json!(tab.tiers[*ti].cands[*ci].name);
                }
            }
            ranked.push(d);
        }
        Ok(
            json!({"phase":phase,"ranked":ranked,"value":value,"tokens":tk.n(),"features":aa::econ::cands::dyn_w()}),
        )
    }

    fn layout(&self, q: &Value, g: &mut Game) -> Result<Value> {
        let sh = &self.sh;
        let move_penalty = q["move_penalty"].as_f64().unwrap_or(0.0).max(0.0);
        let turn_penalty = q["turn_penalty"].as_f64().unwrap_or(0.0).max(0.0);
        let cycle_penalty = q["cycle_penalty"].as_f64().unwrap_or(0.0).max(0.0);
        let include_current = flag(&q["include_current"]);
        let match_identical = flag(&q["match_identical"]);
        let incremental_field = flag(&q["incremental_field"]);
        let has_stable_opts = include_current
            || match_identical
            || incremental_field
            || move_penalty > 0.0
            || turn_penalty > 0.0
            || cycle_penalty > 0.0;

        // 在任何上场或启发式覆盖棋盘之前，先抓拍真实当前站位与关联集合。
        let cur_pos: HashMap<u32, (Key, Dir)> = g
            .board
            .v
            .iter()
            .filter(|x| x.1.kind == Kind::Chess)
            .map(|&(k, ref p)| (p.uid, (k, p.dir.unwrap_or(Dir::Right))))
            .collect();
        let linked_uids: HashSet<u32> = g
            .econ_links
            .iter()
            .flat_map(|&(a, b)| [a, b])
            .collect();

        let incoming = q["field_uid"].as_u64().map(|u| u as u32);
        let original: HashSet<Key> = g.board.v.iter().map(|x| x.0).collect();
        if let Some(uid) = incoming {
            if !matches!(g.find(uid), Some(Loc::Hand(_))) || !g.apply_cand(&Act::Field(uid)) {
                return Err("cannot field that unit".into());
            }
        }
        let chosen: Vec<Piece> = g
            .board
            .v
            .iter()
            .filter(|x| x.1.kind == Kind::Chess)
            .map(|x| x.1.clone())
            .collect();
        if chosen.is_empty() {
            return Ok(json!({"plan":[],"source":"empty","scored":0}));
        }
        let mut seed = g.clone();
        // Original layoutOnly and link strategy provide one candidate. Exactly the
        // fielded identities must be retained even if the legacy deploy heuristic fails.
        let plan = seed.plan_layout(&chosen);
        for _ in 0..3 {
            let mut moved = false;
            for p in &chosen {
                if let Some(&(_, k, d)) = plan.iter().find(|x| x.0 == p.uid) {
                    let loc = seed.find(p.uid);
                    if loc == Some(Loc::Board(k))
                        && seed.piece(p.uid).and_then(|v| v.dir) == Some(d)
                    {
                        continue;
                    }
                    if seed.move_to_board(p.uid, k.0, k.1, d).is_ok() && loc != Some(Loc::Board(k))
                    {
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        seed.auto_links(&sh.gains);
        seed.place_links(&sh.gains);
        if chosen
            .iter()
            .all(|p| matches!(seed.find(p.uid), Some(Loc::Board(_))))
        {
            *g = seed;
        }
        let leader = g.round >= 14;
        // The live client never provides a simulation seed or hidden spawn list.
        let wave = WaveJs {
            template_id: None,
            spawns: vec![],
            routes: json!([]),
            time_limit: 0.,
            overrides: Value::Null,
            actions: vec![],
            leader,
        };
        let s = teach::state_of(g, &wave, leader);
        let request = json!({"state":s,"seed":num(&q["seed"],0),"mode":if leader{"b"}else{"a"},"K":if leader{0}else{16},"plans":!leader});
        let reply = self.gen.respond(&request)?;
        if let Some(why) = reply["fallback"].as_str() {
            if why.starts_with("feats:") {
                return Err(why.into());
            }
        }
        let mut rows: Vec<Vec<Value>> = if leader {
            vec![arr(&reply["plan"]).to_vec()]
        } else {
            arr(&reply["plans"])
                .iter()
                .map(|x| arr(x).to_vec())
                .collect()
        };
        let mut plans: Vec<Plan> = rows.iter().map(|x| parse_plan(x)).collect::<Result<_>>()?;
        if plans.is_empty() {
            return Err("empty set of layouts".into());
        }
        let dm = g.deploy_map_now();

        // 分支 A：回合中上场（incremental_field），保持现有场上队友原地不动，仅对新上场干员候选空位与朝向打分。
        if let Some(uid) = incoming {
            if !leader && incremental_field {
                let u_piece = g.piece(uid).ok_or("unknown field identity")?.clone();
                let dm_set: HashSet<Key> = dm.iter().map(|t| t.0).collect();
                let seed_kd = if let Some(Loc::Board(k)) = g.find(uid) {
                    let d = g.piece(uid).and_then(|v| v.dir).unwrap_or(Dir::Right);
                    Some((k, d))
                } else {
                    None
                };
                let mut seen_cd: HashSet<(Key, &'static str)> = HashSet::new();
                let mut cands_cd: Vec<(Key, Dir)> = Vec::new();
                for p in &plans {
                    if let Some(&(_, k, d)) = p.iter().find(|x| x.0 == uid) {
                        if !original.contains(&k)
                            && dm_set.contains(&k)
                            && g.legal(&u_piece, k.0, k.1, None)
                            && seen_cd.insert((k, d.as_str()))
                        {
                            cands_cd.push((k, d));
                        }
                    }
                }
                if let Some((k, d)) = seed_kd {
                    if !original.contains(&k)
                        && dm_set.contains(&k)
                        && g.legal(&u_piece, k.0, k.1, None)
                        && seen_cd.insert((k, d.as_str()))
                    {
                        cands_cd.push((k, d));
                    }
                }
                if cands_cd.is_empty() {
                    'scan: for &(k, _) in &dm {
                        for d in [Dir::Right, Dir::Down, Dir::Left, Dir::Up] {
                            if !original.contains(&k)
                                && dm_set.contains(&k)
                                && g.legal(&u_piece, k.0, k.1, None)
                                && seen_cd.insert((k, d.as_str()))
                            {
                                cands_cd.push((k, d));
                                if cands_cd.len() >= 32 {
                                    break 'scan;
                                }
                            }
                        }
                    }
                }
                if !cands_cd.is_empty() {
                    let base_existing: Plan = cur_pos
                        .iter()
                        .map(|(&u, &(k, d))| (u, k, d))
                        .collect();
                    let inc_plans: Vec<Plan> = cands_cd
                        .iter()
                        .map(|&(k, d)| {
                            let mut pl = base_existing.clone();
                            pl.push((uid, k, d));
                            pl
                        })
                        .collect();
                    let inc_rows: Vec<Vec<Value>> =
                        inc_plans.iter().map(|pl| plan_to_rows(pl)).collect();
                    let inc_vals: Vec<f32> = self
                        .scorer
                        .heads(&self.gen, &s, &inc_rows)?
                        .iter()
                        .zip(&inc_plans)
                        .map(|(h, pl)| {
                            self.scorer
                                .objective(&h.0, teach::prep_positional(g, pl))
                        })
                        .collect();
                    if inc_vals.len() != inc_plans.len() || !inc_vals.iter().all(|v| v.is_finite())
                    {
                        return Err("invalid placement scores".into());
                    }
                    let mut best_inc = 0usize;
                    for i in 1..inc_vals.len() {
                        if inc_vals[i] > inc_vals[best_inc] {
                            best_inc = i;
                        }
                    }
                    let (bk, bd) = cands_cd[best_inc];
                    let out = plan_json(&vec![(uid, bk, bd)]);
                    return Ok(json!({
                        "plan": out,
                        "source": "scorer",
                        "picked": best_inc,
                        "scored": inc_vals.len(),
                        "samples": 16,
                        "fallback": reply["fallback"],
                        "scores": inc_vals,
                        "incremental": true
                    }));
                }
            }
        }

        // 分支 B/C：普通波回合末或首领波。若开启 include_current，将真实当前棋盘纳入候选列表同台打分。
        let mut current_idx: Option<usize> = None;
        if !leader && incoming.is_none() && include_current {
            let dm_set: HashSet<Key> = dm.iter().map(|t| t.0).collect();
            let mut cur_cells: HashSet<Key> = HashSet::new();
            let mut cur_plan: Plan = Vec::with_capacity(chosen.len());
            let mut cur_ok = true;
            for c in &chosen {
                if let Some(&(k, d)) = cur_pos.get(&c.uid) {
                    if dm_set.contains(&k)
                        && cur_cells.insert(k)
                        && g.legal(c, k.0, k.1, None)
                    {
                        cur_plan.push((c.uid, k, d));
                    } else {
                        cur_ok = false;
                        break;
                    }
                } else {
                    cur_ok = false;
                    break;
                }
            }
            if cur_ok && cur_plan.len() == chosen.len() {
                let mut cur_sig: Vec<(u32, Key, Dir)> = cur_plan.clone();
                cur_sig.sort_by_key(|x| x.0);
                for (i, p) in plans.iter().enumerate() {
                    if p.len() == cur_sig.len() {
                        let mut psig: Vec<(u32, Key, Dir)> = p.clone();
                        psig.sort_by_key(|x| x.0);
                        if psig == cur_sig {
                            current_idx = Some(i);
                            break;
                        }
                    }
                }
                if current_idx.is_none() {
                    current_idx = Some(plans.len());
                    rows.push(plan_to_rows(&cur_plan));
                    plans.push(cur_plan);
                }
            }
        }

        let values = if leader {
            vec![0.0]
        } else {
            self.scorer
                .heads(&self.gen, &s, &rows)?
                .iter()
                .zip(&plans)
                .map(|(h, p)| self.scorer.objective(&h.0, teach::prep_positional(g, p)))
                .collect::<Vec<f32>>()
        };
        if values.len() != plans.len() || !values.iter().all(|v| v.is_finite()) {
            return Err("invalid placement scores".into());
        }

        let mut cand_plans: Vec<Plan> = plans.clone();
        let mut adj_values: Vec<f32> = values.clone();
        let mut cand_costs: Vec<(usize, usize, usize)> = vec![(0, 0, 0); plans.len()];
        let mut best: Option<usize> = None;
        let mut valid_indices: Vec<usize> = Vec::new();
        for i in 0..plans.len() {
            let p = &plans[i];
            if p.len() != chosen.len()
                || p.iter().map(|x| x.1).collect::<HashSet<_>>().len() != p.len()
                || !chosen.iter().all(|c| {
                    p.iter()
                        .any(|x| x.0 == c.uid && g.legal(c, x.1 .0, x.1 .1, None))
                })
                || !p.iter().all(|x| dm.iter().any(|t| t.0 == x.1))
            {
                continue;
            }
            // A mid-shop field action moves only its own piece. The full re-layout
            // is a separate operation once the economy policy ends its turn.
            if let Some(u) = incoming {
                if !p.iter().any(|x| x.0 == u && !original.contains(&x.1)) {
                    continue;
                }
            }
            valid_indices.push(i);
            if match_identical && incoming.is_none() {
                cand_plans[i] = canonicalize_plan(p, &chosen, &cur_pos, &linked_uids);
            }
            if !leader && incoming.is_none() && has_stable_opts {
                let (nm, nt, nc) = plan_move_cost(&cand_plans[i], &cur_pos);
                cand_costs[i] = (nm, nt, nc);
                let penalty = (move_penalty * nm as f64
                    + turn_penalty * nt as f64
                    + cycle_penalty * nc as f64) as f32;
                adj_values[i] = values[i] - penalty;
                let pick = match best {
                    None => true,
                    Some(j) => {
                        let diff = adj_values[i] - adj_values[j];
                        if diff > 1e-6 {
                            true
                        } else if diff.abs() <= 1e-6 {
                            let wi = cand_costs[i].0 + cand_costs[i].1 + cand_costs[i].2;
                            let wj = cand_costs[j].0 + cand_costs[j].1 + cand_costs[j].2;
                            if wi != wj {
                                wi < wj
                            } else {
                                Some(i) == current_idx && Some(j) != current_idx
                            }
                        } else {
                            false
                        }
                    }
                };
                if pick {
                    best = Some(i);
                }
            } else if best.map_or(true, |j| values[i] > values[j]) {
                best = Some(i);
            }
        }
        let mut source = if leader {
            text(&reply["src"])
        } else {
            "scorer"
        };
        let out = if let Some(i) = best {
            let mut chosen_plan = cand_plans[i].clone();
            if let Some(uid) = incoming {
                chosen_plan.retain(|x| x.0 == uid);
            }
            plan_json(&chosen_plan)
        } else if let Some(uid) = incoming {
            // AlphaArk's own Field placement order, restricted to still-free cells.
            let p = g.piece(uid).ok_or("unknown field identity")?.clone();
            let mut legal = vec![];
            for (k, _) in dm {
                if !original.contains(&k) && g.legal(&p, k.0, k.1, None) {
                    legal.push((uid, k, Dir::Right));
                    break;
                }
            }
            if legal.is_empty() {
                return Err("no free legal tile".into());
            }
            source = "field";
            plan_json(&legal)
        } else {
            return Err("no complete valid layout".into());
        };
        let mut resp = json!({"plan":out,"source":source,"picked":best,"scored":if leader{0}else{plans.len()},
                  "samples":if leader{0}else{16},"fallback":reply["fallback"],"scores":values});
        // Workbench change 2026-12-24: expose every valid normal-round candidate
        // so the Python workbench can rerank the same set with battle simulation.
        if !leader && incoming.is_none() && !valid_indices.is_empty() {
            let candidates: Vec<Value> = valid_indices
                .iter()
                .map(|&i| {
                    json!({
                        "index": i,
                        "plan": plan_json(&cand_plans[i]),
                        "score": values[i],
                        "picked": best == Some(i),
                        "current": current_idx == Some(i),
                    })
                })
                .collect();
            if let Some(obj) = resp.as_object_mut() {
                obj.insert("candidates".into(), json!(candidates));
            }
        }
        if !leader && incoming.is_none() && has_stable_opts {
            let (bm, bt, bc) = best.map(|i| cand_costs[i]).unwrap_or((0, 0, 0));
            let kept = best.is_some() && (best == current_idx || (bm == 0 && bt == 0));
            if let Some(obj) = resp.as_object_mut() {
                obj.insert("adjusted_scores".into(), json!(adj_values));
                obj.insert(
                    "current_score".into(),
                    current_idx.map_or(Value::Null, |ci| json!(values[ci])),
                );
                obj.insert(
                    "picked_raw_score".into(),
                    best.map_or(Value::Null, |bi| json!(values[bi])),
                );
                obj.insert("moves".into(), json!(bm));
                obj.insert("turns".into(), json!(bt));
                obj.insert("cycles".into(), json!(bc));
                obj.insert("kept_current".into(), json!(kept));
            }
        }
        Ok(resp)
    }

    fn request(&self, q: &Value) -> Result<Value> {
        let _clear = ViewGuard::new();
        if q["api"] != 1 {
            return Err("workbench protocol mismatch".into());
        }
        if q["op"] == "status" {
            return Ok(json!({"econ": if LEGACY_ASSETS { "0.3.0" } else { "0.3.2" },
                             "placement": if LEGACY_ASSETS { "0.1.0" } else { "0.2.0" }, "scorer":"0.1.0",
                             "device":self.gen.isa_name(),"names":self.names.len(),"items":self.items.len()}));
        }
        if q["op"] == "catalog" {
            let mut ops: Vec<_> = self.names.keys().collect();
            if let Some(tab) = self.sh.diy {
                if let Some(ti) = tab.tier_ix(5) {
                    let t = &tab.tiers[ti];
                    ops.extend(t.cands.iter().take(t.cap).map(|c| &c.name));
                }
            }
            let mut gear: Vec<_> = self.items.keys().collect();
            ops.sort();
            gear.sort();
            return Ok(json!({"operators":ops,"items":gear}));
        }
        let mut g = self.seat(q)?;
        match text(&q["op"]) {
            "rank" => self.rank(q, &mut g, if flag(&q["promo"]) { "offer" } else { "econ" }),
            "layout" => self.layout(q, &mut g),
            "card" => self.rank(q, &mut g, "card"),
            "diy" => self.rank(q, &mut g, "diy"),
            "tiles" => Ok(
                json!({"tiles":g.deploy_map_now().iter().map(|((r,c),m)|json!([c-3,12-r,!m])).collect::<Vec<_>>() }),
            ),
            _ => Err("unknown request".into()),
        }
    }
}

fn main() -> Result<()> {
    // Only the data alongside this binary are ever read. In particular a user's
    // SH_* or ECON_* variables cannot activate training, a server or another policy.
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    std::env::set_current_dir(exe.parent().ok_or("no runner directory")?)
        .map_err(|e| e.to_string())?;
    // Preserve only explicitly allowlisted live-policy runtime flags passed by
    // alphaark_runtime.py (e.g. bloodwolf_runtime sets SH_LAYERS_CAP999=1 and ECON_NO_LINK=1).
    let preserve_flag = |k: &str| -> bool {
        std::env::var(k)
            .map(|v| {
                let s = v.trim();
                s == "1" || s.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false)
    };
    let layers_cap999 = preserve_flag("SH_LAYERS_CAP999");
    let econ_no_link = preserve_flag("ECON_NO_LINK");
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("SH_") || key.starts_with("ECON_") {
            std::env::remove_var(name);
        }
    }
    for (k, v) in [
        ("ECON_VERSION", "act3autochess@V3_1_1"),
        ("SH_DATA_DIR", "data"),
        ("SH_TABLES", "tables_v3_1_1.json"),
        ("SH_DIY", "diy_v3_1_1.json"),
        ("ECON_DIY", "1"),
        ("ECON_DIY_TIERS", "5"),
        ("SH_MAP_FEAT", "1"),
        // Never equip 投机骰子 (upstream default since 2026-12-23): the official
        // game makes it replace the strategy, which the nets cannot play.
        ("SH_EQUIP_BAN", "chess_item_5_06:chess_"),
        // On in live play (the real game has no ×1.3 solo march speed from R3).
        ("SH_REAL_FIXES", "all"),
        ("ECON_NO_ITEM_SELL", "1"),
        ("ECON_MORPHFEAT", "1"),
        ("ECON_OFFER_WAIT", "1"),
        ("ECON_OFFER_FEAT", "1"),
        ("ECON_MERGE_FEAT", "1"),
        ("SH_ITEM_ROW", "1"),
        ("ECON_POTENTIAL", "1"),
        ("ECON_CULTIVATE", "6=3,*=0"),
        ("SH_NO_AUTOSELL", "1"),
    ] {
        std::env::set_var(k, v);
    }
    if layers_cap999 {
        std::env::set_var("SH_LAYERS_CAP999", "1");
    }
    if econ_no_link {
        std::env::set_var("ECON_NO_LINK", "1");
    }
    let engine = Engine::new()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let line = row.map_err(|x| x.to_string())?;
        let result = serde_json::from_str(&line)
            .map_err(|e| e.to_string())
            .and_then(|v| engine.request(&v));
        let value = match result {
            Ok(v) => json!({"api":1,"result":v}),
            Err(why) => json!({"api":1,"error":why}),
        };
        writeln!(out, "{}", value)
            .and_then(|_| out.flush())
            .map_err(|x| x.to_string())?;
    }
    Ok(())
}
