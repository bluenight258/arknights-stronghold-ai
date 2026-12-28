// SPDX-License-Identifier: GPL-3.0-or-later
// 社区 Siracusa AI / Victoria (JayziLi/siracusa-ai) Windows CPU 共用离线适配运行器。
// 两款模型通过同目录 runner_profile.json 切换权重、主盟约、摆位模型与自选池表。
// 仅使用 stdin/stdout 的 api:1 JSON-lines 协议，零网络、零 GPU、零输入设备访问。
use aa::diy::{BringSt, DiyPick, ViewGuard};
use aa::econ::{
    attn::{self, forward_toks, AttnNet, AttnWork},
    cands::{Act, EnumExtra},
    encode::St,
};
use aa::env::Shared;
use aa::gain::{self, Head, LAYERS};
use aa::game::{Dir, Game, Key, Kind, Loc, Offer, OfferSlot, Phase, Piece, Slot};
use aa::gen::{GenRs, ScorerRs};
use aa::ops15;
use aa::teach::{self, Plan, WaveJs};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::{Component, Path};
use stronghold_rs as aa;

type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Deserialize)]
struct RunnerProfile {
    #[serde(default = "default_profile")]
    profile: String,
    #[serde(default = "default_econ_file")]
    econ_file: String,
    #[serde(default = "default_econ_spec")]
    econ_spec: String,
    #[serde(default)]
    econ_version: Option<String>,
    #[serde(default = "default_placement_file")]
    placement_file: String,
    #[serde(default = "default_placement_version")]
    placement_version: String,
    #[serde(default = "default_scorer_file")]
    scorer_file: String,
    #[serde(default = "default_scorer_version")]
    scorer_version: String,
    #[serde(default = "default_main_bond")]
    main_bond: String,
    #[serde(default)]
    default_band: Option<String>,
    #[serde(default = "default_gain_file")]
    gain_file: String,
    #[serde(default)]
    tables_file: Option<String>,
    #[serde(default)]
    loadout_file: Option<String>,
    #[serde(default)]
    diy_file: Option<String>,
}

fn default_profile() -> String {
    "siracusa_v23".into()
}
fn default_econ_file() -> String {
    "siracusa-v23.bin".into()
}
fn default_econ_spec() -> String {
    "siracusa-v23.json".into()
}
fn default_placement_file() -> String {
    "placement/gen3.genrs".into()
}
fn default_placement_version() -> String {
    "gen3".into()
}
fn default_scorer_file() -> String {
    "placement-scorer-v0.1.0.bin".into()
}
fn default_scorer_version() -> String {
    "0.1.0".into()
}
fn default_main_bond() -> String {
    "siracusaShip".into()
}
fn default_gain_file() -> String {
    "data/gain.json".into()
}

impl Default for RunnerProfile {
    fn default() -> Self {
        Self {
            profile: default_profile(),
            econ_file: default_econ_file(),
            econ_spec: default_econ_spec(),
            econ_version: None,
            placement_file: default_placement_file(),
            placement_version: default_placement_version(),
            scorer_file: default_scorer_file(),
            scorer_version: default_scorer_version(),
            main_bond: default_main_bond(),
            default_band: None,
            gain_file: default_gain_file(),
            tables_file: None,
            loadout_file: None,
            diy_file: None,
        }
    }
}

impl RunnerProfile {
    fn resolved_econ_version(&self) -> String {
        if let Some(v) = self.econ_version.as_deref().filter(|s| !s.is_empty()) {
            return v.to_string();
        }
        match self.profile.as_str() {
            "siracusa_v23" => "siracusa-v23".into(),
            "victoria_v1" => "victoria-v1".into(),
            other => other.replace('_', "-"),
        }
    }

    fn resolved_default_band(&self) -> &str {
        if let Some(b) = self
            .default_band
            .as_deref()
            .filter(|s| s.starts_with("band_"))
        {
            return b;
        }
        if self.main_bond == "victoriaShip" {
            "band_damaztic"
        } else {
            "band_gain"
        }
    }
}

fn validate_safe_relpath(raw: &str, base_dir_canon: &Path) -> Result<()> {
    if raw.is_empty() || raw.trim() != raw {
        return Err(format!("invalid profile path: {:?}", raw));
    }
    if raw.contains('\\')
        || raw.contains(':')
        || raw.starts_with('/')
        || raw.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(format!("forbidden profile path: {:?}", raw));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(format!("absolute profile path rejected: {:?}", raw));
    }
    let mut normal_count = 0usize;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => normal_count += 1,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path escape rejected: {:?}", raw));
            }
        }
    }
    if normal_count == 0 {
        return Err(format!("empty relative profile path: {:?}", raw));
    }
    if path.exists() || std::fs::symlink_metadata(path).is_ok() {
        let resolved = std::fs::canonicalize(path)
            .map_err(|e| format!("cannot resolve profile path {:?}: {}", raw, e))?;
        if !resolved.starts_with(base_dir_canon) {
            return Err(format!("profile path escapes runner dir: {:?}", raw));
        }
    }
    Ok(())
}

fn validate_profile(profile: &RunnerProfile, base_dir_canon: &Path) -> Result<()> {
    validate_safe_relpath(&profile.econ_file, base_dir_canon)?;
    validate_safe_relpath(&profile.econ_spec, base_dir_canon)?;
    validate_safe_relpath(&profile.placement_file, base_dir_canon)?;
    validate_safe_relpath(&profile.scorer_file, base_dir_canon)?;
    validate_safe_relpath(&profile.gain_file, base_dir_canon)?;
    for opt in [&profile.tables_file, &profile.loadout_file, &profile.diy_file] {
        if let Some(ref raw) = opt {
            validate_safe_relpath(raw, base_dir_canon)?;
        }
    }
    Ok(())
}

fn load_profile(base_dir_canon: &Path) -> Result<RunnerProfile> {
    let p = Path::new("runner_profile.json");
    let profile = if !p.is_file() {
        RunnerProfile::default()
    } else {
        let raw = std::fs::read_to_string(p).map_err(|e| format!("runner_profile.json: {}", e))?;
        serde_json::from_str(&raw).map_err(|e| format!("runner_profile.json: {}", e))?
    };
    validate_profile(&profile, base_dir_canon)?;
    Ok(profile)
}

fn enabled_diy_tiers(tab: &aa::diy::DiyTable) -> Vec<(usize, &aa::diy::DiyTier)> {
    tab.tiers
        .iter()
        .enumerate()
        .filter(|(_, t)| aa::diy::tier_on(t.tier))
        .collect()
}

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
    Value::Array(
        p.iter()
            .map(|(u, (r, c), d)| {
                json!({"uid":u,"cell":[c-3,12-r],"dir":d.as_str().to_ascii_lowercase()})
            })
            .collect(),
    )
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
    let lock = if linked_uids.contains(&p.uid) {
        p.uid
    } else {
        0
    };
    let mut items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
    items.sort_unstable();
    (lock, p.id, items)
}

/// 标准 O(m^3) 精确匈牙利最小代价二分匹配，返回 ans[row] = col。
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

/// 对完全等价的干员组做最小移动代价重指派 UID，消除无收益互换。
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

/// 统计摆位相对当前站位的换位代价：(异格移动人数, 原地转向人数, 纯置换环数量)。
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

/// 从权重 JSON（支持外层 {"sha256","source","games","spec":{...}} 包装）加载经济网与铃兰主动技头。
fn load_econ_and_suzuran(profile: &RunnerProfile) -> Result<(AttnNet, Option<Head>)> {
    let spec_txt = std::fs::read_to_string(&profile.econ_spec)
        .map_err(|e| format!("{}: {}", profile.econ_spec, e))?;
    let spec_raw: Value =
        serde_json::from_str(&spec_txt).map_err(|e| format!("{}: {}", profile.econ_spec, e))?;
    let spec = spec_raw.get("spec").unwrap_or(&spec_raw);
    let buf = std::fs::read(&profile.econ_file)
        .map_err(|e| format!("{}: {}", profile.econ_file, e))?;
    if buf.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes are not a float32 array",
            profile.econ_file,
            buf.len()
        ));
    }
    let floats: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let ts = attn::tensors_of(&profile.econ_file, spec, &floats)?;
    let net = AttnNet::from_parts(&profile.econ_file, spec, &floats, &ts)?;
    if net.dyn_w != aa::econ::cands::dyn_w() {
        return Err(format!(
            "{}: econ net expects {} dyn features, got {}",
            profile.econ_file,
            net.dyn_w,
            aa::econ::cands::dyn_w()
        ));
    }
    let suzuran = if Path::new(&profile.gain_file).is_file() {
        let base_head = Head::load(&profile.gain_file);
        let mut layers = Vec::with_capacity(LAYERS.len());
        let mut all_present = true;
        for l in LAYERS {
            let wk = format!("suzuran.{}.weight", l);
            let bk = format!("suzuran.{}.bias", l);
            match (ts.get(&wk), ts.get(&bk)) {
                (Some((ws, wr)), Some((_, br))) if ws.len() == 2 => {
                    layers.push((ws[0], ws[1], &floats[wr.clone()], &floats[br.clone()]));
                }
                _ => {
                    all_present = false;
                    break;
                }
            }
        }
        if all_present {
            let arr_layers: [(usize, usize, &[f32], &[f32]); 4] = layers
                .try_into()
                .map_err(|_| "suzuran layer count mismatch".to_string())?;
            Some(base_head.with(arr_layers)?)
        } else {
            None
        }
    } else {
        None
    };
    Ok((net, suzuran))
}

struct Engine {
    profile: RunnerProfile,
    sh: Shared,
    suzuran: Option<Head>,
    gen: GenRs,
    scorer: ScorerRs,
    names: HashMap<String, u16>,
    items: HashMap<String, u16>,
}

impl Engine {
    fn new(profile: RunnerProfile) -> Result<Self> {
        let mut sh = Shared::load(None);
        let (attn_net, suzuran) = load_econ_and_suzuran(&profile)?;
        sh.attn = Some(attn_net);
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
        for (i, r) in sh.d.items.iter().enumerate() {
            if r.is_golden && !r.name.is_empty() {
                items.entry(r.name.clone()).or_insert(i as u16);
            }
        }
        Ok(Self {
            gen: GenRs::load(&profile.placement_file)?,
            scorer: ScorerRs::load(&profile.scorer_file)?,
            profile,
            sh,
            suzuran,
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
                .unwrap_or_else(|| self.profile.resolved_default_band())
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
            let enabled = enabled_diy_tiers(tab);
            let default_tier = enabled.first().map(|(_, t)| t.tier).unwrap_or(5);
            let mut st = BringSt {
                tier: default_tier,
                picks: vec![],
                used_owned: vec![],
                off: g.diy_off(),
                tab,
            };
            // 按请求中实际观测到的干员名（含可选 tier 指定）从全部已启用 DIY tier 中装载自选槽位。
            let mut observed: Vec<(String, Option<i64>)> = Vec::new();
            let mut push_obs = |v: &Value| {
                let nm = text(&v["name"]);
                if nm.is_empty() || names.contains_key(nm) {
                    return;
                }
                let pt = v["tier"].as_i64().filter(|&t| aa::diy::tier_on(t));
                if !observed.iter().any(|(x, _)| x == nm) {
                    observed.push((nm.to_string(), pt));
                }
            };
            for area in ["board", "bench"] {
                for v in arr(&q[area]) {
                    push_obs(v);
                }
            }
            for v in arr(&q["shop"]) {
                if text(&v["kind"]) != "equipment" {
                    push_obs(v);
                }
            }
            let mut tier_counts: HashMap<i64, usize> = HashMap::new();
            for (obs_name, pref_tier) in observed {
                let mut picked = false;
                let mut try_order: Vec<(usize, &aa::diy::DiyTier)> = Vec::with_capacity(enabled.len());
                if let Some(pt) = pref_tier {
                    if let Some(&entry) = enabled.iter().find(|(_, t)| t.tier == pt) {
                        try_order.push(entry);
                    }
                }
                for &entry in &enabled {
                    if pref_tier != Some(entry.1.tier) {
                        try_order.push(entry);
                    }
                }
                for (ti, t) in try_order {
                    let max_slots = t.cap.min(t.slots.len());
                    let used = *tier_counts.get(&t.tier).unwrap_or(&0);
                    if used >= max_slots {
                        continue;
                    }
                    if let Some((ci, c)) = t.cands.iter().enumerate().find(|(_, c)| {
                        c.name == obs_name && (c.proto || !st.used_owned.contains(&c.char_id))
                    }) {
                        let base = t.slots[used];
                        let golden = sh.d.golden_chess(base).ok_or("invalid DIY slot")?;
                        if !c.proto {
                            st.used_owned.push(c.char_id.clone());
                        }
                        names.insert(c.name.clone(), base);
                        st.picks.push(DiyPick {
                            base,
                            golden,
                            tier: t.tier,
                            ti,
                            ci,
                            si: used,
                        });
                        tier_counts.insert(t.tier, used + 1);
                        picked = true;
                        break;
                    }
                }
                let _ = picked;
            }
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

    /// 评估铃兰主动技（御守之力）候选动作；仅返回得分严格优于 WAIT 的目标并按 score 降序排列。
    fn eval_suzuran_candidates(
        &self,
        q: &Value,
        g: &Game,
        best_econ_logit: f32,
        base_index: usize,
    ) -> Vec<Value> {
        if g.band_id.as_deref() != Some("band_gain") || !flag(&q["strategy_skill_ready"]) {
            return vec![];
        }
        let Some(head) = self.suzuran.as_ref() else {
            return vec![];
        };
        let targets: Vec<(u32, String, bool)> = g
            .board
            .v
            .iter()
            .map(|(_, p)| (p, true))
            .chain(g.hand.iter().flatten().map(|p| (p, false)))
            .filter(|(p, _)| p.kind == Kind::Chess && g.has_event(p.id, "SERVER_GAIN"))
            .filter_map(|(p, field)| {
                let id = g.d.ch(p.id).id.clone();
                if head.has_piece(&id) {
                    Some((p.uid, id, field))
                } else {
                    None
                }
            })
            .collect();
        if targets.is_empty() {
            return vec![];
        }
        let main = gain::main_bond();
        let active: Vec<&str> = g
            .bonds
            .iter()
            .enumerate()
            .filter_map(|(i, x)| {
                x.as_ref()
                    .filter(|s| s.active)
                    .map(|_| g.d.bond(i as _).id.as_str())
            })
            .collect();
        let layers: HashMap<&str, f64> = g
            .layers
            .iter()
            .map(|&(b, v)| (g.d.bond(b).id.as_str(), v))
            .collect();
        let count = |k: &str| *layers.get(k).unwrap_or(&0.0);
        let close = flag(&q["skill_close"]);
        let mut base = vec![0f32; head.width];
        if base.len() < 14 {
            return vec![];
        }
        base[..7].copy_from_slice(&[
            (g.round as f64 / 15.0) as f32,
            (!close) as u8 as f32,
            (g.shop.level as f64 / 5.0) as f32,
            (g.funds / 20.0) as f32,
            (g.lp / 20.0) as f32,
            active.contains(&main) as u8 as f32,
            (count(main) / 150.0) as f32,
        ]);
        let mut rows = vec![base; targets.len() + 1];
        rows.last_mut().unwrap()[7] = 1.0;
        for (x, (_, id, field)) in rows.iter_mut().zip(&targets) {
            let Some((golden, tier, bonds, hot)) = head.piece_features(id) else {
                return vec![];
            };
            x[8..14].copy_from_slice(&[
                *field as u8 as f32,
                golden as u8 as f32,
                (tier / 6.0) as f32,
                bonds.iter().any(|b| b == main) as u8 as f32,
                (bonds.iter().filter(|b| active.contains(&b.as_str())).count() as f64 / 3.0) as f32,
                (bonds.iter().map(|b| count(b)).sum::<f64>() / 300.0) as f32,
            ]);
            for &idx in hot {
                if idx < x.len() {
                    x[idx] = 1.0;
                }
            }
        }
        let raw = head.eval_logits(&rows);
        if raw.len() != rows.len() || raw.iter().any(|v| !v.is_finite()) {
            return vec![];
        }
        let scores = gain::eval_log_softmax(&raw);
        let wait_raw = raw[targets.len()];
        let mut better: Vec<(usize, f32)> = (0..targets.len())
            .filter(|&ti| raw[ti] > wait_raw && scores[ti].is_finite())
            .map(|ti| (ti, raw[ti]))
            .collect();
        better.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        better
            .into_iter()
            .filter_map(|(ti, score)| {
                let adj_logit = best_econ_logit + 1.0 + (score - wait_raw);
                let prob = scores[ti].exp();
                if !adj_logit.is_finite() || !prob.is_finite() {
                    return None;
                }
                Some(json!({
                    "kind": "strategy_skill",
                    "target_uid": targets[ti].0,
                    "logit": adj_logit,
                    "score": score,
                    "wait_score": wait_raw,
                    "prob": prob,
                    "index": base_index + ti,
                }))
            })
            .collect()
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
                let tab = sh.diy.ok_or("missing DIY table")?;
                let enabled = enabled_diy_tiers(tab);
                let req_tier = q["tier"]
                    .as_i64()
                    .unwrap_or_else(|| enabled.first().map(|(_, t)| t.tier).unwrap_or(5));
                if !aa::diy::tier_on(req_tier) || tab.tier_ix(req_tier).is_none() {
                    return Err(format!("DIY tier {} is disabled or unavailable", req_tier));
                }
                let st = BringSt {
                    tier: req_tier,
                    picks: vec![],
                    used_owned: vec![],
                    off: g.diy_off(),
                    tab,
                };
                g.diy_candidates(&sh.tabs, &st)
            }
            _ => return Err("unknown phase".into()),
        };
        if phase == "econ" {
            // 严格按 ops15::valid 过滤，全部非法时由下方检查明确报错，绝不静默回退放行。
            cands.retain(|c| ops15::valid(g, c));
        }
        if cands.is_empty() {
            return Err("no legal choices".into());
        }
        let score = if phase == "diy" || phase == "card" {
            None
        } else {
            let s = g.score_lineup(&sh.tabs, &sh.score, num(&q["enemies"], 0) as f64, false);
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
        let best_econ_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if phase == "econ" {
            let skill_entries =
                self.eval_suzuran_candidates(q, g, best_econ_logit, cands.len());
            ranked.extend(skill_entries);
        }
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

        let cur_pos: HashMap<u32, (Key, Dir)> = g
            .board
            .v
            .iter()
            .filter(|x| x.1.kind == Kind::Chess)
            .map(|&(k, ref p)| (p.uid, (k, p.dir.unwrap_or(Dir::Right))))
            .collect();
        let linked_uids: HashSet<u32> = g.econ_links.iter().flat_map(|&(a, b)| [a, b]).collect();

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
                    let base_existing: Plan =
                        cur_pos.iter().map(|(&u, &(k, d))| (u, k, d)).collect();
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
                        .map(|(h, pl)| self.scorer.objective(&h.0, teach::prep_positional(g, pl)))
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

        let mut current_idx: Option<usize> = None;
        if !leader && incoming.is_none() && include_current {
            let dm_set: HashSet<Key> = dm.iter().map(|t| t.0).collect();
            let mut cur_cells: HashSet<Key> = HashSet::new();
            let mut cur_plan: Plan = Vec::with_capacity(chosen.len());
            let mut cur_ok = true;
            for c in &chosen {
                if let Some(&(k, d)) = cur_pos.get(&c.uid) {
                    if dm_set.contains(&k) && cur_cells.insert(k) && g.legal(c, k.0, k.1, None) {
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
        let mut resp = json!({
            "plan": out,
            "source": source,
            "picked": best,
            "scored": if leader { 0 } else { plans.len() },
            "samples": if leader { 0 } else { 16 },
            "fallback": reply["fallback"],
            "scores": values
        });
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
            return Ok(json!({
                "econ": self.profile.resolved_econ_version(),
                "placement": self.profile.placement_version,
                "scorer": self.profile.scorer_version,
                "device": self.gen.isa_name(),
                "names": self.names.len(),
                "items": self.items.len()
            }));
        }
        if q["op"] == "catalog" {
            let mut ops: Vec<_> = self.names.keys().collect();
            if let Some(tab) = self.sh.diy {
                for (_, t) in enabled_diy_tiers(tab) {
                    ops.extend(t.cands.iter().map(|c| &c.name));
                }
            }
            let mut gear: Vec<_> = self.items.keys().collect();
            ops.sort();
            ops.dedup();
            gear.sort();
            gear.dedup();
            return Ok(json!({"operators": ops, "items": gear}));
        }
        let mut g = self.seat(q)?;
        match text(&q["op"]) {
            "rank" => self.rank(
                q,
                &mut g,
                if flag(&q["promo"]) { "offer" } else { "econ" },
            ),
            "layout" => self.layout(q, &mut g),
            "card" => self.rank(q, &mut g, "card"),
            "diy" => self.rank(q, &mut g, "diy"),
            "tiles" => Ok(json!({
                "tiles": g.deploy_map_now()
                    .iter()
                    .map(|((r, c), m)| json!([c - 3, 12 - r, !m]))
                    .collect::<Vec<_>>()
            })),
            _ => Err("unknown request".into()),
        }
    }
}

fn configure_runtime_env(profile: &RunnerProfile) {
    let tables = profile
        .tables_file
        .as_deref()
        .filter(|p| Path::new(p).is_file())
        .or_else(|| Path::new("runner_data/tables.json").is_file().then_some("runner_data/tables.json"))
        .unwrap_or("tables_v3_1_1.json");
    let loadout = profile
        .loadout_file
        .as_deref()
        .filter(|p| Path::new(p).is_file())
        .or_else(|| Path::new("runner_data/loadout.json").is_file().then_some("runner_data/loadout.json"));
    let default_vic_diy = if profile.main_bond == "victoriaShip"
        && Path::new("runner_data/victoria/diy.json").is_file()
    {
        Some("runner_data/victoria/diy.json")
    } else {
        None
    };
    let diy = profile
        .diy_file
        .as_deref()
        .filter(|p| Path::new(p).is_file())
        .or(default_vic_diy)
        .or_else(|| Path::new("runner_data/diy.json").is_file().then_some("runner_data/diy.json"))
        .unwrap_or("diy_v3_1_1.json");

    // 根据自选表自身的 pool 字段自动切换 ECON_DIY_POOL，避免池名不匹配触发 panic。
    let diy_pool = std::fs::read_to_string(diy)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.get("pool").and_then(|p| p.as_str()).map(str::to_owned));

    for (k, v) in [
        ("ECON_VERSION", "act3autochess@V3_1_1"),
        ("SH_DATA_DIR", "data"),
        ("SH_TABLES", tables),
        ("SH_DIY", diy),
        ("ECON_DIY", "1"),
        ("SH_MAP_FEAT", "1"),
        ("SH_EQUIP_BAN", "chess_item_5_06:chess_"),
        ("SH_DEV_FIXES", "v042"),
        ("SH_COCOON_FIX", "timed"),
        ("SH_ITEM_ROW", "1"),
        ("SH_NO_AUTOSELL", "1"),
        ("ECON_NO_ITEM_SELL", "1"),
        ("ECON_ITEM_DESTROY", "0"),
        ("ECON_MORPHFEAT", "1"),
        ("ECON_OFFER_WAIT", "1"),
        ("ECON_OFFER_FEAT", "1"),
        ("ECON_MERGE_FEAT", "1"),
        ("OPS15_MAIN", profile.main_bond.as_str()),
    ] {
        std::env::set_var(k, v);
    }
    if let Some(lo) = loadout {
        std::env::set_var("SH_LOADOUT", lo);
    }
    if diy_pool.as_deref() == Some("all") {
        std::env::set_var("ECON_DIY_POOL", "all");
        std::env::set_var("ECON_DIY_TIERS", "5,6");
    } else {
        std::env::set_var("ECON_DIY_TIERS", "5");
    }
}

fn main() -> Result<()> {
    // 强制切到自身目录并清空所有外部 SH_/ECON_/OPS15_ 变量，防止污染推理。
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let runner_dir = exe.parent().ok_or("no runner directory")?;
    std::env::set_current_dir(runner_dir).map_err(|e| e.to_string())?;
    let base_dir_canon = std::fs::canonicalize(runner_dir).map_err(|e| e.to_string())?;
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("SH_") || key.starts_with("ECON_") || key.starts_with("OPS15_") {
            std::env::remove_var(name);
        }
    }
    let profile = load_profile(&base_dir_canon)?;
    configure_runtime_env(&profile);
    let engine = Engine::new(profile)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let line = row.map_err(|x| x.to_string())?;
        let result = serde_json::from_str(&line)
            .map_err(|e| e.to_string())
            .and_then(|v| engine.request(&v));
        let value = match result {
            Ok(v) => json!({"api": 1, "result": v}),
            Err(why) => json!({"api": 1, "error": why}),
        };
        writeln!(out, "{}", value)
            .and_then(|_| out.flush())
            .map_err(|x| x.to_string())?;
    }
    Ok(())
}
