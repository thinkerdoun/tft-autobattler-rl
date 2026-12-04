"use strict";
// TFT-RL 리플레이 뷰어. 리플레이(window.REPLAY, scripts/record_game.py 출력)를 "장면(frame)" 목록으로 바꿔 재생한다.
// 장면은 관전 대상 기준으로 만든다: 라운드 시작 → 준비 단계(증강·수입·상점·구매·결정·레벨업·리롤·조합) → 회전초밥
// → 전투(대진·파워·승률 → 결과) → 로비 전체 결과 → 탈락 → (마지막) 최종 순위.
// 화면의 수치는 모두 기록된 값이다(연출용 계산 없음). 별 = 사본 수 규칙(3장 2성, 9장 3성, 4·5코 최대 2성)만 다시 계산한다.
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const DUR = { round: 800, income: 700, augOffer: 1300, augPick: 1500, shop: 1000, roll: 380, decision: 1300,
    levelup: 800, craft: 900, rolled: 600, carousel: 1300, cpick: 260, cpickMe: 1000, match: 2000, result: 1700,
    lobby: 2200, elim: 1900, end: Infinity };
  const KIND = { pve: "PvE", pvp: "PvP", carousel: "회전초밥" };
  const SUB = { round: "라운드 시작", income: "준비 단계 · 수입", augOffer: "증강 선택", augPick: "증강 선택",
    shop: "준비 단계 · 상점", roll: "준비 단계 · 리롤", decision: "준비 단계 · 결정", levelup: "준비 단계 · 레벨업",
    craft: "준비 단계 · 아이템 조합", rolled: "준비 단계 · 리롤 완료", carousel: "회전초밥", cpick: "회전초밥",
    match: "전투 단계", result: "전투 결과", lobby: "라운드 결과", elim: "탈락", end: "게임 종료" };
  const ITEM_ABBR = ["AD딜", "AP딜", "하이", "AD브", "AP브", "탱"];
  const params = new URLSearchParams(location.search);

  let R = null; // 리플레이
  let frames = [], roundStart = [], gfeed = [];
  let cur = 0, pid = 0, speed = 1, playing = false, timer = null, prevGold = null, prevShopFrame = -1;

  // ------------------------------------------------------------------ 도움 함수
  const unit = (u) => R.meta.units[u];
  const pname = (p) => R.meta.players[p];
  const augName = (id) => R.meta.augments[id].name;
  const tierName = (t) => R.meta.tiers[t];
  const sr = (r) => `${r.stage}-${r.round}`;
  function starOf(n, cost) {
    if (n <= 0) return 0;
    return Math.min(n >= 9 ? 3 : n >= 3 ? 2 : 1, R.meta.max_star[cost]);
  }
  const decisionText = (e) => `${e.lu ? "레벨업" : "레벨 유지"} / ${R.meta.rolls[e.roll]} / ${R.meta.lines[e.line]} / ${e.loss ? "연패 운영" : "연패 아님"}`;
  const streakHtml = (s) => (s > 0 ? `<span class="win">${s}연승</span>` : s < 0 ? `<span class="lose">${-s}연패</span>` : "");
  const fmt = (x) => (Math.round(x * 10) / 10).toFixed(1);
  const pct = (x) => `${Math.round(x * 100)}%`;

  function unitCard(u, star, items, extraCls = "", count = 0) {
    const d = unit(u);
    const its = items ? `<div class="its">${items.map((i) => `<span class="it i${i}" title="${esc(R.meta.items[i])}">${ITEM_ABBR[i]}</span>`).join("")}</div>` : "";
    return `<div class="unit cost${d.cost} r${d.role} ${extraCls}" title="${esc(d.name)}"><div class="shape"></div>`
      + `<div class="stars">${"★".repeat(star)}</div><div class="nm">${esc(d.name)}</div>`
      + `${count ? `<span class="cnt">${count}장</span>` : ""}${its}</div>`;
  }
  const compChip = (c, cls = "") => `<span class="chip c${c} ${cls}">${esc(R.meta.components[c])}</span>`;
  const itemChip = (i, cls = "") => `<span class="chip ${cls}">${esc(R.meta.items[i])}</span>`;
  const boardHtml = (board, line) => board.map(([u, s, its]) => unitCard(u, s, its, R.meta.line_targets[line].includes(u) ? "target" : "")).join("");

  // ------------------------------------------------------------------ 장면 만들기
  function liveFrom(s) {
    return { hp: s.hp, gold: s.gold, level: s.level, xp: s.xp, streak: s.streak, line: s.line, loss: s.loss,
      alive: s.alive, free: s.free, copies: Object.fromEntries(s.copies), augs: s.augs.map((a) => a.slice()),
      comps: s.comps.slice(), items: s.items.slice(), shop: null, shopKind: null, bought: [], rolls: 0,
      decision: null, newUnits: [], newComps: 0, newItems: 0 };
  }
  const standFrom = (snaps) => snaps.map((s) => ({ pid: s.pid, hp: s.hp, level: s.level, streak: s.streak,
    line: s.line, loss: s.loss, alive: s.alive }));
  const fxOf = (e, p) => (e.fx || []).filter((x) => x[0] === p).reduce((a, x) => [a[0] + x[1], a[1] + x[2]], [0, 0]);

  function buildFrames() {
    frames = []; roundStart = []; gfeed = [];
    const rounds = R.rounds;
    for (let ri = 0; ri < rounds.length; ri++) {
      const r = rounds[ri];
      const next = ri + 1 < rounds.length ? rounds[ri + 1].start : R.result.final;
      const me0 = r.start[pid];
      let L = liveFrom(me0);
      let snap = me0;
      let stand = standFrom(r.start);
      const log = [];
      const title = `${sr(r)} · ${KIND[r.kind]}`;
      const push = (kind, ov = null, sub = null) => {
        frames.push({ ri, kind, title, sub: sub || SUB[kind], live: JSON.parse(JSON.stringify(L)), snap,
          stand: stand.map((x) => ({ ...x })), log: log.slice(-4), feedN: gfeed.length, ov, dur: DUR[kind] });
        L.newUnits = []; L.newComps = 0; L.newItems = 0;
      };
      roundStart.push(frames.length);
      gfeed.push({ hd: true, text: `── ${title} ──` });
      for (const e of r.events) {
        if (e.t === "augment") gfeed.push({ text: `${pname(e.p)}: 증강 ${augName(e.a)} (${tierName(e.tier)})`, hl: e.p === pid });
      }
      push("round", null, me0.alive ? "라운드 시작" : `관전 대상 탈락 (${R.result.placements[pid]}위)`);

      const k = r.combat_at == null ? r.events.length : r.combat_at;
      const prep = r.events.slice(0, k), fight = r.events.slice(k);
      // ---- 준비 단계 (관전 대상의 이벤트)
      for (let i = 0; i < prep.length && me0.alive; i++) {
        const e = prep[i];
        if (e.p !== pid || e.t === "carousel") continue;
        if (e.t === "income") {
          L.gold = e.g;
          log.push(`수입 +${fxOf(e, pid)[0]} (기본 ${e.base} · 이자 ${e.int} · 연속 ${e.streak}${e.aug ? ` · 증강 ${e.aug}` : ""})`);
          push("income");
        } else if (e.t === "xp") {
          L.level = e.lv; L.xp = e.xp;
          const last = frames[frames.length - 1];
          if (last.kind === "income" && last.ri === ri) { last.live.level = e.lv; last.live.xp = e.xp; }
        } else if (e.t === "augment") {
          push("augOffer", { type: "augment", offers: e.offers, tier: e.tier, pick: null });
          L.gold = e.g; L.level = e.lv; L.xp = e.xp; L.free = e.free;
          L.comps.push(...e.new_comps); L.items.push(...e.new_items);
          L.newComps = e.new_comps.length; L.newItems = e.new_items.length;
          L.augs.push([e.a, e.tier]);
          log.push(`증강 선택: ${augName(e.a)} (${tierName(e.tier)})`);
          push("augPick", { type: "augment", offers: e.offers, tier: e.tier, pick: e.a });
        } else if (e.t === "shop") {
          L.shop = e.slots; L.shopKind = e.k; L.bought = []; L.gold = e.g;
          if (e.k === "free") L.free -= 1;
          if (e.k !== "shop") L.rolls += 1;
          const buys = [];
          while (i + 1 < prep.length && prep[i + 1].p === pid && ["buy", "sell", "extra"].includes(prep[i + 1].t)) {
            const b = prep[++i];
            if (b.t === "buy") {
              L.copies[b.u] = (L.copies[b.u] || 0) + 1; L.gold = b.g;
              const idx = e.slots.findIndex((u, j) => u === b.u && !L.bought.includes(j));
              if (idx >= 0) L.bought.push(idx);
              L.newUnits.push(b.u); buys.push(`구매 ${unit(b.u).name}`);
            } else if (b.t === "extra") {
              L.copies[b.u] = (L.copies[b.u] || 0) + b.n; L.newUnits.push(b.u);
              buys.push(`리롤 도우미 +${b.n} ${unit(b.u).name}`);
            } else {
              delete L.copies[b.u]; L.gold = b.g; buys.push(`판매 ${unit(b.u).name} ${b.n}장 +${fxOf(b, pid)[0]}`);
            }
          }
          const head = e.k === "shop" ? "상점" : e.k === "free" ? `무료 리롤 #${L.rolls}` : `리롤 #${L.rolls} (−2)`;
          log.push(`${head}: ${buys.length ? buys.join(", ") : "구매 없음"}`);
          push(e.k === "shop" ? "shop" : "roll");
        } else if (e.t === "decision") {
          L.decision = decisionText(e); L.line = e.line; L.loss = e.loss;
          log.push(`결정: ${L.decision}`);
          push("decision");
        } else if (e.t === "levelup") {
          log.push(`레벨업 → Lv ${e.lv} (${fxOf(e, pid)[0]}골드)`);
          L.gold = e.g; L.level = e.lv; L.xp = e.xp;
          push("levelup");
        } else if (e.t === "craft") {
          for (const c of e.from) L.comps.splice(L.comps.indexOf(c), 1);
          L.items.push(e.item); L.newItems = 1;
          log.push(`조합: ${e.from.map((c) => R.meta.components[c]).join(" + ")} → ${R.meta.items[e.item]}`);
          push("craft");
        } else if (e.t === "rolled") {
          log.push(`리롤 ${e.n}회 완료`);
          push("rolled");
        }
      }
      // 다른 플레이어의 큰 리롤·레벨업은 로비 소식으로
      for (const e of prep) {
        if (e.t === "rolled" && e.n >= 5) gfeed.push({ text: `${pname(e.p)}: 리롤 ${e.n}회`, hl: e.p === pid });
        if (e.t === "levelup") gfeed.push({ text: `${pname(e.p)}: 레벨업 → Lv ${e.lv}`, hl: e.p === pid });
      }
      // ---- 회전초밥 (전원, 체력 낮은 순)
      const picks = prep.filter((e) => e.t === "carousel");
      if (picks.length) {
        const ring = picks[0].left.slice(), taken = [], order = [];
        const ov = () => ({ type: "carousel", ring, taken: taken.slice(), order: order.slice() });
        push("carousel", ov());
        for (const e of picks) {
          if (e.pick != null) {
            const j = ring.findIndex((c, idx) => c === e.pick && !taken.includes(idx));
            taken.push(j);
          }
          order.push([e.p, e.pick]);
          if (e.p === pid && e.pick != null) {
            L.comps.push(e.pick); L.newComps = 1;
            log.push(`회전초밥: ${R.meta.components[e.pick]}`);
          }
          push(e.p === pid ? "cpickMe" : "cpick", ov(), "회전초밥");
          frames[frames.length - 1].dur = e.p === pid ? DUR.cpickMe : DUR.cpick;
        }
        gfeed.push({ text: `회전초밥 순서: ${picks.map((e) => pname(e.p)).join(" → ")}` });
      }
      // ---- 전투
      if (r.combat) {
        snap = r.combat[pid];
        stand = standFrom(r.combat);
        L.level = snap.level; L.xp = snap.xp; L.gold = snap.gold;
        const mine = fight.find((e) => (e.t === "pvp" && (e.a === pid || (e.b === pid && !e.ghost))) || (e.t === "pve" && e.p === pid));
        if (mine && me0.alive) {
          push("match", { type: mine.t, e: mine, done: false });
          if (mine.t === "pvp") {
            stand[mine.a].hp = mine.hp[0];
            if (!mine.ghost) stand[mine.b].hp = mine.hp[1];
            const [dg, dh] = fxOf(mine, pid);
            L.hp += dh; L.gold += dg;
            const opp = mine.a === pid ? mine.b : mine.a;
            log.push(`전투 vs ${pname(opp)}${mine.ghost ? " (고스트)" : ""}: ${mine.win === pid ? "승리" : `패배 −${mine.dmg}`}`);
          } else {
            L.comps.push(...mine.drops); L.newComps = mine.drops.length;
            log.push(`몬스터전: ${mine.won ? "승리" : "패배"}${mine.drops.length ? ` · 재료 ${mine.drops.length}개` : ""}`);
          }
          push("result", { type: mine.t, e: mine, done: true });
        }
        for (const e of fight) {
          if (e.t === "pvp") {
            const loser = e.win === e.a ? e.b : e.a;
            gfeed.push({ text: `${pname(e.a)} ${fmt(e.pa)} vs ${pname(e.b)}${e.ghost ? "(고스트)" : ""} ${fmt(e.pb)} → ${pname(e.win)} 승${e.ghost && loser === e.b ? "" : `, ${pname(loser)} −${e.dmg}`}`,
              hl: e.a === pid || e.b === pid });
          } else if (e.t === "pve") {
            if (e.p === pid) gfeed.push({ text: `${pname(e.p)} 몬스터전 ${e.won ? "승" : "패"}`, hl: true });
          }
        }
        L = liveFrom(next[pid]);
        L.decision = frames[frames.length - 1].live.decision;
        stand = standFrom(next);
        push("lobby", { type: "lobby", events: fight.filter((e) => e.t === "pvp" || e.t === "pve") });
      }
      for (const e of fight.concat(prep)) {
        if (e.t !== "eliminate") continue;
        e.pids.forEach((p, j) => gfeed.push({ text: `${pname(p)} 탈락 (${e.place[j]}위)`, hl: p === pid }));
        push("elim", { type: "elim", e });
      }
    }
    const final = R.result.final;
    gfeed.push({ hd: true, text: "── 게임 종료 ──" });
    frames.push({ ri: rounds.length - 1, kind: "end", title: "게임 종료", sub: SUB.end, live: liveFrom(final[pid]),
      snap: final[pid], stand: standFrom(final), log: [], feedN: gfeed.length, ov: { type: "end" }, dur: DUR.end });
  }

  // ------------------------------------------------------------------ 그리기
  function renderMe(f) {
    const L = f.live;
    $("meName").textContent = pname(pid);
    const g = $("meGold");
    g.textContent = L.gold;
    if (prevGold !== null && prevGold !== L.gold) { g.classList.add("bump"); setTimeout(() => g.classList.remove("bump"), 200); }
    prevGold = L.gold;
    $("meLevel").textContent = L.level;
    const need = R.meta.level_xp[L.level];
    $("meXp").style.width = need ? `${Math.min(100, (100 * L.xp) / need)}%` : "100%";
    $("meXpText").textContent = need ? `XP ${L.xp}/${need}` : "MAX";
    $("meHp").textContent = Math.max(0, L.hp);
    $("meStreak").innerHTML = streakHtml(L.streak) + (L.loss ? ' <span class="lose">· 연패 운영</span>' : "");
    $("meFree").textContent = L.free > 0 ? `무료 리롤 ${L.free}` : "";
    $("meAugs").innerHTML = L.augs.map(([a, t]) => `<span class="aug t${t}" title="${tierName(t)}">${esc(augName(a))}</span>`).join("")
      || '<span class="ov-sub">증강 없음</span>';
    $("meDecision").textContent = L.decision ? `결정: ${L.decision}` : (L.alive ? "결정 대기" : "탈락");
  }

  function renderShop(f, i) {
    const L = f.live, shop = $("shop");
    if (!L.shop) {
      shop.innerHTML = Array.from({ length: 5 }, () => '<div class="slot empty">—</div>').join("");
      $("shopInfo").textContent = "";
      return;
    }
    shop.innerHTML = L.shop.map((u, j) => (u < 0
      ? '<div class="slot empty">빈 칸</div>'
      : `<div class="slot ${L.bought.includes(j) ? "bought" : ""}">${unitCard(u, 0, null)}<span>${unit(u).cost}골드</span></div>`)).join("");
    $("shopInfo").textContent = `${L.shopKind === "shop" ? "라운드 상점" : L.shopKind === "free" ? "무료 리롤" : "리롤"} · 이번 라운드 리롤 ${L.rolls}회`;
    if ((f.kind === "roll" || f.kind === "shop") && prevShopFrame !== i) {
      shop.classList.remove("rolling"); void shop.offsetWidth; shop.classList.add("rolling");
    }
    prevShopFrame = i;
  }

  function renderBoard(f) {
    const s = f.snap;
    $("board").innerHTML = s.board.length ? boardHtml(s.board, s.line) : '<span class="ov-sub">보드 없음</span>';
    $("boardInfo").textContent = `${s.board.length}/${s.level}칸 · 보드 파워 ${fmt(s.bp)} · ${R.meta.lines[s.line]}${s.loss ? " · 연패 운영(파워 ×0.5)" : ""}`;
    const L = f.live;
    const tg = R.meta.line_targets[L.line];
    const owned = Object.entries(L.copies).map(([u, n]) => [Number(u), n])
      .sort((a, b) => (tg.includes(b[0]) - tg.includes(a[0])) || (unit(b[0]).cost - unit(a[0]).cost) || (a[0] - b[0]));
    $("bench").innerHTML = owned.length ? owned.map(([u, n]) => unitCard(u, starOf(n, unit(u).cost), null,
      `${tg.includes(u) ? "target" : ""} ${L.newUnits.includes(u) ? "new" : ""}`, n)).join("") : '<span class="ov-sub">보유 기물 없음</span>';
    const nc = L.comps.length, ni = L.items.length;
    $("comps").innerHTML = L.comps.map((c, j) => compChip(c, j >= nc - L.newComps ? "new" : "")).join("") || '<span class="ov-sub">재료 없음</span>';
    $("items").innerHTML = L.items.map((it, j) => itemChip(it, j >= ni - L.newItems ? "new" : "")).join("");
  }

  let standRows = [];
  function initStandings() {
    const box = $("standings");
    box.innerHTML = "";
    standRows = R.meta.players.map((name, p) => {
      const row = document.createElement("div");
      row.className = "srow";
      row.addEventListener("click", () => setPid(p));
      box.appendChild(row);
      return row;
    });
  }
  function renderStand(f) {
    const place = R.result.placements;
    const ord = f.stand.slice().sort((a, b) => (b.alive - a.alive) || (a.alive ? (b.hp - a.hp) || (a.pid - b.pid) : place[a.pid] - place[b.pid]));
    ord.forEach((s, idx) => {
      const row = standRows[s.pid];
      row.style.top = `${idx * 58}px`;
      row.className = `srow ${s.pid === pid ? "sel" : ""} ${s.alive ? "" : "dead"}`;
      const hp = Math.max(0, s.hp);
      row.innerHTML = `<div class="top"><span class="nm"><span class="rk">${s.alive ? idx + 1 : place[s.pid] + "위"}</span>${esc(pname(s.pid))}</span><b>${hp}</b></div>`
        + `<div class="hpbar ${hp <= 30 ? "low" : ""}"><span style="width:${hp}%"></span></div>`
        + `<div class="meta"><span>Lv ${s.level}</span><span>${R.meta.lines[s.line]}</span>${streakHtml(s.streak)}${s.loss ? '<span class="lose">연패 운영</span>' : ""}${s.alive ? "" : "<span>탈락</span>"}</div>`;
    });
  }

  function renderFeed(f) {
    const items = gfeed.slice(Math.max(0, f.feedN - 80), f.feedN);  // 시간 순, 최신이 아래
    const box = $("feed");
    box.innerHTML = items.map((x) => `<div class="${x.hd ? "hd" : `fr ${x.hl ? "hl" : ""}`}">${esc(x.text)}</div>`).join("");
    box.scrollTop = box.scrollHeight;
  }

  function sideHtml(p, board, line, power, label, cls = "") {
    return `<div class="side ${cls}"><div class="who"><span>${esc(label || pname(p))}</span><span>${fmt(power)}</span></div>`
      + `<div class="pbar"><span data-w="${power}"></span></div><div class="board">${board.length ? boardHtml(board, line) : '<span class="ov-sub">보드 없음</span>'}</div></div>`;
  }

  function renderOverlay(f) {
    const ov = $("overlay"), o = f.ov;
    if (!o) { ov.classList.add("hidden"); ov.innerHTML = ""; return; }
    ov.classList.remove("hidden");
    const r = R.rounds[f.ri];
    let html = "";
    if (o.type === "augment") {
      html = `<div class="ov-title">증강 선택 · ${tierName(o.tier)}</div><div class="offers">${o.offers.map((a) => {
        const st = o.pick == null ? "" : a === o.pick ? "pick" : "nopick";
        return `<div class="offer t${o.tier} ${st}">${esc(augName(a))}<small>${esc(R.meta.augments[a].tags.join(" · "))}</small></div>`;
      }).join("")}</div><div class="ov-sub">${o.pick == null ? "고르는 중…" : `선택: ${esc(augName(o.pick))}`}</div>`;
    } else if (o.type === "carousel") {
      const last = o.order[o.order.length - 1];
      html = `<div class="ov-title">회전초밥</div><div class="ring">${o.ring.map((c, j) => {
        const k = o.taken.indexOf(j);
        return compChip(c, `${k >= 0 ? "taken" : ""} ${k >= 0 && o.order.filter((x) => x[1] != null)[k][0] === pid ? "mine" : ""}`);
      }).join("")}</div><div class="order">체력 낮은 순서로 고름: ${o.order.map(([p, c]) => `${p === pid ? "<b>" : ""}${esc(pname(p))}(${c == null ? "없음" : esc(R.meta.components[c])})${p === pid ? "</b>" : ""}`).join(" → ") || "—"}</div>`
        + (last ? `<div class="ov-sub">${esc(pname(last[0]))} → ${last[1] == null ? "남은 재료 없음" : esc(R.meta.components[last[1]])}</div>` : "");
    } else if (o.type === "pvp") {
      const e = o.e, meA = e.a === pid;
      const opp = meA ? e.b : e.a;
      const myP = meA ? e.pa : e.pb, opP = meA ? e.pb : e.pa, myProb = meA ? e.prob : 1 - e.prob;
      const won = e.win === pid;
      const oppLabel = `${pname(opp)}${e.ghost ? " (고스트)" : ""}`;
      const sl = o.done ? (won ? "won" : "lost") : "", sr_ = o.done ? (won ? "lost" : "won") : "";
      html = `<div class="ov-title">전투 · ${sr(r)}</div><div class="vs">`
        + sideHtml(pid, r.combat[pid].board, r.combat[pid].line, myP, null, sl)
        + `<div class="vsmid">VS</div>`
        + sideHtml(opp, r.combat[opp].board, r.combat[opp].line, opP, oppLabel, sr_) + `</div>`
        + `<div class="gauge"><div class="track"><div class="l" data-w="${myProb}"></div><div class="r"></div></div>`
        + `<div class="lbl"><span>승률 ${pct(myProb)}</span><span>${pct(1 - myProb)}</span></div></div>`
        + `<div class="ov-sub">보드 파워(상대 CC·약화 반영) · 승률 = 파워^k 비율</div>`
        + `<div class="result">${o.done ? (won ? '<span class="win">승리!</span>' : `<span class="lose">패배</span> <span class="dmg">−${e.dmg} HP</span>`) : ""}</div>`;
    } else if (o.type === "pve") {
      const e = o.e;
      html = `<div class="ov-title">몬스터전 · ${sr(r)}</div><div class="vs">`
        + sideHtml(pid, r.combat[pid].board, r.combat[pid].line, e.pw, null, o.done ? (e.won ? "won" : "lost") : "")
        + `<div class="vsmid">VS</div><div class="side ${o.done ? (e.won ? "lost" : "won") : ""}"><div class="who"><span>몬스터</span><span>${fmt(e.mon)}</span></div>`
        + `<div class="pbar"><span data-w="${e.mon}"></span></div><div class="board"><div class="monster"></div></div></div></div>`
        + `<div class="gauge"><div class="track"><div class="l" data-w="${e.prob}"></div><div class="r"></div></div>`
        + `<div class="lbl"><span>승률 ${pct(e.prob)}</span><span>${pct(1 - e.prob)}</span></div></div>`
        + `<div class="result">${o.done ? `${e.won ? '<span class="win">승리</span>' : '<span class="lose">패배</span>'} · 재료 ${e.drops.map((c) => compChip(c, "new")).join(" ") || "없음"}` : ""}</div>`;
    } else if (o.type === "lobby") {
      const rows = o.events.map((e) => {
        if (e.t === "pvp") {
          const loser = e.win === e.a ? e.b : e.a;
          const dmg = e.ghost && loser === e.b ? "(고스트 패배: 피해 없음)" : `${esc(pname(loser))} −${e.dmg}`;
          return `<tr class="${e.a === pid || e.b === pid ? "me" : ""}"><td>${esc(pname(e.a))} <small>${fmt(e.pa)}</small></td><td>vs</td>`
            + `<td>${esc(pname(e.b))}${e.ghost ? " (고스트)" : ""} <small>${fmt(e.pb)}</small></td><td>${esc(pname(e.win))} 승</td><td>${dmg}</td></tr>`;
        }
        return `<tr class="${e.p === pid ? "me" : ""}"><td>${esc(pname(e.p))} <small>${fmt(e.pw)}</small></td><td>vs</td><td>몬스터 <small>${fmt(e.mon)}</small></td>`
          + `<td>${e.won ? "승" : "패"}</td><td>재료 ${e.drops.length}개</td></tr>`;
      }).join("");
      html = `<div class="ov-title">라운드 결과 · ${sr(r)}</div><table class="res"><tr><th>A</th><th></th><th>B</th><th>결과</th><th>피해</th></tr>${rows}</table>`;
    } else if (o.type === "elim") {
      html = `<div class="banner">${o.e.pids.map((p, j) => `${esc(pname(p))} 탈락 · ${o.e.place[j]}위`).join("<br>")}</div>`;
    } else if (o.type === "end") {
      const place = R.result.placements, fin = R.result.final;
      const ord = place.map((pl, p) => [pl, p]).sort((a, b) => a[0] - b[0]);
      html = `<div class="banner win">최종 순위</div><table class="res"><tr><th>순위</th><th>플레이어</th><th>라인</th><th>레벨</th><th>증강</th></tr>`
        + ord.map(([pl, p]) => `<tr class="${p === pid ? "me" : ""}"><td>${pl}</td><td>${esc(pname(p))}</td><td>${R.meta.lines[fin[p].line]}</td>`
          + `<td>${fin[p].level}</td><td>${fin[p].augs.map(([a, t]) => `<span class="aug t${t}">${esc(augName(a))}</span>`).join(" ")}</td></tr>`).join("")
        + `</table><div class="ov-sub">${esc(R.meta.policy)} · 시드 ${R.meta.seed} · 로비 ${esc(R.meta.lobby)}</div>`;
    }
    ov.innerHTML = html;
    // 막대·게이지: 0에서 기록값으로 (CSS transition)
    const bars = [...ov.querySelectorAll(".pbar > span")];
    const maxP = Math.max(1e-9, ...bars.map((b) => Number(b.dataset.w)));
    const gauge = ov.querySelector(".gauge .l");
    if (o.done) {
      bars.forEach((b) => { b.style.transition = "none"; b.style.width = `${(100 * b.dataset.w) / maxP}%`; });
      if (gauge) { gauge.style.transition = "none"; gauge.style.width = `${100 * gauge.dataset.w}%`; }
    } else {
      requestAnimationFrame(() => requestAnimationFrame(() => {
        bars.forEach((b) => { b.style.width = `${(100 * b.dataset.w) / maxP}%`; });
        if (gauge) gauge.style.width = `${100 * gauge.dataset.w}%`;
      }));
    }
  }

  function render(i) {
    const f = frames[i];
    const r = R.rounds[f.ri];
    $("phaseBanner").innerHTML = `<span>${esc(f.title)}</span><small>${esc(f.sub || "")}</small>`;
    $("roundLabel").textContent = f.kind === "end" ? "게임 종료" : `${sr(r)} ${KIND[r.kind]} (${f.ri + 1}/${R.rounds.length})`;
    $("roundSlider").value = f.ri;
    renderMe(f);
    renderShop(f, i);
    renderBoard(f);
    renderStand(f);
    renderFeed(f);
    $("log").innerHTML = f.log.map((x) => `<div>${esc(x)}</div>`).join("");
    renderOverlay(f);
    $("status").textContent = `장면 ${i + 1}/${frames.length} · ${R.meta.title || ""} · 정책 ${R.meta.policy} · 시드 ${R.meta.seed}`;
    document.body.dataset.state = f.kind === "end" ? "ended" : playing ? "playing" : "paused";
  }

  // ------------------------------------------------------------------ 재생
  function show(i) {
    cur = Math.max(0, Math.min(frames.length - 1, i));
    render(cur);
  }
  function schedule() {
    clearTimeout(timer);
    if (!playing) return;
    if (cur >= frames.length - 1) { setPlaying(false); render(cur); return; }
    timer = setTimeout(() => { show(cur + 1); schedule(); }, frames[cur].dur / speed);
  }
  function setPlaying(on) {
    playing = on;
    $("btnPlay").textContent = on ? "⏸" : "▶";
    if (on && cur >= frames.length - 1) show(0);
    schedule();
  }
  const roundOf = (i) => frames[i].ri;
  function jumpRound(ri) {
    ri = Math.max(0, Math.min(R.rounds.length - 1, ri));
    show(roundStart[ri]);
    schedule();
  }
  function setPid(p) {
    if (!R) return;
    const ri = frames.length ? roundOf(cur) : 0;
    const atEnd = frames.length && frames[cur].kind === "end";
    pid = p;
    $("pidSelect").value = String(p);
    prevGold = null;
    buildFrames();
    show(atEnd ? frames.length - 1 : roundStart[ri]);
    schedule();
  }

  function setReplay(rep) {
    R = rep;
    const sel = $("pidSelect");
    sel.innerHTML = R.meta.players.map((n, p) => `<option value="${p}">${esc(n)} (${R.result.placements[p]}위)</option>`).join("");
    $("roundSlider").max = String(R.rounds.length - 1);
    initStandings();
    pid = Math.min(7, Math.max(0, Number(params.get("pid") || 0)));
    sel.value = String(pid);
    buildFrames();
    prevGold = null;
    const ri = params.has("round") ? Number(params.get("round")) : 0;
    const r0 = roundStart[Math.min(ri, R.rounds.length - 1)];
    const byKind = params.has("kind") ? frames.findIndex((f, j) => j >= r0 && f.kind === params.get("kind")) : -1;
    show(byKind >= 0 ? byKind : r0 + Number(params.get("frame") || 0));
    if (params.get("end")) show(frames.length - 1);
    setPlaying(params.get("autoplay") === "1");
  }

  function loadScript(file) {
    setPlaying(false);
    delete window.REPLAY;
    const s = document.createElement("script");
    s.src = `replays/${file}`;
    s.onload = () => { s.remove(); if (window.REPLAY) setReplay(window.REPLAY); else $("status").textContent = `${file}: REPLAY 없음`; };
    s.onerror = () => { $("status").textContent = `${file}을(를) 읽지 못했습니다`; };
    document.head.appendChild(s);
  }

  function parseText(text) {
    const t = text.trim().replace(/^window\.REPLAY\s*=\s*/, "").replace(/;\s*$/, "");
    return JSON.parse(t);
  }

  // ------------------------------------------------------------------ 자체 점검 (?selftest=1): 8명 관전 × 전 장면 그리기
  function selftest() {
    const out = [];
    let n = 0;
    try {
      for (let p = 0; p < 8; p++) {
        pid = p; buildFrames();
        for (let i = 0; i < frames.length; i++) { render(i); n++; }
      }
      out.push(`SELFTEST OK frames=${n}`);
    } catch (err) {
      out.push(`SELFTEST FAIL ${err && err.stack ? err.stack : err}`);
    }
    pid = 0; buildFrames(); show(0);
    const pre = document.createElement("pre");
    pre.id = "selftest"; pre.textContent = out.join("\n");
    document.body.appendChild(pre);
  }

  // ------------------------------------------------------------------ UI 연결
  function init() {
    window.addEventListener("error", (ev) => {
      const pre = document.getElementById("errors") || Object.assign(document.body.appendChild(document.createElement("pre")), { id: "errors" });
      pre.textContent += `ERROR ${ev.message} @${ev.lineno}\n`;
    });
    const idx = window.REPLAY_INDEX || [];
    const sel = $("replaySelect");
    sel.innerHTML = idx.map((e) => `<option value="${esc(e.file)}" title="${esc(e.desc)}">${esc(e.title)}</option>`).join("")
      || "<option>replays/index.js 없음</option>";
    sel.addEventListener("change", () => loadScript(sel.value));
    $("fileInput").addEventListener("change", (ev) => {
      const file = ev.target.files[0];
      if (!file) return;
      file.text().then((t) => { setPlaying(false); setReplay(parseText(t)); })
        .catch((err) => { $("status").textContent = `파일 오류: ${err}`; });
    });
    $("btnPlay").addEventListener("click", () => R && setPlaying(!playing));
    $("btnNext").addEventListener("click", () => { if (R) { show(cur + 1); schedule(); } });
    $("btnPrev").addEventListener("click", () => { if (R) { show(cur - 1); schedule(); } });
    $("btnNextRound").addEventListener("click", () => R && jumpRound(roundOf(cur) + 1));
    $("btnPrevRound").addEventListener("click", () => {
      if (!R) return;
      const ri = roundOf(cur);
      jumpRound(cur > roundStart[ri] ? ri : ri - 1);
    });
    $("roundSlider").addEventListener("input", (ev) => R && jumpRound(Number(ev.target.value)));
    const sp = $("speedSelect");
    if (params.get("speed")) sp.value = params.get("speed");
    speed = Number(sp.value);
    sp.addEventListener("change", () => { speed = Number(sp.value); schedule(); });
    $("pidSelect").addEventListener("change", (ev) => setPid(Number(ev.target.value)));
    document.addEventListener("keydown", (ev) => {
      if (!R || ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT") return;
      if (ev.key === " ") { ev.preventDefault(); setPlaying(!playing); }
      else if (ev.key === "ArrowRight") { ev.shiftKey ? jumpRound(roundOf(cur) + 1) : (show(cur + 1), schedule()); }
      else if (ev.key === "ArrowLeft") { ev.shiftKey ? jumpRound(roundOf(cur) - 1) : (show(cur - 1), schedule()); }
    });
    const want = params.get("replay");
    if (window.REPLAY) {
      setReplay(window.REPLAY);
    } else if (idx.length) {
      const file = want && idx.some((e) => e.file === want) ? want : idx[0].file;
      sel.value = file;
      const done = () => { if (params.get("selftest") === "1") selftest(); };
      const s = document.createElement("script");
      s.src = `replays/${file}`;
      s.onload = () => { s.remove(); setReplay(window.REPLAY); done(); };
      s.onerror = () => { $("status").textContent = `${file}을(를) 읽지 못했습니다`; };
      document.head.appendChild(s);
    }
  }
  init();
})();
