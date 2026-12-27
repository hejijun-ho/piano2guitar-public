// Listening test front end: blind, randomised per respondent, progress kept in localStorage.
(function () {
  "use strict";
  const app = document.getElementById("app");
  const STORE = "p2g_lt_r2f";
  let M = null;        // manifest {songs: [{song, role, reference, clips: [...]}, ...]}
  let S = null;        // state
  // Keys stay as in round 1 (server Q_MOS); the wording follows the criteria common in arrangement papers:
  // melody_clear = Faithfulness, harmony_good = Harmonicity, natural_guitar = Naturalness, overall = Overall musicality.
  const LIKERT = {
    melody_clear: ["和鋼琴原曲比起來，聽得出是同一首歌嗎？", "完全不像同一首", "一聽就是同一首",
      "最重要的是主旋律（通常是歌手唱的部分）有沒有完整保留、清楚聽得到，沒有被其他音蓋過或斷斷續續；其次是和弦走向、節奏感是否跟原曲一樣。"],
    harmony_good: ["伴奏有沒有彈錯、不搭的音？", "很多刺耳、像彈錯的音", "完全沒有，很和諧",
      "只聽旋律以外、在背後的音（和弦、低音）。有沒有哪一下聽起來怪怪的、不對勁、跟旋律打架？這種地方出現越多次，分數越低。"],
    natural_guitar: ["像不像一位真人吉他手會做的改編？", "像機器亂湊：太滿太亂或太空", "很像真人吉他手的改編",
      "不評聲音像不像真吉他（全部都是同一個電腦吉他聲），而是評彈的內容：音會不會多到糊成一團、同時響太多音、快到不像人彈得出來；或反過來太空、只剩零星幾個音。"],
    overall: ["整體來說，這個版本好聽嗎？", "很不好聽", "很好聽",
      "綜合你的感覺。可以和同一首的其他版本互相比較來給分。"],
  };

  function rng(seed) { // mulberry32
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(a, r) { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function save() { localStorage.setItem(STORE, JSON.stringify(S)); }
  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v);
    }
    for (const k of kids) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
    return e;
  }
  // One persistent <audio> per clip. render() rebuilds the page on every answer; re-inserting the SAME element in
  // the same task keeps it playing (a fresh element would cut the sound - the bug in the first version, where the
  // first "play" re-rendered the page and silenced the clip).
  const AUDIO = {};
  function audio(id, onplay) {
    let a = AUDIO[id];
    if (!a) {
      a = el("audio", { controls: "", preload: "metadata", src: "audio/" + id + ".mp3" });
      a.addEventListener("play", () => {
        for (const k in AUDIO) if (AUDIO[k] !== a && !AUDIO[k].paused) AUDIO[k].pause();  // one clip at a time
        const first = !S.played[id];
        S.played[id] = true; save();
        if (first && onplay) onplay();
      });
      a.addEventListener("error", () => {
        const m = a.parentNode && a.parentNode.querySelector(".aerr");
        if (m) m.textContent = "音檔載入失敗，請重新整理頁面；若仍無法播放請改用 Chrome。";
      });
      AUDIO[id] = a;
    }
    a._onplay = onplay;
    return el("div", { class: "player" }, a, el("div", { class: "aerr hint" }));
  }

  function buildPlan() {
    const seed = Math.floor(Math.random() * 2 ** 31);
    const r = rng(seed);
    const by = (role) => shuffle(M.songs.filter((s) => s.role === role), r);
    const pages = [{ type: "intro" }, { type: "background" }];
    for (const s of by("mos")) pages.push({ type: "mos", song: s.song, ref: s.reference, clips: shuffle(s.clips, r) });
    for (const s of by("pair")) pages.push({ type: "pair", song: s.song, clips: shuffle(s.clips, r) });
    pages.push({ type: "end" });
    return { seed, pages, page: 0, answers: {}, played: {}, started: Date.now(), submitted: false };
  }

  function scale(name, cur, onpick, disabled) {
    const [label, lo, hi, hint] = LIKERT[name] || [name, "", "", ""];
    const box = el("div", { class: "scale" + (disabled ? " disabled" : "") });
    for (let v = 1; v <= 5; v++) {
      const lab = el("label", { class: cur === v ? "on" : "" }, String(v));
      lab.addEventListener("click", () => { if (disabled) return; onpick(v); });
      box.append(lab);
    }
    return el("div", { class: "q" }, el("div", { class: "label" }, label), hint ? el("div", { class: "muted" }, hint) : null, box, el("div", { class: "ends" }, el("span", {}, "1 = " + lo), el("span", {}, hi + " = 5")));
  }

  function choices(name, opts, cur, onpick) {
    const box = el("div", { class: "choices" });
    for (const [v, txt] of opts) {
      const lab = el("label", { class: cur === v ? "on" : "" });
      const inp = el("input", { type: "radio", name });
      if (cur === v) inp.checked = true;
      lab.append(inp, txt);
      lab.addEventListener("click", (e) => { e.preventDefault(); onpick(v); });
      box.append(lab);
    }
    return box;
  }

  const GLOSSARY = [
    ["鋼琴原曲", "一首流行歌用鋼琴彈的版本，是這份問卷比較的基準。每一題都會先給你聽它。"],
    ["吉他版本／改編", "把同一首歌改成只用一把吉他彈。吉他同時最多只能發 6 個音，手指能按到的範圍也有限，所以不能把鋼琴的每個音照搬，需要取捨要彈哪些音，這就叫改編。你聽到的吉他版本是用不同方法自動產生的。"],
    ["主旋律", "一首歌裡最會被人哼出來的那條旋律，通常就是歌手唱的部分。"],
    ["和聲（伴奏）", "主旋律以外、在背後陪襯的音，例如和弦、低音，讓旋律聽起來不單薄。"],
    ["和弦", "幾個音同時（或很快地接連）響起，形成一種整體的聲響，例如常聽到的「C 和弦」。"],
    ["音色", "樂器聲音本身的質感。這份問卷所有吉他版本都用同一個電腦合成的吉他聲，所以聲音聽起來像電腦是正常的，請不要因此扣分。"],
    ["複雜程度", "聽起來彈奏起來有多忙：音多不多、動得快不快、同時響的音多不多、音高跳動大不大。"],
  ];
  function glossary(open) {
    const d = el("details", open ? { open: "" } : {}, el("summary", {}, "名詞說明（不確定意思時點開看）"));
    const dl = el("dl", { class: "gloss" });
    for (const [t, x] of GLOSSARY) dl.append(el("dt", {}, t), el("dd", {}, x));
    d.append(dl);
    return el("div", { class: "card" }, d);
  }

  function nav(valid0, msg) {
    const ok = () => !!(typeof valid0 === "function" ? valid0() : valid0);
    const valid = ok();
    const hint = el("div", { class: "hint" }, valid ? "" : msg || "");
    const back = el("button", { class: "secondary", onclick: () => { S.page = Math.max(0, S.page - 1); save(); render(); } }, "上一頁");
    const next = el("button", { onclick: () => { if (!ok()) { hint.textContent = msg; return; } S.page++; save(); render(); window.scrollTo(0, 0); } }, "下一頁");
    return el("div", {}, hint, el("div", { class: "nav" }, S.page > 1 ? back : el("span"), next));
  }

  function header() {
    const n = S.pages.length - 1;
    const bar = el("div", { class: "progress" }, el("div", { style: `width:${Math.round(100 * S.page / n)}%` }));
    return el("div", {}, el("div", { class: "muted" }, `第 ${S.page + 1} / ${S.pages.length} 頁`), bar);
  }

  function pIntro() {
    app.append(el("h1", {}, "鋼琴歌曲改成吉他版 聽感問卷（第二輪）"),
      el("div", { class: "card" },
        el("p", {}, "謝謝你幫忙！這是第二輪聽感問卷。做過第一輪的同學：有些音檔你可能聽過，請當作第一次聽、照現在的感覺回答就好。沒做過第一輪也非常歡迎。"),
        el("p", {}, "每一題你會先聽到「鋼琴原曲」的一小段，再聽到幾個同一段音樂的「吉他版本」，然後依照你的感覺回答問題。不需要懂樂理、也不需要會彈任何樂器。"),
        el("ul", { class: "tight" },
          el("li", {}, "大約 10–12 分鐘：第一部分 5 首歌，每首 4–5 個吉他版本（每段約 20 秒）；最後還有 1 題「哪個比較簡單」。請戴耳機、在安靜的地方作答；音量調到舒適後就不要再改。"),
          el("li", {}, "每個音檔請至少完整聽一次才作答，可以重複聽。播放之前選項是灰色的。"),
          el("li", {}, "同一首歌的幾個吉他版本會隨機排列，用 A、B、C… 代稱，看不出是怎麼做的，請只憑聽到的判斷。"),
          el("li", {}, "所有吉他版本都用同一個電腦合成的吉他聲。請不要評「聲音像不像真的吉他」，而是評「彈了哪些音、怎麼彈」。"),
          el("li", {}, "每一題都沒有標準答案，照直覺回答就好。"),
          el("li", {}, "下一頁會請你填一個暱稱：填過第一輪的同學請用和第一輪一模一樣的暱稱，這樣第一輪的答案才能一起使用。暱稱只用來對照兩輪、區分重複填寫；不收集 Email 或 IP。中途關掉頁面，下次用同一個瀏覽器打開會從上次的進度繼續。")),
        el("p", { class: "muted" }, "按「下一頁」表示你同意匿名作答資料用於課堂研究。")),
      glossary(true),
      nav(true));
  }

  function pBackground() {
    const a = S.answers.background || (S.answers.background = {});
    const set = (k, v) => { a[k] = v; save(); render(); };
    app.append(el("h2", {}, "基本資料（匿名）"),
      el("div", { class: "card" },
        el("div", { class: "q" }, el("div", { class: "label" }, "暱稱（必填）：請用一個讓研究者認得出是你的名字。"),
          el("div", { class: "hint" }, "⚠️ 填過第一輪的同學：請填和第一輪「一模一樣」的暱稱（同樣的字、大小寫、空格）。暱稱一樣，你在第一輪填的答案才能和這次一起分析；不一樣的話，第一輪的資料就用不到了。")),
        (() => { const i = el("input", { type: "text", maxlength: "30", value: a.nickname || "" }); i.addEventListener("input", () => { a.nickname = i.value; save(); }); return i; })(),
        el("div", { class: "q" }, el("div", { class: "label" }, "有填過第一輪的聽感問卷嗎？")),
        choices("round1", [["yes", "有"], ["no", "沒有"], ["unsure", "不確定"]], a.round1, (v) => set("round1", v)),
        el("div", { class: "q" }, el("div", { class: "label" }, "除了學校的音樂課，你學過樂器或唱歌（自學也算）加起來大約幾年？")),
        choices("training", [["0", "沒有"], ["1-3", "1–3 年"], ["3-10", "3–10 年"], ["10+", "10 年以上"]], a.training, (v) => set("training", v)),
        el("div", { class: "q" }, el("div", { class: "label" }, "會彈吉他嗎？")),
        choices("guitar", [["no", "不會"], ["little", "會一點"], ["yes", "會，能自己照譜或照影片彈一首歌"]], a.guitar, (v) => set("guitar", v)),
        el("div", { class: "q" }, el("div", { class: "label" }, "會彈鋼琴嗎？")),
        choices("piano", [["no", "不會"], ["little", "會一點"], ["yes", "會"]], a.piano, (v) => set("piano", v)),
        el("div", { class: "q" }, el("div", { class: "label" }, "現在用什麼聽？")),
        choices("device", [["headphones", "耳機"], ["speakers", "電腦／外接喇叭"], ["phone", "手機喇叭"]], a.device, (v) => set("device", v)),
        el("div", { class: "q" }, el("div", { class: "label" }, "平常聽華語流行歌嗎？")),
        choices("cpop", [["often", "常聽"], ["sometimes", "偶爾"], ["rarely", "很少"]], a.cpop, (v) => set("cpop", v))),
      nav(() => (a.nickname || "").trim() && a.round1 && a.training && a.guitar && a.piano && a.device && a.cpop, "請填暱稱並回答所有選擇題。"));
  }

  function pMos(pg) {
    const key = "mos_" + pg.song;
    const a = S.answers[key] || (S.answers[key] = { ratings: {}, preferred: null });
    const k = S.pages.filter((p) => p.type === "mos").indexOf(pg) + 1;
    const nM = S.pages.filter((p) => p.type === "mos").length;
    app.append(el("h2", {}, `第一部分：評分 （歌曲 ${k} / ${nM}）`),
      el("p", { class: "muted" }, "先聽最上面的鋼琴原曲，再把下面每一個吉他版本都聽一輪，然後回頭對每個版本回答 4 題（1 分最差、5 分最好）。每個版本都是同一段音樂，只是改編方式不同。"),
      el("p", { class: "muted" }, "小技巧：聽到後面的版本時，通常已經比較熟這首歌，容易覺得後面的比較好聽。所以建議全部聽過一輪再打分，分數可以隨時回頭改；也可以在兩個版本之間來回切換，比較同一小段。真的聽不出差別的地方，給一樣的分數就好，這也是有用的資料。"), glossary(false));
    app.append(el("div", { class: "card ref" }, el("h3", {}, "鋼琴原曲", el("span", { class: "tag" }, "參考")), audio(pg.ref, () => render())));
    const letters = "ABCDEFG";
    pg.clips.forEach((c, i) => {
      const r = a.ratings[c] || (a.ratings[c] = {});
      const played = !!S.played[c];
      const card = el("div", { class: "card clip" }, el("h3", {}, `吉他版本 ${letters[i]}`), audio(c, () => render()));
      if (!played) card.append(el("div", { class: "muted" }, "播放後才能作答"));
      for (const q of Object.keys(LIKERT)) card.append(scale(q, r[q], (v) => { r[q] = v; save(); render(); }, !played));
      app.append(card);
    });
    app.append(el("div", { class: "card" }, el("div", { class: "label" }, "這首歌你最喜歡哪一個吉他版本？"),
      choices("pref_" + pg.song, pg.clips.map((c, i) => [c, `版本 ${letters[i]}`]), a.preferred, (v) => { a.preferred = v; save(); render(); })));
    const done = S.played[pg.ref] && pg.clips.every((c) => Object.keys(LIKERT).every((q) => a.ratings[c] && a.ratings[c][q])) && a.preferred;
    app.append(nav(!!done, "請先播放鋼琴原曲，並完成每個版本的所有評分與最喜歡的版本。"));
  }

  function pPair(pg) {
    const key = "pair_" + pg.song;
    const a = S.answers[key] || (S.answers[key] = {});
    const k = S.pages.filter((p) => p.type === "pair").indexOf(pg) + 1;
    const nP = S.pages.filter((p) => p.type === "pair").length;
    app.append(el("h2", {}, nP > 1 ? `第二部分：哪個比較簡單？ （${k} / ${nP}）` : "最後一題：哪個比較簡單？"),
      el("p", { class: "muted" }, "下面兩個吉他版本是同一段音樂。請兩個都聽完，回答哪一個聽起來「彈奏起來比較簡單、比較不忙」：音比較少、動得比較慢、同時響的音比較少，都算比較簡單。如果聽不出差別，請選「差不多」。"), glossary(false));
    const letters = "AB";
    pg.clips.forEach((c, i) => {
      // the attention-check pair uses one clip twice: give the second copy its own player
      const id = i === 1 && pg.clips[0] === c ? c + "#2" : c;
      if (id !== c && !AUDIO[id]) {
        const el2 = document.createElement("audio");
        el2.controls = true; el2.preload = "metadata"; el2.src = "audio/" + c + ".mp3";
        el2.addEventListener("play", () => { for (const q in AUDIO) if (AUDIO[q] !== el2 && !AUDIO[q].paused) AUDIO[q].pause(); const first = !S.played[id]; S.played[id] = true; save(); if (first) render(); });
        AUDIO[id] = el2;
      }
      app.append(el("div", { class: "card clip" }, el("h3", {}, `版本 ${letters[i]}`),
        id === c ? audio(c, () => render()) : el("div", { class: "player" }, AUDIO[id])));
    });
    const ids = pg.clips.map((c, i) => (i === 1 && pg.clips[0] === c ? c + "#2" : c));
    const played = ids.every((c) => S.played[c]);
    const q = el("div", { class: "card" + (played ? "" : " disabled") }, el("div", { class: "label" }, "哪一個聽起來比較簡單、比較不忙？"),
      played ? choices("simpler_" + pg.song, [["A", "版本 A 比較簡單"], ["B", "版本 B 比較簡單"], ["same", "差不多"]], a.simpler, (v) => { a.simpler = v; save(); render(); })
        : el("div", { class: "muted" }, "兩個都播放後才能作答"));
    app.append(q);
    app.append(nav(!!(played && a.simpler), "請兩個版本都播放，並回答問題。"));
  }

  function pEnd() {
    const a = S.answers.end || (S.answers.end = {});
    app.append(el("h2", {}, "最後"));
    if (S.submitted) {
      app.append(el("div", { class: "card" }, el("p", {}, "已送出，謝謝你的幫忙！🎸"), el("p", { class: "muted", id: "cnt" }, "")),
        el("button", { class: "secondary", onclick: () => { if (confirm("要清除進度、重新做一份新的問卷嗎？")) { localStorage.removeItem(STORE); location.reload(); } } }, "重新作答（另一份）"));
      fetch("api/count").then((r) => r.json()).then((j) => { const c = document.getElementById("cnt"); if (c) c.textContent = `目前共收到 ${j.n} 份。`; }).catch(() => {});
      return;
    }
    const ta = el("textarea", { maxlength: "2000", placeholder: "例如：哪個版本特別好或特別怪、哪裡聽起來不像吉他……（可不填）" }, a.comment || "");
    ta.addEventListener("input", () => { a.comment = ta.value; save(); });
    const hint = el("div", { class: "hint" });
    const btn = el("button", { onclick: submit }, "送出");
    app.append(el("div", { class: "card" }, el("div", { class: "label" }, "其他想說的（可不填）"), ta), hint,
      el("div", { class: "nav" }, el("button", { class: "secondary", onclick: () => { S.page--; save(); render(); } }, "上一頁"), btn));

    function submit() {
      btn.disabled = true; hint.textContent = "送出中…";
      const out = { version: "r2", seed: S.seed, minutes: Math.round((Date.now() - S.started) / 600) / 100,
        background: S.answers.background, comment: (S.answers.end || {}).comment || "", mos: [], preferred: [], pairs: [],
        page_order: S.pages.map((p) => p.type + (p.song ? ":" + p.song : "")), user_agent: navigator.userAgent.slice(0, 200) };
      for (const p of S.pages) {
        const a = S.answers[p.type + "_" + p.song];
        if (!a) continue;
        if (p.type === "mos") {
          p.clips.forEach((c, i) => out.mos.push(Object.assign({ clip: c, song: p.song, position: i }, a.ratings[c])));
          out.preferred.push({ song: p.song, clip: a.preferred });
        } else if (p.type === "pair") {
          out.pairs.push({ song: p.song, order: p.clips, simpler: a.simpler });
        }
      }
      fetch("api/submit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(out) })
        .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
        .then(() => { S.submitted = true; save(); render(); })
        .catch(() => { btn.disabled = false; hint.textContent = "送出失敗，請檢查網路後再按一次（你的答案還在）。"; });
    }
  }

  function render() {
    app.innerHTML = "";
    app.append(header());
    const pg = S.pages[S.page];
    ({ intro: pIntro, background: pBackground, mos: pMos, pair: pPair, end: pEnd })[pg.type](pg);
  }

  fetch("manifest.json", { cache: "no-store" }).then((r) => r.json()).then((m) => {
    M = m;
    try { S = JSON.parse(localStorage.getItem(STORE)); } catch (e) { S = null; }
    const ids = new Set(M.songs.map((s) => s.song));
    if (!S || !S.pages || !S.pages.every((p) => !p.song || ids.has(p.song))) S = buildPlan();
    save(); render();
  }).catch(() => { app.innerHTML = "<p>載入失敗，請重新整理頁面。</p>"; });
})();
