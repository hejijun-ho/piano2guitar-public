// Listening test front end: blind, randomised per respondent, progress kept in localStorage.
(function () {
  "use strict";
  const app = document.getElementById("app");
  const STORE = "p2g_lt_fix1";
  let M = null;        // manifest {songs: [{song, role, reference, clips: [...]}, ...]}
  let S = null;        // state
  const LIKERT = {
    same_song: ["聽得出和鋼琴原曲是同一首歌嗎？", "完全聽不出來", "一聽就知道",
      "不管好不好聽，只看能不能認出是同一首歌。"],
    melody_clear: ["主旋律清楚嗎？", "聽不到旋律", "非常清楚",
      "主旋律＝這首歌最會被哼出來的那條旋律，通常就是歌手唱的部分。能不能在吉他版裡清楚聽到、跟著哼？"],
    harmony_good: ["背景的和聲好聽嗎？和主旋律搭不搭？", "很不搭、很怪", "很搭、很好聽",
      "和聲＝主旋律以外、在背後陪襯的音（例如和弦、低音）。聽起來有沒有怪怪的、互相打架的音？"],
    natural_guitar: ["聽起來像真人吉他手會這樣彈嗎？", "像機器把音亂湊", "很自然、像真人",
      "不是評聲音的質感，而是評「彈的內容」：像不像一位會彈吉他的人會做的改編。"],
    overall: ["整體來說你喜歡嗎？", "很不喜歡", "很喜歡", "單純憑你的感覺。"],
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
    for (const s of by("diff")) pages.push({ type: "diff", song: s.song, ref: s.reference, clips: shuffle(s.clips, r) });
    for (const s of by("long")) pages.push({ type: "long", song: s.song, ref: s.reference, clip: s.clips[0] });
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
    ["段落銜接", "吉他版本是一小段一小段（每段大約 8–10 秒）分別做出來再接起來的。接點可能出現突然跳高跳低、斷掉、節奏亂掉等不自然的地方。"],
  ];
  function glossary(open) {
    const d = el("details", open ? { open: "" } : {}, el("summary", {}, "名詞說明（不確定意思時點開看）"));
    const dl = el("dl", { class: "gloss" });
    for (const [t, x] of GLOSSARY) dl.append(el("dt", {}, t), el("dd", {}, x));
    d.append(dl);
    return el("div", { class: "card" }, d);
  }

  function nav(valid, msg) {
    const hint = el("div", { class: "hint" }, valid ? "" : msg || "");
    const back = el("button", { class: "secondary", onclick: () => { S.page = Math.max(0, S.page - 1); save(); render(); } }, "上一頁");
    const next = el("button", { onclick: () => { if (!valid) { hint.textContent = msg; return; } S.page++; save(); render(); window.scrollTo(0, 0); } }, "下一頁");
    return el("div", {}, hint, el("div", { class: "nav" }, S.page > 1 ? back : el("span"), next));
  }

  function header() {
    const n = S.pages.length - 1;
    const bar = el("div", { class: "progress" }, el("div", { style: `width:${Math.round(100 * S.page / n)}%` }));
    return el("div", {}, el("div", { class: "muted" }, `第 ${S.page + 1} / ${S.pages.length} 頁`), bar);
  }

  function pIntro() {
    app.append(el("h1", {}, "鋼琴歌曲改成吉他版 聽感問卷（補充版）"),
      el("div", { class: "card" },
        el("p", {}, "謝謝你幫忙！這是一份很短的補充問卷：上一份問卷裡有一部分吉他版本是用舊版程式做的，這裡只補那幾段，其他題目不用重做。沒做過上一份也歡迎填。"),
        el("p", {}, "每一題你會先聽到「鋼琴原曲」的一小段，再聽到幾個同一段音樂的「吉他版本」，然後依照你的感覺回答問題。不需要懂樂理、也不需要會彈任何樂器。"),
        el("ul", { class: "tight" },
          el("li", {}, "大約 5–8 分鐘（5 首歌，每首 3 個吉他版本）。請戴耳機、在安靜的地方作答；音量調到舒適後就不要再改。"),
          el("li", {}, "每個音檔請至少完整聽一次才作答，可以重複聽。播放之前選項是灰色的。"),
          el("li", {}, "同一首歌的幾個吉他版本會隨機排列，用 A、B、C… 代稱，看不出是怎麼做的，請只憑聽到的判斷。"),
          el("li", {}, "所有吉他版本都用同一個電腦合成的吉他聲。請不要評「聲音像不像真的吉他」，而是評「彈了哪些音、怎麼彈」。"),
          el("li", {}, "每一題都沒有標準答案，照直覺回答就好。"),
          el("li", {}, "不會收集姓名、Email 或 IP。中途關掉頁面，下次用同一個瀏覽器打開會從上次的進度繼續。")),
        el("p", { class: "muted" }, "按「下一頁」表示你同意匿名作答資料用於課堂研究。")),
      glossary(true),
      nav(true));
  }

  function pBackground() {
    const a = S.answers.background || (S.answers.background = {});
    const set = (k, v) => { a[k] = v; save(); render(); };
    app.append(el("h2", {}, "基本資料（匿名）"),
      el("div", { class: "card" },
        el("div", { class: "q" }, el("div", { class: "label" }, "暱稱（可不填，只用來區分同一人重複填寫）")),
        (() => { const i = el("input", { type: "text", maxlength: "30", value: a.nickname || "" }); i.addEventListener("input", () => { a.nickname = i.value; save(); }); return i; })(),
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
      nav(a.training && a.guitar && a.piano && a.device && a.cpop, "請回答所有選擇題（暱稱可不填）。"));
  }

  function pMos(pg) {
    const key = "mos_" + pg.song;
    const a = S.answers[key] || (S.answers[key] = { ratings: {}, preferred: null });
    const k = S.pages.filter((p) => p.type === "mos").indexOf(pg) + 1;
    const nM = S.pages.filter((p) => p.type === "mos").length;
    app.append(el("h2", {}, `第一部分：評分 （歌曲 ${k} / ${nM}）`),
      el("p", { class: "muted" }, "先聽最上面的鋼琴原曲，再聽下面每一個吉他版本，對每個版本分別回答 5 題（1 分最差、5 分最好）。每個版本都是同一段音樂，只是改編方式不同。"), glossary(false));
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

  function pDiff(pg) {
    const key = "diff_" + pg.song;
    const a = S.answers[key] || (S.answers[key] = { ranks: {}, same_song: {} });
    const k = S.pages.filter((p) => p.type === "diff").indexOf(pg) + 1;
    const nD = S.pages.filter((p) => p.type === "diff").length;
    app.append(el("h2", {}, `第二部分：複雜程度 （歌曲 ${k} / ${nD}）`),
      el("p", { class: "muted" }, "下面三個吉他版本是同一段音樂，但改編得有簡單有複雜（順序已打亂）。請先都聽過，再依「聽起來彈奏起來有多複雜、多忙」排序：1 = 最簡單，3 = 最複雜。音比較多、動得比較快、同時響的音比較多、音高跳動比較大，都算比較複雜。另外也請對每個版本回答「還聽不聽得出是同一首歌」。"), glossary(false));
    app.append(el("div", { class: "card ref" }, el("h3", {}, "鋼琴原曲", el("span", { class: "tag" }, "參考")), audio(pg.ref, () => render())));
    const letters = "ABC";
    pg.clips.forEach((c, i) => {
      const played = !!S.played[c];
      const sel = el("select", played ? {} : { disabled: "" });
      sel.append(el("option", { value: "" }, "排名…"));
      for (const v of [1, 2, 3]) { const o = el("option", { value: String(v) }, `${v}${v === 1 ? "（最簡單）" : v === 3 ? "（最複雜）" : ""}`); if (a.ranks[c] === v) o.selected = true; sel.append(o); }
      sel.addEventListener("change", () => { a.ranks[c] = sel.value ? +sel.value : undefined; save(); render(); });
      const card = el("div", { class: "card clip" }, el("h3", {}, `版本 ${letters[i]}`), audio(c, () => render()),
        el("div", { class: "rankrow" }, el("span", { class: "label" }, "複雜程度排名（1 最簡單、3 最複雜）"), sel),
        scale("same_song", a.same_song[c], (v) => { a.same_song[c] = v; save(); render(); }, !played));
      app.append(card);
    });
    const ranks = pg.clips.map((c) => a.ranks[c]);
    const distinct = ranks.every(Boolean) && new Set(ranks).size === 3;
    const done = S.played[pg.ref] && distinct && pg.clips.every((c) => a.same_song[c]);
    app.append(nav(!!done, distinct || !ranks.every(Boolean) ? "請完成三個版本的排名（1、2、3 各用一次）與評分。" : "排名 1、2、3 請各用一次。"));
  }

  function pLong(pg) {
    const key = "long_" + pg.song;
    const a = S.answers[key] || (S.answers[key] = {});
    const set = (q, v) => { a[q] = v; save(); render(); };
    const k = S.pages.filter((p) => p.type === "long").indexOf(pg) + 1;
    const nL = S.pages.filter((p) => p.type === "long").length;
    const played = !!S.played[pg.clip];
    app.append(el("h2", {}, `第三部分：整段聆聽 （${k} / ${nL}）`),
      el("p", { class: "muted" }, "這一段比較長（約 40 秒）。吉他版本是一小段一小段（每段約 8–10 秒）分別做出來再接起來的，請特別注意段與段之間接得順不順，以及整體聽起來像哪一種吉他音樂。"), glossary(false));
    app.append(el("div", { class: "card ref" }, el("h3", {}, "鋼琴原曲", el("span", { class: "tag" }, "參考")), audio(pg.ref, () => render())));
    const card = el("div", { class: "card clip" }, el("h3", {}, "吉他版本"), audio(pg.clip, () => render()));
    if (!played) card.append(el("div", { class: "muted" }, "播放後才能作答"));
    LIKERT.seams_smooth = ["段落之間接得自然嗎？", "常常斷掉或跳很大", "非常順",
      "聽整段時，有沒有感覺到「換了一段」的地方不連貫？"];
    card.append(scale("seams_smooth", a.seams_smooth, (v) => set("seams_smooth", v), !played));
    card.append(el("div", { class: "q" }, el("div", { class: "label" }, "有沒有聽到很突兀的地方？（例如突然跳很高或很低、聲音斷掉、節奏亂掉）")),
      choices("jump_" + pg.song, [[1, "有"], [0, "沒有"]], a.noticed_jump, (v) => set("noticed_jump", v)));
    card.append(el("div", { class: "q" }, el("div", { class: "label" }, "這段吉他聽起來最像哪一種？")),
      choices("style_" + pg.song, [
        ["classical", "古典吉他獨奏：像古典吉他演奏會，一把吉他同時彈旋律和伴奏，偏工整、優雅"],
        ["fingerstyle", "流行指彈：用手指撥弦，把流行歌的旋律和伴奏一起彈出來，像網路上常見的吉他翻彈影片"],
        ["accompaniment", "彈唱伴奏：主要在刷或撥和弦，是給人邊彈邊唱用的，旋律通常不在吉他上"],
        ["unsure", "說不上來"]], a.style, (v) => set("style", v)));
    LIKERT.style_fit = ["你覺得這種吉他風格適合這首流行歌嗎？", "很不適合", "很適合",
      "只評「風格搭不搭這首歌」，不評好不好聽。"];
    card.append(scale("style_fit", a.style_fit, (v) => set("style_fit", v), !played));
    card.append(scale("overall", a.overall, (v) => set("overall", v), !played));
    app.append(card);
    delete LIKERT.seams_smooth; delete LIKERT.style_fit;
    const done = S.played[pg.ref] && played && a.seams_smooth && a.noticed_jump !== undefined && a.style && a.style_fit && a.overall;
    app.append(nav(!!done, "請播放兩個音檔並回答所有問題。"));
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
      const out = { version: "fix1", seed: S.seed, minutes: Math.round((Date.now() - S.started) / 600) / 100,
        background: S.answers.background, comment: (S.answers.end || {}).comment || "", mos: [], preferred: [], difficulty: [], long: [],
        page_order: S.pages.map((p) => p.type + (p.song ? ":" + p.song : "")), user_agent: navigator.userAgent.slice(0, 200) };
      for (const p of S.pages) {
        const a = S.answers[p.type + "_" + p.song];
        if (!a) continue;
        if (p.type === "mos") {
          p.clips.forEach((c, i) => out.mos.push(Object.assign({ clip: c, song: p.song, position: i }, a.ratings[c])));
          out.preferred.push({ song: p.song, clip: a.preferred });
        } else if (p.type === "diff") {
          out.difficulty.push({ song: p.song, ranks: a.ranks, same_song: a.same_song, order: p.clips });
        } else if (p.type === "long") {
          out.long.push(Object.assign({ song: p.song, clip: p.clip }, a));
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
    ({ intro: pIntro, background: pBackground, mos: pMos, diff: pDiff, long: pLong, end: pEnd })[pg.type](pg);
  }

  fetch("manifest.json", { cache: "no-store" }).then((r) => r.json()).then((m) => {
    M = m;
    try { S = JSON.parse(localStorage.getItem(STORE)); } catch (e) { S = null; }
    const ids = new Set(M.songs.map((s) => s.song));
    if (!S || !S.pages || !S.pages.every((p) => !p.song || ids.has(p.song))) S = buildPlan();
    save(); render();
  }).catch(() => { app.innerHTML = "<p>載入失敗，請重新整理頁面。</p>"; });
})();
