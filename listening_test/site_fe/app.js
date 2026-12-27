// Blind A/B survey: texts, questions and reference clips come from manifest.json (fe_v1 = timing front end, 12-25;
// red_v1 = simplify-the-piano-first, 12-25). Defaults below are fe_v1.
// A/B order comes from the manifest (randomised at build time); which side is "new" is only in the private key.
(function () {
  "use strict";
  const app = document.getElementById("app");
  let STORE = "p2g_fe_v1";
  let QS = [
    ["recog", "哪一個比較聽得出是這首歌的副歌？"],
    ["overall", "哪一個整體比較好聽（包括節奏穩不穩、有沒有彈得很亂）？"],
  ];
  const OPTS = [["A", "A"], ["same", "差不多"], ["B", "B"]];
  let M = null, S = null;
  const save = () => localStorage.setItem(STORE, JSON.stringify(S));
  const AUD = [];
  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
    }
    for (const k of kids) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
    return e;
  }
  function player(id, onplay) {
    const a = el("audio", { controls: "", preload: "metadata", src: "audio/" + id + ".mp3" });
    a.addEventListener("play", () => { AUD.forEach(x => { if (x !== a) x.pause(); }); S.played[id] = true; save(); onplay && onplay(); });
    AUD.push(a);
    return a;
  }
  const total = () => M.songs.reduce((n, s) => n + s.pairs.length * QS.length, 0);
  const answered = () => Object.keys(S.ans).length;
  function refreshSubmit() {
    const b = document.getElementById("submit"), c = document.getElementById("count");
    if (!b) return;
    b.disabled = answered() < total();
    c.textContent = `已回答 ${answered()} / ${total()}`;
  }
  function pairBlock(song, p) {
    const qs = QS.map(([k, text]) => {
      const key = p.pid + ":" + k;
      const btns = OPTS.map(([v, lab]) => {
        const b = el("button", { type: "button", class: S.ans[key] === v ? "on" : "" }, lab);
        b.addEventListener("click", () => {
          if (!(S.played[p.A] && S.played[p.B])) return;
          S.ans[key] = v; save();
          b.parentNode.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
          refreshSubmit();
        });
        return b;
      });
      return el("div", { class: "q" }, el("div", { class: "t" }, text), el("div", { class: "opts" }, ...btns));
    });
    const hint = el("div", { class: "hint" });
    const upd = () => { hint.textContent = (S.played[p.A] && S.played[p.B]) ? "" : "請先 A、B 都播放過再作答。"; };
    upd();
    return el("div", { class: "pair" },
      el("h3", {}, p.label),
      el("div", { class: "row" }, el("span", { class: "lab" }, "吉他 A"), player(p.A, upd)),
      el("div", { class: "row" }, el("span", { class: "lab" }, "吉他 B"), player(p.B, upd)),
      hint, ...qs);
  }
  function render() {
    app.innerHTML = "";
    if (S.sent) { app.append(el("div", { class: "done" }, "已送出，謝謝！")); return; }
    const intro = M.intro || [
      "每首歌先聽兩段鋼琴：「照譜彈」是原曲副歌；「初學者彈」是模擬拍子不穩的彈法（忽快忽慢、偶爾停頓），這是系統拿到的輸入。",
      "接著每首有兩組 A/B 吉他版：一組是輸入為 MIDI 檔、一組是輸入為錄音。同一組的 A、B 用同一個編曲模型，只差前處理；A、B 順序是隨機的。",
      "每組兩題，選 A、B 或差不多。備註可不填。約 10–15 分鐘，進度會自動保存。"];
    app.append(el("h1", {}, M.title || "初學者彈的副歌 → 吉他版 試聽問卷"),
      el("div", { class: "intro" }, ...intro.map((t, i) => el("p", i === intro.length - 1 ? { class: "muted" } : {}, t))));
    M.songs.forEach(s => {
      const note = el("textarea", { placeholder: "備註（選填）" });
      note.value = S.note[s.sid] || "";
      note.addEventListener("input", () => { S.note[s.sid] = note.value; save(); });
      app.append(el("section", { class: "song" },
        el("h2", {}, s.title),
        ...(s.refs || [{ id: s.steady, label: "鋼琴・照譜彈（原曲）" }, { id: s.beg, label: "鋼琴・初學者彈（輸入）" }])
          .map(r => el("div", { class: "row ref" }, el("span", { class: "lab" }, r.label), player(r.id))),
        ...s.pairs.map(p => pairBlock(s, p)), note));
    });
    const sub = el("button", { id: "submit", type: "button" }, "送出");
    sub.addEventListener("click", async () => {
      sub.disabled = true;
      try {
        const r = await fetch("api/submit", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ survey: M.survey || "fe_v1", answers: S.ans, notes: S.note, ua: navigator.userAgent.slice(0, 120) }) });
        if (!r.ok) throw new Error(r.status);
        S.sent = true; save(); render();
      } catch (e) { sub.disabled = false; alert("送出失敗，請再試一次（" + e.message + "）"); }
    });
    app.append(el("p", {}, el("span", { id: "count", class: "muted" }), " "), sub);
    refreshSubmit();
  }
  fetch("manifest.json").then(r => r.json()).then(m => {
    M = m;
    if (m.store) STORE = m.store;
    if (m.questions) QS = m.questions;
    if (m.title) document.title = m.title;
    S = JSON.parse(localStorage.getItem(STORE) || '{"ans":{},"played":{},"note":{}}');
    render();
  });
})();
