// Outils partagés : arbre, fiches d'acte, visionneuse PDF avec surlignage, trace du pipeline.
"use strict";
window.SF = (() => {
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const $ = (s, r = document) => r.querySelector(s);
  const LARG = 595.2, HAUT = 841.92; // page A4 en points

  async function chargerArbre() {
    const arbre = await (await fetch("api/arbre", {cache: "no-store"})).json();
    const actes = new Map(), zones = new Map();
    for (const p of arbre.parties) {
      zones.set(p.id, p.titre);
      for (const t of p.tableaux) {
        zones.set(t.id, t.titre);
        for (const s of t.sections) {
          zones.set(s.id, s.titre);
          for (const a of s.actes) actes.set(a.id, {...a, _p: p, _t: t, _s: s});
        }
      }
    }
    return {arbre, actes, zones};
  }

  function onglets(actif) {
    const o = [["index.html", "Arbre"], ["resultats.html", "Résultats"], ["inference.html", "Inférence"]];
    return `<nav class="onglets" aria-label="Onglets">${o.map(([h, t]) =>
      `<a href="${h}"${h === actif ? ' aria-current="page"' : ""}>${t}</a>`).join("")}</nav>`;
  }

  // localisation d'une ligne : page du PDF (V2.0) ou ligne de l'export texte (V3.x)
  const loc = src => src?.page ? `p. ${src.page}` : (src?.ligne ? `l. ${src.ligne}` : "?");
  const lignesActe = a => { const s = a.source || {}; const l = s.lignes || [s.ligne, s.ligne]; return [l[0], l[1] ?? l[0]]; };

  // extrait de l'export texte, lignes [debut, fin] surlignées avec le rôle donné
  async function rendreTexte(el, plages, contexte = 6) {
    const deb = Math.min(...plages.map(p => p.debut)), fin = Math.max(...plages.map(p => p.fin));
    const r = await (await fetch(`api/texte?debut=${deb}&fin=${fin}&contexte=${contexte}`)).json();
    if (r.erreur) { el.innerHTML = `<div class="vide">${esc(r.erreur)}</div>`; return; }
    el.innerHTML = r.lignes.map(([n, t]) => {
      const p = plages.find(p => n >= p.debut && n <= p.fin);
      const etiq = p && n === p.debut && p.label ? `<span class="etiq ${p.role}">${esc(p.label)}</span>` : "";
      return `<div class="l ${p ? p.role : ""}"${p && n === p.debut ? ` data-box="${esc(p.id)}"` : ""}><i>${n}</i><span>${esc(t)}${etiq}</span></div>`;
    }).join("");
  }

  function toast(t) { const e = $("#toast"); if (!e) return; e.textContent = t; e.classList.add("on"); setTimeout(() => e.classList.remove("on"), 1800); }

  function reponseActe(a, allergie) {
    const al = a.allergie || {};
    let r = a.reponse_canonique || "?";
    if (allergie && al.reponse_canonique && al.origine !== "sans objet") r = `${al.reponse_canonique} (allergie)`;
    return r;
  }

  // role : pred | ver | both | cand
  function fiche(a, role, opts = {}) {
    if (!a) return `<div class="fiche"><span class="mute">Ligne introuvable dans l'arbre actuel (${esc(opts.id)})</span></div>`;
    const lbl = {pred: "Prédiction", ver: "Vérité", both: "Prédiction = vérité", cand: "Candidat"}[role];
    const al = a.allergie || {};
    const allergie = al.reponse_canonique && al.origine !== "sans objet"
      ? `<div class="small">Si allergie : <b>${esc(al.reponse_canonique)}</b>${(al.conditions || []).map(c => ` ; si ${esc(c.si)} : <b>${esc(c.reponse_canonique)}</b>`).join("")}</div>` : "";
    return `<div class="fiche ${role}">
      <div class="chemin"><span class="badge ${role === "both" ? "ver" : role}">${lbl}</span> ${esc(a._s.id)} · ${esc(a._t.titre)} › ${esc(a._s.titre)}</div>
      <div class="lib">${esc(a.libelle)}</div>
      <div class="rep">Réponse : <b>${esc(a.reponse_canonique || "?")}</b></div>${allergie}
      ${(a.renvois || []).map(k => { const n = (a.renvois_notes || {})[k] || (a._t.notes || {})[k];
        return `<div class="small" style="margin-top:4px"><b>${esc(k)}</b> ${n ? esc(n.texte.length > 260 ? n.texte.slice(0, 260) + "…" : n.texte) + ` <span class="mute">(${loc(n)})</span>` : "<i>note introuvable</i>"}</div>`; }).join("")}
      <div class="liens">
        <button type="button" data-aller="${esc(a.id)}">${a.source?.page ? "Voir dans le PDF ↓" : "Voir dans le texte ↓"}</button>
        ${a.source?.page ? `<a href="api/pdf#page=${a.source.page}" target="_blank" rel="noopener">PDF page ${a.source.page} ↗</a>` : `<span class="small mute">texte source, ${loc(a.source)}</span>`}
        <a href="index.html#${esc(a.id)}" target="_blank" rel="noopener">Ouvrir dans l'arbre ↗</a>
        ${opts.extra || ""}
      </div></div>`;
  }

  // marques : [{id, role, label}] ; affiche une page par page concernée, avec un cadre par ligne
  function rendrePages(conteneur, marques, actes) {
    const parPage = new Map(), texte = [];
    for (const m of marques) {
      const a = actes.get(m.id);
      if (!a?.source?.page && a?.source?.ligne) { const [debut, fin] = lignesActe(a); texte.push({...m, debut, fin}); continue; }
      if (!a?.source?.page) continue;
      if (!parPage.has(a.source.page)) parPage.set(a.source.page, []);
      parPage.get(a.source.page).push({...m, a});
    }
    if (texte.length) {  // référentiel V3.x : un extrait par ligne de l'arbre, dans l'ordre du texte
      texte.sort((x, y) => x.debut - y.debut);
      conteneur.innerHTML = texte.map((m, i) => `<div class="num">Texte source, lignes ${m.debut}–${m.fin}</div><div class="texte" data-ex="${i}"></div>`).join("");
      texte.forEach((m, i) => rendreTexte(conteneur.querySelector(`[data-ex="${i}"]`), [m], 4));
      return;
    }
    if (!parPage.size) { conteneur.innerHTML = `<div class="vide">Aucune ligne de l'arbre à afficher.</div>`; return; }
    const pages = [...parPage.keys()].sort((x, y) => x - y);
    conteneur.innerHTML = pages.map(p => `<div class="num">Page ${p} · <a href="api/pdf#page=${p}" target="_blank" rel="noopener">ouvrir le PDF ↗</a></div>
      <div class="page" data-page="${p}"><img src="api/page/${p}.png" alt="Page ${p} du PDF source" loading="lazy">
      ${parPage.get(p).map(m => {
        const b = m.a.source.bbox; if (!b) return "";
        return `<div class="box ${m.role}" data-box="${esc(m.id)}" style="left:${b[0] / LARG * 100}%;top:${b[1] / HAUT * 100}%;width:${(b[2] - b[0]) / LARG * 100}%;height:${(b[3] - b[1]) / HAUT * 100}%"><b>${esc(m.label)}</b></div>`;
      }).join("")}</div>`).join("");
  }

  async function allerA(conteneur, id) {
    let b = conteneur.querySelector(`[data-box="${CSS.escape(id)}"]`);
    for (let i = 0; !b && i < 20; i++) { await new Promise(r => setTimeout(r, 50)); b = conteneur.querySelector(`[data-box="${CSS.escape(id)}"]`); }
    if (!b) return;
    b.scrollIntoView({block: "center", behavior: "smooth"});
    b.classList.remove("flash"); void b.offsetWidth; b.classList.add("flash");
  }

  // marques pour une prédiction (+ vérité éventuelle)
  function marques(predIds, verIds) {
    const out = [], v = new Set(verIds || []);
    for (const id of predIds) out.push({id, role: v.has(id) ? "both" : "pred", label: v.has(id) ? "Prédiction = vérité" : "Prédiction"});
    for (const id of v) if (!predIds.includes(id)) out.push({id, role: "ver", label: "Vérité"});
    return out;
  }

  function rendreTrace(trace, actes, zones, verIds = []) {
    if (!trace || !trace.formalisation) return "";
    const f = trace.formalisation, retenus = new Set(Object.values(trace.lignes_retenues || {})), v = new Set(verIds);
    const req = (f.requetes || []).map((r, i) => {
      const cands = (trace.candidats || [])[i] || [];
      const lignes = cands.map(c => {
        const a = actes.get(c.id);
        return `<tr class="${retenus.has(c.id) ? "retenu" : ""} ${v.has(c.id) ? "verite" : ""}">
          <td>${retenus.has(c.id) ? "✓" : ""}${v.has(c.id) ? " <span class='badge ver'>vérité</span>" : ""}</td>
          <td><button type="button" class="chip" data-aller="${esc(c.id)}" data-cand="1" title="Voir dans le PDF">${esc(c.libelle)}</button>
          <div class="small mute">${a ? esc(a._s.id + " · " + a._s.titre) : ""} → ${a ? esc(a.reponse_canonique) : ""}</div></td>
          <td class="small">${c.score}</td></tr>`;
      }).join("");
      const zone = r.zone ? `${esc(r.zone)} ${esc(zones.get(r.zone) || "")}` : "—";
      return `<p><b>Requête ${i + 1}</b>${r.option ? ` (option ${esc(r.option)})` : ""} : « ${esc(r.acte)} »<br><span class="small mute">zone : ${zone}</span></p>
        <table class="t"><thead><tr><th></th><th>Candidat</th><th>Score</th></tr></thead><tbody>${lignes}</tbody></table>`;
    }).join("");
    const d = trace.decision || {}, m = trace.mesures || {}, md = m.decision || {}, mf = m.formalisation || {};
    const temps = m.total_s != null ? `<div class="temps"><b>${m.total_s} s</b> au total ·
      formalisation ${mf.duree_s ?? "?"} s · recherche ${m.recherche_s ?? "?"} s ·
      décision ${md.duree_s ?? "?"} s ${md.reflexion ? `<span class="badge pred">avec réflexion</span>` : `<span class="badge">sans réflexion</span>`}
      ${md.coupure ? `<span class="badge err">réflexion coupée après ${md.reflexion_s} s (${md.reflexion_tokens} tokens), conclusion forcée</span>` : ""}
      <div class="small mute">mode : ${esc(m.mode_reflexion || "?")}${(m.signes_incertitude || []).length ? ` · signes d'incertitude : ${m.signes_incertitude.map(esc).join(", ")}` : " · aucun signe d'incertitude"}</div></div>` : "";
    return `<details class="trace" open><summary>Trace du pipeline</summary>${temps}
      <h3>1. Formalisation (LLM)</h3>
      <p class="small">Allergie : <b>${f.allergie ? "oui" : "non"}</b>${f.contexte ? ` · Contexte : ${esc(f.contexte)}` : ""}</p>
      ${trace.formalisation_repli ? `<div class="alerte err">${esc(trace.formalisation_repli)}</div>` : ""}
      ${trace.formalisation_reflexion ? `<details><summary class="small">Réflexion du modèle (${trace.formalisation_reflexion.length} caractères)</summary><pre class="reflexion">${esc(trace.formalisation_reflexion)}</pre></details>` : ""}
      <h3>2. Recherche dans l'arbre</h3>${req}
      <h3>3. Décision (LLM)</h3>
      <p>Lignes choisies : ${(d.lignes || []).map(esc).join(", ") || "aucune"} · Réponse : <b>${esc(d.reponse)}</b></p>
      <p class="just">${esc(d.justification)}</p>
      ${trace.decision_repli ? `<div class="alerte err">${esc(trace.decision_repli)}</div>` : ""}
      ${trace.decision_reflexion ? `<details open><summary class="small">Réflexion du modèle (${trace.decision_reflexion.length} caractères)</summary><pre class="reflexion">${esc(trace.decision_reflexion)}</pre></details>` : ""}</details>`;
  }

  return {esc, $, chargerArbre, onglets, toast, fiche, rendrePages, rendreTexte, lignesActe, loc, allerA, marques, rendreTrace, reponseActe};
})();
