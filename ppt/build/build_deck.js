'use strict';
/**
 * Decorated Data Slayer 4.0 deck built from the team's layout (ppt/build is the only build entry point).
 * Run from ppt/build:  node build_deck.js ../dataslayer_decorated_v1.pptx
 * Assets come from make_frames.py and make_assets.py (ppt/figures/deck).
 */
const path = require('path');
const sharp = require('sharp');
const { createDeck, C } = require('./lib');

const OUT = process.argv[2] || path.join(__dirname, '..', 'dataslayer_decorated_v1.pptx');
const SECTIONS = ['Latar Belakang', 'Data Understanding', 'Preprocessing', 'Modeling', 'Analisis dan Evaluasi', 'Deployment'];
const NAV = { latar: 0, data: 1, prep: 2, model: 3, eval: 4, deploy: 5, none: -1 };  // none: footer shown, no section lit

const d = createDeck({ title: 'HONEST - Data Slayer 4.0 - Owen Suka CP', author: 'Owen Suka CP', sections: SECTIONS });
const { pres } = d;
const SH = pres.shapes;
const F = (n) => path.join(d.DK, n);
const FIG = (n) => path.join(d.FIG, n);

// Appendix pages (slide numbers), filled in on the "Appendix halaman N" links of the main slides.
const APX = { label: 34, format: 35, valid: 36, arch: 37, feat: 38, fe: 39, cfg: 40, bench: 41 };

const ICONS = ['LuTriangleAlert', 'LuScale', 'LuEye', 'LuLaptop', 'LuSearch', 'LuTarget', 'LuUsers', 'LuMonitorSmartphone', 'LuBriefcase',
  'LuDatabase', 'LuScissors', 'LuCpu', 'LuChartColumn', 'LuRocket', 'LuVideo', 'LuFilm', 'LuLightbulb', 'LuSparkles', 'LuWorkflow',
  'LuLayers', 'LuPlay', 'LuCheck', 'LuArrowRight', 'LuQuote', 'LuScanEye', 'LuTimer', 'LuCamera', 'LuSplit', 'LuListChecks', 'LuGauge',
  'LuShuffle', 'LuFlag', 'LuFileText', 'LuSlidersHorizontal', 'LuTrophy', 'LuPuzzle', 'LuChartLine'];

// ------------------------------------------------------------------ small building blocks
/** Greedy word-wrap line count, used to size boxes around short texts. */
function wrapLines(text, perLine) {
  let lines = 1, cur = 0;
  for (const w of text.split(' ')) {
    if (cur && cur + 1 + w.length > perLine) { lines += 1; cur = w.length; } else cur += (cur ? 1 : 0) + w.length;
  }
  return lines;
}
const FM = require('./poppins_metrics.json');
/**
 * Number of lines PowerPoint wraps `text` to at `size` pt inside a box `widthIn` inches wide.
 * Greedy word wrap with real Poppins character widths (from make_font_metrics.py); **bold** parts
 * use the bold widths, a line may break after a hyphen, and \n starts a new line.
 */
function textLines(text, size, widthIn) {
  const avail = widthIn * 72 / size;
  const segs = [];
  let bold = false, cur = null, gap = 0;
  for (let i = 0; i < text.length; i++) {
    if (text.startsWith('**', i)) { bold = !bold; i += 1; continue; }
    const ch = text[i], tab = bold ? FM.bold : FM.regular;
    if (ch === '\n') { if (cur) segs.push(cur); segs.push({ br: true }); cur = null; gap = 0; continue; }
    const cw = tab[ch] === undefined ? 0.6 : tab[ch];
    if (ch === ' ') { if (cur) segs.push(cur); cur = null; gap += cw; continue; }
    if (!cur) { cur = { lead: gap, w: 0 }; gap = 0; }
    cur.w += cw;
    if (ch === '-') { segs.push(cur); cur = null; }
  }
  if (cur) segs.push(cur);
  let lines = 1, x = 0;
  for (const sg of segs) {
    if (sg.br) { lines += 1; x = 0; continue; }
    if (x > 0 && x + sg.lead + sg.w > avail) { lines += 1; x = sg.w; } else x += (x > 0 ? sg.lead : 0) + sg.w;
  }
  return lines;
}
function node(s, x, y, w, h, text, o = {}) {
  const shape = o.shape || SH.ROUNDED_RECTANGLE;
  const rr = shape === SH.ROUNDED_RECTANGLE ? { rectRadius: o.r === undefined ? Math.min(0.1, h / 2) : o.r } : {};
  s.addText(d.runs(text, { size: o.size || 9, color: o.color || C.ink, bold: o.bold, boldColor: o.boldColor, face: o.face }), {
    shape, ...rr,
    x, y, w, h, fill: { color: o.fill || 'FFFFFF', transparency: o.transparency || 0 },
    line: { color: o.line || C.line, width: o.lineW === undefined ? 1 : o.lineW, dashType: o.dash ? 'dash' : 'solid' },
    align: o.align || 'center', valign: 'middle', margin: o.margin === undefined ? 2 : o.margin, lineSpacingMultiple: 0.92,
    shadow: o.shadow ? d.shadow() : undefined,
  });
}
const arrow = (s, x1, y1, x2, y2, o = {}) => d.seg(s, x1, y1, x2, y2, { arrow: true, ...o });
function chip(s, x, y, text, kind, o = {}) {
  const fills = { curang: [C.pink, 'FFFFFF'], normal: [C.blueDark, 'FFFFFF'], dark: [C.navy, 'FFFFFF'], light: ['FFFFFF', C.ink], soft: [C.pinkSoft, C.pinkDark] };
  const [fill, color] = fills[kind] || fills.dark;
  const w = o.w || 0.18 + text.length * (o.size || 8.5) * 0.0098;
  node(s, x, y, w, o.h || 0.24, text, { fill, color, line: fill === 'FFFFFF' ? C.line : fill, size: o.size || 8.5, bold: true, r: 0.12, transparency: o.transparency });
  return w;
}
function numBadge(s, x, y, n, size = 0.42, o = {}) {
  s.addText(String(n), { shape: SH.OVAL, x, y, w: size, h: size, fill: { color: o.fill || C.pink }, line: { color: o.line || 'FFFFFF', width: o.lineW || 1.5 },
    align: 'center', valign: 'middle', margin: 0, fontFace: d.HEAD, fontSize: o.size || 13, bold: true, color: o.color || 'FFFFFF' });
}
/** White card with a number badge and "**Lead.** rest" text. */
function stepCard(s, x, y, w, h, n, text, o = {}) {
  d.card(s, x, y, w, h);
  numBadge(s, x + 0.18, o.center ? y + h / 2 - 0.2 : y + 0.16, n, 0.4, { size: 12, fill: o.badge || C.navy });
  const top = o.valign === 'top';
  s.addText(d.runs(text, { size: o.size || 14, color: C.body, boldColor: o.boldColor || (o.hi === false ? undefined : C.pinkDark) }), { x: x + 0.72, y: top ? y + 0.2 : y + 0.1, w: w - 0.9, h: top ? h - 0.3 : h - 0.2, margin: 0, valign: o.valign || 'middle', lineSpacingMultiple: 1.08 });
}
/** Heading inside a card: icon + bold title. */
function cardTitle(s, x, y, w, text, icon, o = {}) {  // card heading, 16pt everywhere
  if (icon) d.icon(s, icon, x, y + 0.04, 0.3, o.dark ? 'pinkOnDark' : 'pinkDark');
  s.addText(text, { x: x + (icon ? 0.4 : 0), y, w: w - (icon ? 0.4 : 0), h: 0.38, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: o.size || 16, bold: true, color: o.dark ? 'FFFFFF' : C.navy });
}
async function textCard(s, x, y, w, h, title, icon, body, o = {}) {
  if (o.dark) await d.darkCard(s, x, y, w, h); else d.card(s, x, y, w, h, { fill: o.fill, line: o.line });
  cardTitle(s, x + 0.22, y + 0.16, w - 0.44, title, icon, { dark: o.dark });
  const list = Array.isArray(body) ? body : [body];
  const hi = o.dark ? undefined : C.pinkDark;  // highlighted words: pink on light cards, light pink on dark cards
  if (o.bullet) { numList(s, x + 0.24, y + 0.64, w - 0.48, list, { size: o.size || 14, dark: o.dark, gap: o.gap === undefined ? undefined : o.gap / 72, H: h - 0.64 - 0.14 }); return; }
  s.addText(d.paras(list, { size: o.size || 14, color: o.dark ? 'FFFFFF' : C.body, dark: o.dark, boldColor: hi, gap: o.gap === undefined ? 6 : o.gap }),
    { x: x + 0.24, y: y + 0.62, w: w - 0.48, h: h - 0.76, margin: 0, valign: o.valign || 'top', lineSpacingMultiple: 1.06 });
}
/** List with small numbered pink circles instead of bullet dots; each item box is sized from its estimated line count. */
function numList(s, x, y, w, items, o = {}) {
  const size = o.size || 14, dia = Math.max(0.22, size * 0.021), tx = x + dia + 0.12, tw = w - dia - 0.12;
  const lineH = size * 1.2 * 1.06 / 72;
  let cy = y;
  const slot = o.H ? (o.H - (o.gap === undefined ? 0.1 : o.gap) * (items.length - 1)) / items.length : 0;
  items.forEach((it, i) => {
    const h = o.H ? slot : textLines(it, size, tw - 0.02) * lineH + 0.02;
    s.addText(String(i + 1), { shape: SH.OVAL, x, y: o.H ? cy + (slot - dia) / 2 : cy + (lineH - dia) / 2, w: dia, h: dia, fill: { color: C.pink }, line: { color: C.pink, width: 0 },
      align: 'center', valign: 'middle', margin: 0, fontFace: d.HEAD, fontSize: Math.round(size * 0.8), bold: true, color: 'FFFFFF' });
    s.addText(d.runs(it, { size, color: o.dark ? 'FFFFFF' : C.body, dark: o.dark, boldColor: o.dark ? undefined : C.pinkDark }), { x: tx, y: cy, w: tw, h, margin: 0, valign: o.H ? 'middle' : 'top', lineSpacingMultiple: 1.06 });
    cy += h + (o.gap === undefined ? 0.1 : o.gap);
  });
  return cy - y;
}
function frame(s, file, x, y, w, h, o = {}) { d.image(s, file, x, y, w, h, { line: o.line, lineW: o.lineW, shadow: o.shadow }); }
function label(s, x, y, w, h, text, o = {}) {
  s.addText(d.runs(text, { size: o.size || 9, color: o.color || C.dim, bold: o.bold, boldColor: o.boldColor }), { x, y, w, h, margin: 0, align: o.align || 'center', valign: o.valign || 'middle', lineSpacingMultiple: 0.95, rotate: o.rotate });
}

/** Image scaled to width w with its own aspect ratio; returns the height used. */
async function imgW(s, file, x, y, w) {
  const m = await sharp(file).metadata();
  const h = w * m.height / m.width;
  s.addImage({ path: file, x, y, w, h });
  return h;
}

// ------------------------------------------------------------------ 1. cover
async function slideCover() {
  const s = pres.addSlide(); d.state.page += 1;
  s.background = { path: F('cover_bg.jpg') };
  s.addImage({ path: F('dataslayer_logo.png'), x: 0.68, y: 0.5, w: 0.7, h: 0.7 });
  s.addText('Data Slayer 4.0', { x: 1.48, y: 0.55, w: 4.5, h: 0.6, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 16, bold: true, color: 'FFFFFF' });
  s.addText('HONEST', { x: 0.62, y: 1.55, w: 7.2, h: 1.45, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 92, bold: true, color: C.pinkOnDark, charSpacing: 3 });
  await d.gradRect(s, 0.7, 3.08, 2.6, 0.06, 0.03, C.pink, C.blue, 'h');
  const words = [['H', 'ybrid '], ['O', 'ptical-flow, pose and vision '], ['N', 'etwork '], ['E', 'nsemble with '], ['S', 'equence '], ['T', 'ransformers']];
  s.addText(words.flatMap(([a, b]) => [{ text: a, options: { color: C.pinkOnDark, bold: true } }, { text: b, options: { color: 'FFFFFF' } }]),
    { x: 0.7, y: 3.25, w: 6.4, h: 0.78, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 17 });
  s.addText('Sistem deteksi kecurangan berbasis video sebagai alat bantu pengawas', { x: 0.7, y: 4.12, w: 6.0, h: 0.72, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 15, color: 'DCD6F2' });
  s.addText([{ text: 'Presented by ', options: { color: 'DCD6F2' } }, { text: 'Owen Suka CP', options: { color: 'FFFFFF', bold: true } }],
    { x: 0.7, y: 4.98, w: 6, h: 0.4, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 14 });
  // bottom band with members
  s.addShape(SH.RECTANGLE, { x: 0, y: 6.25, w: 13.333, h: 1.25, fill: { color: '120F38', transparency: 22 }, line: { color: '120F38', width: 0 } });
  await d.gradRect(s, 0, 6.25, 13.333, 0.015, 0, C.pink, C.blue, 'h');
  const members = [['leonard', 'Leonard Arif S.'], ['fayadh', 'Hasri Fayadh M.'], ['owen', 'Steven Owen L.']];
  members.forEach(([photo, name], i) => {
    const x = 0.7 + i * 2.75;
    s.addImage({ path: F(`members/${photo}.jpg`), x, y: 6.5, w: 0.72, h: 0.72, rounding: true });
    s.addShape(SH.OVAL, { x, y: 6.5, w: 0.72, h: 0.72, fill: { color: 'FFFFFF', transparency: 100 }, line: { color: i === 1 ? C.blue : C.pink, width: 1 } });
    s.addText(name, { x: x + 0.85, y: 6.5, w: 1.85, h: 0.72, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 13, bold: true, color: 'FFFFFF' });
  });
  s.addText('Institut Teknologi Bandung', { x: 8.9, y: 6.5, w: 3.83, h: 0.72, margin: 0, align: 'right', valign: 'middle', fontFace: d.HEAD, fontSize: 15, bold: true, color: C.pinkOnDark });
}

// ------------------------------------------------------------------ 2. problem
async function slideProblem() {
  const s = await d.content('Problem', 'Kecurangan ujian masih terjadi dan pengawasan manual sulit menangkap semuanya, sehingga diperlukan alat bantu deteksi otomatis', NAV.latar);
  // masalah utama
  await d.darkCard(s, 0.6, 1.55, 3.0, 4.03);
  cardTitle(s, 0.82, 1.72, 2.6, 'Masalah utama', 'LuTriangleAlert', { dark: true });
  s.addText([
    { text: '126', options: { fontFace: d.HEAD, fontSize: 50, bold: true, color: C.pinkOnDark, breakLine: true } },
    { text: 'kasus kecurangan terverifikasi pada UN SMA/SMK/MA 2019', options: { fontFace: d.HEAD, fontSize: 16, bold: true, color: 'FFFFFF' } },
  ], { x: 0.84, y: 2.2, w: 2.6, h: 1.85, margin: 0, valign: 'top', lineSpacingMultiple: 0.95 });
  s.addText('Kecurangan masih menjadi tantangan dalam menjaga integritas penilaian pendidikan.', { x: 0.84, y: 4.12, w: 2.58, h: 1.3, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 13, color: 'DCD6F2' });
  // masalah turunan
  s.addText('Masalah turunan', { x: 3.82, y: 1.5, w: 3, h: 0.34, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 16, bold: true, color: C.navy });
  await d.gradRect(s, 6.35, 1.665, 6.38, 0.025, 0, C.pinkLine, C.blueLine, 'h');
  const cards = [
    ['card_p1.jpg', 'Nilai tidak lagi mencerminkan kemampuan.', 'Peserta yang curang mendapat nilai yang tidak sesuai kemampuannya, sehingga peserta jujur dirugikan.',
      'Hasil ujian menjadi tidak adil dan menghambat tercapainya SDG 4 yaitu pendidikan yang berkualitas, inklusif, dan merata.'],
    ['card_p2.jpg', 'Pengawas terbatas, gerakan curang singkat.', 'Satu pengawas harus memperhatikan banyak peserta sekaligus. Gerakan curang hanya berlangsung beberapa detik, sehingga mudah terlewat.',
      'Kecurangan dapat lolos tanpa tercatat, sehingga integritas ujian sulit dijaga.'],
    ['card_p3.jpg', 'Ringan di semua perangkat', 'Teknologi deteksi semakin berat, sedangkan laptop guru beragam, dari spesifikasi rendah sampai tinggi.',
      'Sistem yang berat hanya bisa dipakai sekolah dengan perangkat bagus, sehingga manfaatnya tidak merata.'],
  ];
  const cw = 2.9, gap = 0.115, y0 = 1.92, ch = 3.66;
  cards.forEach(([img, head, desc, dampak], i) => {
    const x = 3.82 + i * (cw + gap);
    d.card(s, x, y0, cw, ch);
    const pw = cw - 0.16, ph = 0.62;
    s.addImage({ path: F(img), x: x + 0.08, y: y0 + 0.08, w: pw, h: ph, sizing: { type: 'cover', w: pw, h: ph } });
    numBadge(s, x + 0.16, y0 + 0.08 + ph - 0.21, i + 1, 0.42, { size: 12 });  // badge sits on the photo edge
    s.addText(head, { x: x + 0.18, y: y0 + ph + 0.27, w: cw - 0.34, h: 0.5, margin: 0, valign: 'top', fontFace: d.HEAD, fontSize: 11.5, bold: true, color: C.navy });
    s.addText(desc, { x: x + 0.18, y: y0 + ph + 0.8, w: cw - 0.34, h: 1.2, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 11.5, color: C.body, lineSpacingMultiple: 1.0 });
    node(s, x + 0.12, y0 + ch - 1.02, cw - 0.24, 0.92, '', { fill: C.pinkSoft, line: C.pinkLine, r: 0.08 });
    s.addText([{ text: 'Dampak: ', options: { bold: true, color: C.pinkDark } }, { text: dampak, options: { color: C.ink } }],
      { x: x + 0.2, y: y0 + ch - 1.0, w: cw - 0.4, h: 0.88, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 10, lineSpacingMultiple: 0.95 });
  });
  // problem statement
  await d.gradRect(s, 0.6, 5.72, 12.133, 0.92, 0.14, 'FBE3F1', 'E2EEFC', 'h');
  s.addShape(SH.ROUNDED_RECTANGLE, { x: 0.6, y: 5.72, w: 12.133, h: 0.92, rectRadius: 0.14, fill: { color: 'FFFFFF', transparency: 100 }, line: { color: 'E6B9D8', width: 1.25 } });
  d.icon(s, 'LuSearch', 0.86, 5.95, 0.46, 'pinkDark');
  s.addText([
    { text: 'Problem statement', options: { fontFace: d.HEAD, fontSize: 12, bold: true, color: C.pinkDark, breakLine: true } },
    { text: 'Bagaimana membangun sistem yang dapat mendeteksi kecurangan ujian secara otomatis dari video, ringan dijalankan di berbagai perangkat, dan membantu pengawas menjaga nilai ujian tetap adil?', options: { fontFace: d.BODY, fontSize: 14, bold: true, color: C.navy } },
  ], { x: 1.5, y: 5.74, w: 11.05, h: 0.88, margin: 0, valign: 'middle', lineSpacingMultiple: 1.0 });
  s.addText('Sumber: Kemendikbud (2019), Data Slayer 4.0 (2026)', { x: 0.6, y: 6.7, w: 8, h: 0.26, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 10.5, color: C.gray });
}

// ------------------------------------------------------------------ 3. tujuan
async function slideGoal() {
  const s = await d.content('Tujuan', 'Membangun sistem deteksi kecurangan berbasis video sebagai alat bantu pengawas', NAV.latar);
  await d.darkCard(s, 0.6, 1.58, 12.133, 1.28);
  d.icon(s, 'LuTarget', 0.92, 1.88, 0.62, 'pinkOnDark');
  s.addText([
    { text: 'Tujuan utama', options: { fontFace: d.HEAD, fontSize: 15, bold: true, color: C.pinkOnDark, breakLine: true } },
    { text: 'Membangun sistem yang dapat membedakan perilaku curang dan perilaku normal peserta ujian dari video secara akurat dan ringan.', options: { fontFace: d.BODY, fontSize: 17, bold: true, color: 'FFFFFF' } },
  ], { x: 1.8, y: 1.66, w: 10.7, h: 1.12, margin: 0, valign: 'middle' });
  // "agar" connector
  const cw = 3.93, gap = 0.17, y0 = 3.78, ch = 2.95;
  const centers = [0, 1, 2].map((i) => 0.6 + i * (cw + gap) + cw / 2);
  d.seg(s, 6.667, 2.86, 6.667, 3.12, { color: 'A79FCB', width: 1.5 });
  d.seg(s, centers[0], 3.47, centers[2], 3.47, { color: 'A79FCB', width: 1.5 });
  centers.forEach((cx) => arrow(s, cx, 3.47, cx, y0 - 0.02, { color: 'A79FCB', width: 1.5 }));
  node(s, 6.267, 3.12, 0.8, 0.34, 'agar', { fill: C.pinkSoft, line: C.pinkLine, color: C.pinkDark, bold: true, size: 11, r: 0.17 });
  const goals = [
    ['LuScale', 'Menjaga nilai tetap adil', 'Model menangkap kecurangan dengan tepat dan sedikit salah menandai peserta jujur, sehingga nilai ujian mencerminkan kemampuan peserta sendiri.'],
    ['LuScanEye', 'Membantu pengawas secara langsung', 'Sistem melihat video ujian per peserta dan menandai waktu yang perlu diperiksa, sehingga pengawas cukup melihat bagian tersebut.'],
    ['LuMonitorSmartphone', 'Bisa dipakai di semua perangkat', 'Sistem tetap lancar dijalankan di laptop berspesifikasi rendah maupun tinggi, sehingga semua guru bisa menggunakan sistem dengan perangkat yang mereka miliki.'],
  ];
  goals.forEach(([icon, head, text], i) => {
    const x = 0.6 + i * (cw + gap);
    d.card(s, x, y0, cw, ch);
    numBadge(s, x + 0.25, y0 + 0.25, i + 1, 0.5, { size: 15 });
    d.icon(s, icon, x + cw - 0.75, y0 + 0.27, 0.46, 'blue');
    s.addText(head, { x: x + 0.25, y: y0 + 0.85, w: cw - 0.5, h: 0.6, margin: 0, valign: 'top', fontFace: d.HEAD, fontSize: 16, bold: true, color: C.navy });
    s.addText(text, { x: x + 0.25, y: y0 + 1.5, w: cw - 0.5, h: 1.4, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 13.5, color: C.body, lineSpacingMultiple: 1.04 });
  });
}

// ------------------------------------------------------------------ 4. CRISP-DM
async function slideCrisp() {
  const s = await d.content('Cross-Industry Standard Process for Data Mining', 'Menggunakan CRISP-DM sebagai metodologi utama', null, null, 'Workflow');
  const phases = [
    ['LuBriefcase', 'Business Understanding', ['Masalah', 'Tujuan sistem']],
    ['LuDatabase', 'Data Understanding', ['Bentuk dan struktur data', 'Exploratory Data Analysis']],
    ['LuScissors', 'Data Preparation', ['Pemotongan dan pelabelan klip', 'Penyamaan format frame', 'Augmentasi gambar', 'Skema validasi']],
    ['LuCpu', 'Modeling', ['Arsitektur model', 'Konfigurasi model', 'Benchmarking']],
    ['LuChartColumn', 'Evaluation', ['Analisis kesalahan model']],
    ['LuRocket', 'Deployment', ['Alur kerja sistem', 'Tech stack', 'Demo']],
  ];
  const gap = 0.2, w = (12.133 - 5 * gap) / 6, y0 = 1.75, hh = 1.5, bh = 3.55;
  for (let i = 0; i < phases.length; i++) {
    const [icon, name, items] = phases[i];
    const x = 0.6 + i * (w + gap);
    d.card(s, x, y0, w, hh + bh);
    await d.gradRect(s, x, y0, w, hh, 0.14, i % 2 ? C.navy2 : C.navy, i % 2 ? C.navy : C.navy2, 'diag');
    s.addShape(SH.RECTANGLE, { x, y: y0 + hh - 0.16, w, h: 0.16, fill: { color: i % 2 ? '3C3380' : '3A3381' }, line: { color: '3A3381', width: 0 } });
    s.addText('0' + (i + 1), { x: x + 0.16, y: y0 + 0.14, w: 0.6, h: 0.32, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 13, bold: true, color: C.pinkOnDark });
    d.icon(s, icon, x + w - 0.56, y0 + 0.14, 0.38, 'white');
    s.addText(name, { x: x + 0.16, y: y0 + 0.6, w: w - 0.3, h: 0.78, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 13, bold: true, color: 'FFFFFF' });
    s.addText('0' + (i + 1), { x: x + 0.1, y: y0 + hh + bh - 1.0, w: w - 0.2, h: 0.9, margin: 0, align: 'right', valign: 'bottom', fontFace: d.HEAD, fontSize: 48, bold: true, color: 'EFEAF8' });
    let cy = y0 + hh + 0.22;
    for (const it of items) {
      const ch = 0.18 + wrapLines(it, 13) * 0.2;
      s.addShape(SH.ROUNDED_RECTANGLE, { x: x + 0.12, y: cy, w: w - 0.24, h: ch, rectRadius: 0.08, fill: { color: C.soft }, line: { color: C.line, width: 0.75 } });
      s.addShape(SH.OVAL, { x: x + 0.2, y: cy + ch / 2 - 0.12, w: 0.24, h: 0.24, fill: { color: C.pink }, line: { color: C.pink, width: 0 } });
      d.icon(s, 'LuCheck', x + 0.245, cy + ch / 2 - 0.075, 0.15, 'white');
      s.addText(it, { x: x + 0.52, y: cy, w: w - 0.68, h: ch, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 11.5, color: C.ink, lineSpacingMultiple: 0.98 });
      cy += ch + 0.1;
    }
    if (i < phases.length - 1) node(s, x + w - 0.04, y0 + hh / 2 - 0.14, 0.28, 0.28, '', { shape: SH.OVAL, fill: C.pink, line: 'FFFFFF', lineW: 1.5 });
    if (i < phases.length - 1) d.icon(s, 'LuArrowRight', x + w + 0.02, y0 + hh / 2 - 0.08, 0.16, 'white');
  }
}

// ------------------------------------------------------------------ 5. data
async function slideData() {
  const s = await d.content('Bentuk dan Struktur Data', 'Data latih berupa video panjang per peserta, sedangkan data uji berupa potongan 1 detik', NAV.data);
  await textCard(s, 0.6, 1.55, 3.9, 2.45, 'Data latih', 'LuVideo', [
    '**416** video 30fps dari **26** peserta, direkam dengan kamera front dan side',
    'Setiap peserta memperagakan **8** aksi, yaitu **4** aksi curang dan **4** aksi normal',
    'Durasi tiap video **14** sampai **19** detik, resolusi **1280×720**'], { bullet: true, size: 11.5, gap: 4 });
  await textCard(s, 0.6, 4.13, 3.9, 1.85, 'Data uji', 'LuFilm', [
    '**1.515** potongan video berisi **30** frame **(1\u00A0detik)**, resolusi **640×360**',
    'Setiap potongan diberi label **0 (normal)** atau **1 (curang)**, dinilai dengan F1-Macro'], { bullet: true, size: 11.5, gap: 4 });
  // donut 208 / 208
  d.card(s, 0.6, 6.11, 3.9, 0.81);
  s.addChart(pres.charts.DOUGHNUT, [{ name: 'Video latih', labels: ['Curang', 'Normal'], values: [208, 208] }], {
    x: 0.75, y: 6.13, w: 0.78, h: 0.78, holeSize: 58, chartColors: [C.pink, C.blue], showLegend: false, showValue: false, showPercent: false, showLabel: false,
    dataBorder: { pt: 1.5, color: 'FFFFFF' },
  });
  s.addText([
    { text: '208', options: { fontFace: d.HEAD, fontSize: 16, bold: true, color: C.pinkDark } }, { text: '  video curang', options: { fontSize: 12, color: C.body, breakLine: true } },
    { text: '208', options: { fontFace: d.HEAD, fontSize: 16, bold: true, color: C.blueDark } }, { text: '  video normal', options: { fontSize: 12, color: C.body } },
  ], { x: 1.75, y: 6.13, w: 2.6, h: 0.78, margin: 0, valign: 'middle', fontFace: d.BODY });
  // frames: front, side, test
  d.card(s, 4.68, 1.55, 3.95, 5.37);
  const rows = [['data_front.jpg', '**Kamera front**', '1280×720'], ['data_side.jpg', '**Kamera side**', '1280×720'], ['data_test.jpg', '**Data uji**', '640×360']];
  rows.forEach(([img, name, res], i) => {
    const y = 1.72 + i * 1.73, w = 2.72, h = w * 9 / 16;
    frame(s, F(img), 4.86, y, w, h);
    s.addText(d.runs(name, { size: 12, color: C.navy }), { x: 7.68, y: y + 0.12, w: 0.92, h: 0.62, margin: 0, valign: 'top', lineSpacingMultiple: 0.95 });
    label(s, 7.68, y + 0.82, 0.92, 0.28, res, { size: 11, color: C.dim, align: 'left' });
  });
  // 8 aksi
  d.table(s, 8.8, 1.55, [1.965, 1.965], [
    [{ text: 'Aksi curang', align: 'center' }, { text: 'Aksi normal', align: 'center' }],
    ['Looking Under the Desk', 'Checking Smartwatch'], ['Reading Hidden Notes', 'Looking Around'], ['Repeated Peeking', 'Thinking'], ['Using Smartwatch', 'Writing Answers'],
  ], { size: 11.5, rowH: 0.42 });
  s.addShape(SH.RECTANGLE, { x: 8.8, y: 1.55, w: 1.965, h: 0.42, fill: { color: C.pinkDark }, line: { color: C.pinkDark, width: 0 } });
  s.addText('Aksi curang', { x: 8.8, y: 1.55, w: 1.965, h: 0.42, margin: 0, align: 'center', valign: 'middle', fontFace: d.BODY, fontSize: 11.5, bold: true, color: 'FFFFFF' });
  s.addShape(SH.RECTANGLE, { x: 10.765, y: 1.55, w: 1.965, h: 0.42, fill: { color: C.blueDark }, line: { color: C.blueDark, width: 0 } });
  s.addText('Aksi normal', { x: 10.765, y: 1.55, w: 1.965, h: 0.42, margin: 0, align: 'center', valign: 'middle', fontFace: d.BODY, fontSize: 11.5, bold: true, color: 'FFFFFF' });
  // F1-Macro
  d.card(s, 8.8, 3.88, 3.93, 3.04);
  s.addImage({ path: FIG('f1_macro_formula.png'), x: 9.68, y: 3.98, w: 2.17, h: 1.64 });
  s.addText(d.runs('**F1-Macro** merata-ratakan F1 **setiap kelas**, sehingga model harus bagus di **setiap kelas**.', { size: 15, color: C.body, boldColor: C.pinkDark }),
    { x: 9.0, y: 5.62, w: 3.55, h: 1.25, margin: 0, valign: 'middle', lineSpacingMultiple: 1.04 });
}

// ------------------------------------------------------------------ EDA helpers
async function findingCards(s, temuan, insight, o = {}) {
  const x = 8.78, w = 3.95;
  const y1 = o.y1 || 1.55, h1 = o.h1 || 2.55, h2 = o.h2 || 2.45;
  await textCard(s, x, y1, w, h1, 'Temuan', 'LuSearch', temuan, { size: o.size || 14, bullet: Array.isArray(temuan) && temuan.length > 1, gap: 8 });
  await textCard(s, x, y1 + h1 + 0.15, w, h2, 'Insight', 'LuLightbulb', insight, { dark: true, size: o.size || 14 });
}

// ------------------------------------------------------------------ 6. EDA 1
async function slideEda1() {
  const s = await d.content('Exploratory Data Analysis', 'Beberapa aksi curang dan normal terlihat hampir sama', NAV.data);
  const pairs = [
    [['act_front_Using_Smartwatch.jpg', 'Using Smartwatch', 'curang'], ['act_front_Checking_Smartwatch.jpg', 'Checking Smartwatch', 'normal']],
    [['act_front_Repeated_Peeking.jpg', 'Repeated Peeking', 'curang'], ['act_front_Looking_Around.jpg', 'Looking Around', 'normal']],
  ];
  const w = 3.88, h = w * 9 / 16;
  pairs.forEach((pair, r) => {
    const y = 1.6 + r * (h + 0.32);
    pair.forEach(([img, name, kind], c) => {
      const x = 0.6 + c * (w + 0.18);
      frame(s, F(img), x, y, w, h, { shadow: true });
      chip(s, x + 0.1, y + 0.1, kind === 'curang' ? 'Curang' : 'Normal', kind);
      node(s, x + 0.1, y + h - 0.42, 0.3 + name.length * 0.1, 0.32, name, { fill: 'FFFFFF', line: 'FFFFFF', size: 11.5, bold: true, color: C.navy, r: 0.1, transparency: 8 });
    });
    node(s, 0.6 + w - 0.14, y + h / 2 - 0.23, 0.46, 0.46, 'vs', { shape: SH.OVAL, fill: C.navy, line: 'FFFFFF', lineW: 2, color: 'FFFFFF', bold: true, size: 11 });
  });
  await findingCards(s,
    'Di kedua pasangan, **posisi tubuh dan arah pandang peserta hampir sama**. Peserta sama-sama melihat ke pergelangan tangan, atau sama-sama menoleh ke samping.',
    'Satu frame saja kurang untuk membedakan aksi ini, sehingga gerakan kepala dan tangan dari waktu ke waktu perlu diperhatikan.',
    { h1: 2.65, h2: 2.2, size: 15 });
}

// ------------------------------------------------------------------ 7. EDA 2
async function slideEda2() {
  const s = await d.content('Exploratory Data Analysis', 'Video curang tidak berisi kecurangan dari awal sampai akhir', NAV.data);
  const start = 6.75, dur = 14.93;
  const secs = [1, 3, 5, 8, 9, 10];
  const w = 2.56, h = w * 9 / 16;
  secs.forEach((sec, i) => {
    const r = Math.floor(i / 3), c = i % 3;
    const x = 0.6 + c * (w + 0.1), y = 1.58 + r * (h + 0.16);
    const cheat = sec >= start;
    frame(s, F(`strip_${sec}.jpg`), x, y, w, h, { line: cheat ? C.pink : C.blueLine, lineW: cheat ? 2 : 1 });
    chip(s, x + 0.08, y + 0.08, `Detik ${sec}`, 'light');
    chip(s, x + w - (cheat ? 1.06 : 0.8), y + h - 0.32, cheat ? 'Aksi curang' : 'Menulis', cheat ? 'curang' : 'normal');
  });
  // timeline: the shown seconds are marked on the axis under the bar
  const tx = 0.95, tw = 7.35, sc = tw / 15;
  d.card(s, 0.6, 4.95, 7.98, 1.95);
  const by = 5.38, bh = 0.46;
  node(s, tx, by, start * sc, bh, 'Menulis', { fill: C.blueSoft, line: C.blueLine, color: C.blueDark, bold: true, size: 13, r: 0.06 });
  node(s, tx + start * sc, by, (dur - start) * sc, bh, 'Aksi curang', { fill: C.pinkSoft, line: C.pinkLine, color: C.pinkDark, bold: true, size: 13, r: 0.06 });
  d.seg(s, tx + start * sc, by - 0.14, tx + start * sc, by + bh + 0.08, { color: C.pinkDark, width: 2 });
  label(s, tx + start * sc - 1.0, by - 0.38, 2.0, 0.24, 'Waktu mulai aksi', { size: 11, bold: true, color: C.pinkDark });
  const ay = by + bh + 0.32;
  d.seg(s, tx, ay, tx + 15 * sc, ay, { color: 'B8B2D3', width: 1 });
  [0, ...secs, 15].forEach((t) => {
    const shown = secs.includes(t);
    s.addShape(SH.OVAL, { x: tx + t * sc - 0.05, y: ay - 0.05, w: 0.1, h: 0.1, fill: { color: shown ? (t >= start ? C.pink : C.blueDark) : 'B8B2D3' }, line: { color: 'FFFFFF', width: 0.75 } });
    const txt = t === 15 ? '15 detik' : String(t);
    const lw = t === 15 ? 0.8 : 0.4;
    label(s, t === 15 ? tx + t * sc - lw + 0.1 : tx + t * sc - lw / 2, ay + 0.08, lw, 0.24, txt, { size: 10.5, bold: shown, color: shown ? C.navy : C.dim, align: t === 15 ? 'right' : 'center' });
  });
  await findingCards(s,
    'Di video curang, peserta menulis dulu seperti peserta normal, baru kemudian melakukan aksi curang. **Video dilabelkan “cheat” padahal hanya terjadi di sebagian video.**',
    'Label dari nama folder belum cukup, sehingga perlu diketahui kapan aksi curang dimulai di setiap video.',
    { h1: 3.2, h2: 2.0, size: 15 });
}

// ------------------------------------------------------------------ 8. EDA 3
async function slideEda3() {
  const s = await d.content('Exploratory Data Analysis', 'Kamera side lebih sulit dibaca dan aksinya muncul lebih lambat', NAV.data);
  const lx = 0.6, gx = 1.2, iw = 1.77, ih = iw * 9 / 16, gap = 0.06;
  const acts = [['Using_Smartwatch', 'Using Smartwatch'], ['Checking_Smartwatch', 'Checking Smartwatch'], ['Repeated_Peeking', 'Repeated Peeking'], ['Looking_Around', 'Looking Around']];
  // visual 1
  acts.forEach(([, name], c) => label(s, gx + c * (iw + gap), 1.5, iw, 0.28, name, { size: 10.5, bold: true, color: C.navy }));
  ['front', 'side'].forEach((cam, r) => {
    const y = 1.8 + r * (ih + gap);
    chip(s, lx, y + ih / 2 - 0.13, cam === 'front' ? 'Front' : 'Side', cam === 'front' ? 'dark' : 'soft', { w: 0.52, h: 0.26 });
    acts.forEach(([key], c) => frame(s, F(`act_${cam}_${key}.jpg`), gx + c * (iw + gap), y, iw, ih));
  });
  // visual 2
  const ts = ['4_75', '5_25', '5_75', '6_25'];
  const y2 = 1.8 + 2 * (ih + gap) + 0.3;
  label(s, lx, y2 - 0.02, 0.6, 0.28, '**Detik**', { size: 10.5, boldColor: C.navy });
  ts.forEach((t, c) => label(s, gx + c * (iw + gap), y2 - 0.02, iw, 0.28, t.replace('_', ','), { size: 10.5, bold: true, color: C.navy }));
  ['front', 'side'].forEach((cam, r) => {
    const y = y2 + 0.3 + r * (ih + gap);
    chip(s, lx, y + ih / 2 - 0.13, cam === 'front' ? 'Front' : 'Side', cam === 'front' ? 'dark' : 'soft', { w: 0.52, h: 0.26 });
    ts.forEach((t, c) => frame(s, F(`delay_${cam}_${t}.jpg`), gx + c * (iw + gap), y, iw, ih, { line: cam === 'front' && c >= 0 ? C.line : C.line }));
  });
  s.addShape(SH.LINE, { x: lx, y: y2 - 0.14, w: 7.95, h: 0, line: { color: C.line, width: 1, dashType: 'dash' } });
  await findingCards(s, [
    'Di kamera front, wajah, arah pandang, dan kedua tangan terlihat jelas. **Di kamera side, wajah hanya terlihat dari samping dan satu tangan tertutup badan**, sehingga keempat aksi terlihat hampir sama.',
    'Pada detik yang sama, aksi sudah terlihat di kamera front tetapi **belum terlihat di kamera side**.'],
  'Model perlu tetap tepat di kedua sudut kamera, dan waktu mulai aksi di kamera side perlu dihitung terpisah dari kamera front.',
  { h1: 3.5, h2: 1.7, size: 12.5 });
}

// ------------------------------------------------------------------ 9. Rangkuman EDA
async function slideEdaSummary() {
  const s = await d.content('Rangkuman EDA', 'Berdasarkan EDA yang telah dilakukan, berikut kesimpulan hasilnya', NAV.data);
  const items = [
    ['act_front_Repeated_Peeking.jpg', 'Terdapat aksi curang dan normal yang terlihat mirip', 'Model perlu **belajar 8 aksi secara terpisah** dan membaca gerakan kepala serta tangan dari frame ke frame.'],
    ['strip_8.jpg', 'Kecurangan hanya terjadi di sebagian video', '**Waktu mulai aksi perlu ditandai** di setiap video curang, supaya label bisa diberikan per detik.'],
    ['act_side_Checking_Smartwatch.jpg', 'Kamera side lebih sulit dibaca dan aksinya muncul lebih lambat', '**Waktu mulai di kamera side perlu disesuaikan**, **gambar latih perlu divariasikan**, dan model perlu diuji pada peserta yang tidak ikut dilatih.'],
  ];
  const cw = 3.93, gap = 0.17;
  items.forEach(([img, head, text], i) => {
    const x = 0.6 + i * (cw + gap), y = 1.62;
    d.card(s, x, y, cw, 5.25);
    const pw = cw - 0.2, ph = pw * 9 / 16;
    s.addImage({ path: F(img), x: x + 0.1, y: y + 0.1, w: pw, h: ph, sizing: { type: 'cover', w: pw, h: ph } });
    numBadge(s, x + 0.22, y + 0.1 + ph - 0.27, i + 1, 0.54, { size: 16 });
    s.addText(head, { x: x + 0.24, y: y + ph + 0.42, w: cw - 0.48, h: 0.78, margin: 0, valign: 'top', fontFace: d.HEAD, fontSize: 16, bold: true, color: C.navy });
    s.addShape(SH.LINE, { x: x + 0.24, y: y + ph + 1.3, w: 0.8, h: 0, line: { color: C.pink, width: 2.5 } });
    s.addText(d.runs(text, { size: 14.5, color: C.body, boldColor: C.pinkDark }), { x: x + 0.24, y: y + ph + 1.45, w: cw - 0.48, h: 1.6, margin: 0, valign: 'top', lineSpacingMultiple: 1.06 });
  });
}

// ------------------------------------------------------------------ 10. preprocessing: clips and labels
async function slideClips() {
  const s = await d.content('Preprocessing Data', 'Pemotongan dan pelabelan klip', NAV.prep);
  const steps = [
    ['**Video dipotong per detik menjadi klip 30 frame.** Data uji berupa potongan 1 detik, sehingga data latih dipotong dengan ukuran yang sama agar model belajar dari bentuk data yang sama.', 1.05],
    ['**Waktu mulai aksi ditandai di setiap video curang.** Kecurangan baru dimulai di tengah video, sehingga waktu mulainya ditandai untuk memisahkan bagian menulis dan bagian curang.', 1.05],
    ['**Waktu mulai di kamera side disesuaikan.** Aksi di kamera side muncul lebih lambat, sehingga waktu mulainya digeser agar label setiap detik sesuai dengan yang terlihat.', 1.05],
    ['**Setiap detik diberi label aksi yang sedang terjadi.** Dari label ini dibuat dua versi 8 aksi dan 2 kelas (curang atau normal). Model belajar membedakan setiap aksi, termasuk yang mirip, lalu peluang keempat aksi curang dijumlahkan menjadi peluang curang.', 1.55],
  ];
  const totalH = 5.0 - 0.1 * (steps.length - 1);
  let fs = 14;
  const need = (f) => steps.map(([t]) => textLines(t, f, 6.05 - 0.9 - 0.02) * f * 1.2 * 1.08 / 72 + 0.3);
  while (fs > 11 && need(fs).reduce((a, b) => a + b, 0) > totalH) fs -= 0.5;
  const base = need(fs), k = totalH / base.reduce((a, b) => a + b, 0);
  let y = 1.55;
  steps.forEach(([t], i) => { const h = base[i] * k; stepCard(s, 0.6, y, 6.05, h, i + 1, t, { size: fs, center: true }); y += h + 0.1; });
  // visual
  const X = 6.85, Y = 1.55, Wc = 5.88, Hc = 5.0;
  d.card(s, X, Y, Wc, Hc);
  const ax = X + 1.18, aw = Wc - 1.45, sc = aw / 15;
  const startF = 6.25, startS = startF + 0.5;
  // brace: 1 klip = 1 detik = 30 frame
  node(s, ax, Y + 0.25, sc * 1 - 0.03, 0.3, '', { fill: C.navy, line: C.navy, r: 0.04 });
  label(s, ax + sc + 0.08, Y + 0.22, 3.6, 0.36, '**1 klip** = 1 detik = 30 frame', { size: 11.5, align: 'left', color: C.body, boldColor: C.navy });
  const rowsY = { front: Y + 0.95, side: Y + 1.72, a8: Y + 2.88, k2: Y + 3.58 };
  const block = (yy, c, cheat, kind) => {
    const colors = kind === 'video' ? (cheat ? [C.pinkSoft, C.pinkLine] : [C.blueSoft, C.blueLine]) : (cheat ? [C.pink, C.pink] : [C.blueDark, C.blueDark]);
    node(s, ax + c * sc + 0.012, yy, sc - 0.024, 0.42, '', { fill: colors[0], line: colors[1], r: 0.03 });
  };
  for (let c = 0; c < 15; c++) {
    block(rowsY.front, c, c + 0.5 >= startF, 'video');
    block(rowsY.side, c, c + 0.5 >= startS, 'video');
    block(rowsY.a8, c, c + 0.5 >= startF, 'label');
    block(rowsY.k2, c, c + 0.5 >= startF, 'label');
  }
  label(s, X + 0.1, rowsY.front, 1.1, 0.42, '**Video front**', { size: 10.5, align: 'left', boldColor: C.navy });
  label(s, X + 0.1, rowsY.side, 1.1, 0.42, '**Video side**', { size: 10.5, align: 'left', boldColor: C.navy });
  label(s, X + 0.1, rowsY.a8, 1.1, 0.42, '**Label 8 aksi**', { size: 10.5, align: 'left', boldColor: C.navy });
  label(s, X + 0.1, rowsY.k2, 1.1, 0.42, '**Label 2 kelas**', { size: 10.5, align: 'left', boldColor: C.navy });
  // start markers
  const mF = ax + startF * sc, mS = ax + startS * sc;
  d.seg(s, mF, rowsY.front - 0.12, mF, rowsY.front + 0.54, { color: C.pinkDark, width: 2 });
  d.seg(s, mS, rowsY.side - 0.12, mS, rowsY.side + 0.54, { color: C.pinkDark, width: 2 });
  label(s, mF + 0.06, rowsY.front - 0.33, 1.9, 0.22, 'Waktu mulai aksi', { size: 10.5, bold: true, color: C.pinkDark, align: 'left' });
  d.seg(s, mF, rowsY.side + 0.21, mS, rowsY.side + 0.21, { color: C.pinkDark, width: 1, dash: true });
  label(s, mS + 0.06, rowsY.side - 0.33, 2.7, 0.22, 'Digeser untuk kamera side', { size: 10.5, bold: true, color: C.pinkDark, align: 'left' });
  // label row texts
  label(s, ax, rowsY.a8 + 0.45, mF - ax - 0.1, 0.24, 'Writing Answers', { size: 10.5, color: C.blueDark, bold: true });
  label(s, mF, rowsY.a8 + 0.45, ax + aw - mF, 0.24, 'Using Smartwatch', { size: 10.5, color: C.pinkDark, bold: true });
  label(s, ax, rowsY.k2 + 0.45, mF - ax - 0.1, 0.24, '0 (normal)', { size: 10.5, color: C.blueDark, bold: true });
  label(s, mF, rowsY.k2 + 0.45, ax + aw - mF, 0.24, '1 (curang)', { size: 10.5, color: C.pinkDark, bold: true });
  d.seg(s, X + 0.15, Y + 2.62, X + Wc - 0.15, Y + 2.62, { color: C.line, width: 1, dash: true });
  [0, 5, 10, 15].forEach((t) => label(s, t === 15 ? ax + t * sc - 0.7 : ax + t * sc - 0.3, Y + 4.48, t === 15 ? 0.75 : 0.6, 0.22, t === 15 ? '15 detik' : String(t), { size: 10.5, align: t === 15 ? 'right' : 'center' }));
  d.seg(s, ax, Y + 4.45, ax + aw, Y + 4.45, { color: 'B8B2D3', width: 1 });
  d.appendixLink(s, APX.label);
}

// ------------------------------------------------------------------ 11. format
async function slideFormat() {
  const s = await d.content('Preprocessing Data', 'Penyamaan format frame', NAV.prep);
  stepCard(s, 0.6, 1.55, 5.75, 2.3, 1, '**Frame latih disamakan dengan data uji.** Video latih beresolusi 1280×720 framenya diperkecil dan dikompres JPEG, agar model belajar dari kualitas gambar yang sama dengan saat diuji.', { size: 15, center: true });
  stepCard(s, 0.6, 4.0, 5.75, 2.3, 2, '**Ukuran input 224×400, diambil 15 frame per detik.** Ukuran ini menjaga perbandingan lebar dan tinggi frame asli. 15 frame per detik saat latihan sudah cukup mewakili gerakan dan membuat latihan dua kali lebih cepat.', { size: 15, center: true });
  const X = 6.55, Y = 1.55, Wc = 6.18, Hc = 4.75;
  d.card(s, X, Y, Wc, Hc);
  // three sizes, bottoms aligned
  const items = [['fmt_1_original.jpg', 2.15, '**Video latih**', '1280×720'], ['fmt_2_test_format.jpg', 1.55, '**Format data uji**', '640×360, JPEG'], ['fmt_3_input.jpg', 1.12, '**Input model**', '224×400']];
  const base = Y + 1.95;
  let x = X + 0.25;
  items.forEach(([img, w, name, res], i) => {
    const h = w * 9 / 16;
    frame(s, F(img), x, base - h, w, h);
    s.addText(d.runs(name, { size: 12, color: C.navy }), { x: x - 0.2, y: base + 0.12, w: w + 0.4, h: 0.3, margin: 0, align: 'center', valign: 'middle' });
    label(s, x - 0.2, base + 0.42, w + 0.4, 0.28, res, { size: 12 });
    if (i < 2) arrow(s, x + w + 0.08, base - 0.45, x + w + 0.42, base - 0.45, { color: C.pink, width: 2 });
    x += w + 0.5;
  });
  // 30 -> 15 frames
  d.seg(s, X + 0.25, Y + 2.95, X + Wc - 0.25, Y + 2.95, { color: C.line, width: 1, dash: true });
  label(s, X + 0.25, Y + 3.12, 5.6, 0.3, '**1 detik video latih = 30 frame**', { size: 13, align: 'left', boldColor: C.navy });
  const fx = X + 0.25, fw = (Wc - 0.5) / 30;
  for (let i = 0; i < 30; i++) {
    const on = i % 2 === 0;
    node(s, fx + i * fw + 0.01, Y + 3.55, fw - 0.02, 0.6, '', { fill: on ? C.pink : 'EDEAF6', line: on ? C.pink : 'DAD5EC', r: 0.03 });
  }
  s.addShape(SH.RECTANGLE, { x: fx, y: Y + 4.35, w: 0.22, h: 0.18, fill: { color: C.pink }, line: { color: C.pink, width: 0 } });
  label(s, fx + 0.3, Y + 4.29, 3.0, 0.3, 'Diambil 15 frame per detik', { size: 12, align: 'left', color: C.body });
  d.appendixLink(s, APX.format);
}

// ------------------------------------------------------------------ 12. augmentation
async function slideAug() {
  const s = await d.content('Preprocessing Data', 'Augmentasi gambar', NAV.prep);
  const steps = [['aug_0.jpg', 'Frame asli', ''], ['aug_1.jpg', 'Flip horizontal', 'Meniru arah hadap peserta yang berbeda'],
    ['aug_2.jpg', 'Weather', 'Meniru perubahan cahaya dan kondisi ruangan'], ['aug_3.jpg', 'Hide', 'Meniru bagian tubuh yang tertutup']];
  const w = 2.75, h = w * 9 / 16, gap = 0.38, y = 1.7;
  steps.forEach(([img, name, desc], i) => {
    const x = 0.6 + i * (w + gap);
    frame(s, F(img), x, y, w, h, { shadow: true, line: i === 3 ? C.pink : C.line, lineW: i === 3 ? 2.5 : 1 });
    if (i > 0) chip(s, x + 0.08, y + 0.08, `+ ${name}`, 'dark');
    if (i === 3) chip(s, x + w - 1.1, y + h - 0.34, 'Hasil akhir', 'curang', { w: 1.0 });
    d.card(s, x, y + h + 0.2, w, 1.3, { fill: i === 0 ? C.soft : 'FFFFFF' });
    s.addText(name, { x: x + 0.15, y: y + h + 0.3, w: w - 0.3, h: 0.36, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 15, bold: true, color: C.navy });
    if (desc) s.addText(desc, { x: x + 0.15, y: y + h + 0.7, w: w - 0.3, h: 0.7, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 12.5, color: C.body });
    if (i < 3) {
      node(s, x + w + 0.05, y + h / 2 - 0.14, 0.28, 0.28, '', { shape: SH.OVAL, fill: C.pink, line: 'FFFFFF', lineW: 1.5 });
      d.icon(s, 'LuArrowRight', x + w + 0.11, y + h / 2 - 0.08, 0.16, 'white');
    }
  });
  await d.darkCard(s, 0.6, 4.98, 12.133, 1.62);
  d.icon(s, 'LuShuffle', 0.88, 5.5, 0.56, 'pinkOnDark');
  s.addText(d.runs('**Flip horizontal, weather, lalu hide, diacak saat latihan.** Flip meniru arah hadap peserta yang berbeda, weather meniru perubahan cahaya dan kondisi ruangan, dan hide meniru bagian tubuh yang tertutup. Dengan begitu, model melihat lebih banyak variasi gambar dari 26 peserta yang ada.',
    { size: 15, color: 'FFFFFF', dark: true }), { x: 1.66, y: 5.02, w: 10.85, h: 1.54, margin: 0, valign: 'middle', lineSpacingMultiple: 1.04 });
  d.appendixLink(s, APX.format);
}

// ------------------------------------------------------------------ 13. validation
async function slideValid() {
  const s = await d.content('Preprocessing Data', 'Skema Validasi 5 Fold Cross Validation', NAV.prep);
  stepCard(s, 0.6, 1.55, 5.2, 2.35, 1, '**Semua video satu peserta berada di fold yang sama,** sehingga skor validasi mencerminkan kemampuan model pada peserta baru.', { size: 16, center: true });
  stepCard(s, 0.6, 4.05, 5.2, 2.35, 2, '**Setiap fold berisi semua jenis aksi**, sehingga skor antar fold bisa dibandingkan dengan adil.', { size: 16, center: true });
  const X = 6.0, Y = 1.55, Wc = 6.73, Hc = 4.85;
  d.card(s, X, Y, Wc, Hc);
  const folds = [['3, 7, 9, 10, 21, 22', '1.364', '24,3%'], ['8, 13, 14, 17, 18', '1.207', '24,9%'], ['1, 2, 11, 16, 23', '1.210', '25,0%'], ['4, 15, 19, 24, 25', '1.208', '25,2%'], ['5, 6, 12, 20, 26', '1.177', '23,4%']];
  const lx = X + 0.25, gx = X + 1.05, gw = 0.9, gg = 0.06, top = Y + 1.0, rh = 0.66;
  folds.forEach(([peserta, klip], c) => {
    const x = gx + c * (gw + gg);
    label(s, x - 0.03, Y + 0.18, gw + 0.06, 0.46, `**Peserta**\n${peserta}`, { size: 9.5, color: C.dim, boldColor: C.navy });
    label(s, x, Y + 0.64, gw, 0.26, `${klip} klip`, { size: 9.5, color: C.dim });
  });
  label(s, gx + 5 * (gw + gg) + 0.02, Y + 0.38, 0.75, 0.42, '**Curang**', { size: 11, boldColor: C.navy });
  folds.forEach(([, , pct], r) => {
    const y = top + r * (rh + 0.08);
    label(s, lx, y, 0.8, rh, `**Fold ${r + 1}**`, { size: 13, align: 'left', boldColor: C.navy });
    for (let c = 0; c < 5; c++) {
      const val = c === r;
      node(s, gx + c * (gw + gg), y, gw, rh, val ? 'Validasi' : 'Latih', { fill: val ? C.pink : C.blueSoft, line: val ? C.pink : C.blueLine, color: val ? 'FFFFFF' : C.blueDark, bold: val, size: 12, r: 0.06 });
    }
    label(s, gx + 5 * (gw + gg) + 0.02, y, 0.75, rh, pct, { size: 13, bold: true, color: C.pinkDark });
  });
  d.appendixLink(s, APX.valid);
}

// ------------------------------------------------------------------ 14. architecture (main flow, FE collapsed)
async function slideArch() {
  const s = await d.content('Arsitektur HONEST', null, NAV.model);
  const colW = 1.3, pitch = 1.42, x0 = 0.6;
  const cx = (i) => x0 + i * pitch + colW / 2;
  const Y = { inp: 1.06, pre: 1.52, ext: 2.22, fe: 3.6, head: 4.2, out: 4.8, score: 5.18, blend: 5.88 };
  const preH = 0.28, extH = 0.5, feH = 0.42, line = 'A79FCB', poseC = 'E39A5C', flowC = '3FA47F';
  const NB = '\u2011';  // non-breaking hyphen keeps "fine-tuned" and "SEA-RAFT" on one line
  // input: a small stack of clip frames above the preprocessing bar
  const tw = 0.5, th = 0.28125, bx = 4.85, fan = 0.2;
  ['delay_front_5_75.jpg', 'delay_front_5_25.jpg', 'delay_front_4_75.jpg'].forEach((f, k) => frame(s, F(f), bx + (2 - k) * fan, Y.inp, tw, th, { line: 'FFFFFF', lineW: 1.5, shadow: true }));
  s.addText(d.runs('**Input:** klip video 1 detik (30 frame)', { size: 10.5, color: C.ink, boldColor: C.navy }), { x: bx + tw + 2 * fan + 0.18, y: Y.inp - 0.01, w: 3.4, h: 0.3, margin: 0, valign: 'middle' });
  arrow(s, bx + tw / 2, Y.inp + th + 0.04, bx + tw / 2, Y.pre, { color: line });
  node(s, x0, Y.pre, 12.133, preH, '**Preprocessing**', { fill: C.navy, line: C.navy, color: 'FFFFFF', size: 10, boldColor: 'FFFFFF', r: 0.08 });
  // group frames; each tab sits on its frame's top edge with a clear gap above the boxes inside
  const fTop = Y.ext - 0.22, fH = 0.82;
  const gL = x0 - 0.06, gW = 6 * pitch - 0.1;
  d.group(s, gL, fTop, gW, fH, null);
  const gx = 9.08, gw = 3.38, laneX = 12.6;  // lane right of the frames carries the frames into RT-DETR
  d.group(s, gx, fTop, gw, fH, null);
  const pTop = fTop + fH + 0.22, py = pTop + 0.22, pH = 0.36;  // pose frame and its boxes
  d.group(s, gx, pTop, gw, pH + 0.32, null);
  const ext = [[`DINOv3 fine${NB}tuned\n12 blok`, 'ft'], [`DINOv3 fine${NB}tuned\n20 blok`, 'ft'], ['LeVJEPA (beku)', 'fz'], ['LeVJEPA (beku)', 'fz'], ['DINOv3 (beku)', 'fz'], ['DINOv3 (beku)', 'fz']];
  ext.forEach(([t, k], i) => node(s, cx(i) - colW / 2, Y.ext, colW, extH, t, { r: 0.25, fill: k === 'ft' ? C.blueSoft : 'EEEAF8', line: k === 'ft' ? C.blueLine : 'CFC6E8', size: 8.5, bold: true, color: C.navy }));
  ['RAFT\nv2', 'RAFT\nv3', 'RAFT\nv4', 'RAFT\nv5', `SEA${NB}RAFT\nv6`].forEach((t, i) => {
    node(s, gx + 0.08 + i * 0.644, Y.ext + 0.01, 0.61, 0.48, t, { fill: 'E6F5EF', line: '9FD3BD', size: i === 4 ? 6.5 : 8, bold: true, color: '1E6B4F', r: 0.08 });
  });
  // pose reads right to left: frames come down the lane into RT-DETR, its box goes to ViTPose, pose features leave ViTPose to the left
  node(s, gx + gw - 1.5, py, 1.3, pH, 'RT-DETR', { fill: 'FFF1E3', line: 'F3C79A', size: 9, bold: true, color: '9A4D12', r: 0.18 });
  node(s, gx + 0.2, py, 1.3, pH, 'ViTPose', { fill: 'FFF1E3', line: 'F3C79A', size: 9, bold: true, color: '9A4D12', r: 0.18 });
  const yPose = py + pH / 2;
  arrow(s, gx + gw - 1.52, yPose, gx + 1.52, yPose, { color: poseC, width: 1.5 });
  d.seg(s, laneX, Y.pre + preH, laneX, yPose, { color: line });
  arrow(s, laneX, yPose, gx + gw - 0.2, yPose, { color: line });
  // preprocessing -> extraction
  for (let i = 0; i < 6; i++) arrow(s, cx(i), Y.pre + preH, cx(i), Y.ext, { color: line });
  arrow(s, gx + gw - 0.45, Y.pre + preH, gx + gw - 0.45, fTop, { color: line });
  // FE row
  const feW = 0.95;
  node(s, cx(2) - feW / 2, Y.fe, feW, feH, '**FE2**', { shape: SH.HEXAGON, fill: C.pinkSoft, line: C.pink, size: 11, boldColor: C.pinkDark, lineW: 1.5 });
  [3, 4, 5].forEach((i) => node(s, cx(i) - feW / 2, Y.fe, feW, feH, '**FE1**', { shape: SH.HEXAGON, fill: C.pinkSoft, line: C.pink, size: 11, boldColor: C.pinkDark, lineW: 1.5 }));
  arrow(s, cx(0), Y.ext + extH, cx(0), Y.head, { color: line });
  arrow(s, cx(1), Y.ext + extH, cx(1), Y.head, { color: line });
  for (let i = 2; i < 6; i++) arrow(s, cx(i), Y.ext + extH, cx(i), Y.fe, { color: line });
  // optical flow bus (green) leaves the flow frame on its left side; pose bus (orange) leaves ViTPose
  const yFlow = 3.16, xTurn = 9.02;
  d.seg(s, gx, Y.ext + 0.25, xTurn, Y.ext + 0.25, { color: flowC, width: 1.5 });
  d.seg(s, xTurn, Y.ext + 0.25, xTurn, yFlow, { color: flowC, width: 1.5 });
  d.seg(s, xTurn, yFlow, cx(3) - 0.28, yFlow, { color: flowC, width: 1.5 });
  [3, 4, 5].forEach((i) => arrow(s, cx(i) - 0.28, yFlow, cx(i) - 0.28, Y.fe + 0.06, { color: flowC, width: 1.5 }));
  d.seg(s, gx + 0.2, yPose, cx(2) + 0.28, yPose, { color: poseC, width: 1.5 });
  [2, 3, 4, 5].forEach((i) => arrow(s, cx(i) + 0.28, yPose, cx(i) + 0.28, Y.fe + 0.06, { color: poseC, width: 1.5 }));
  for (let i = 2; i < 6; i++) arrow(s, cx(i), Y.fe + feH, cx(i), Y.head, { color: line });
  // head row; the x5 heads sit in a dashed frame that opens into the panel on the right
  const hgL = cx(3) - colW / 2 - 0.08, hgW = 2 * pitch + colW + 0.16;
  d.group(s, hgL, Y.head - 0.1, hgW, 0.68, null, { dash: true });
  const heads = ['Fine-tuned head', 'Fine-tuned head', 'Logistic Regression', 'Transformer ×5\n(LeVJEPA)', 'BiGRU ×5\n(DINOv3)', 'Transformer ×5\n(DINOv3)'];
  heads.forEach((t, i) => node(s, cx(i) - colW / 2, Y.head, colW, 0.46, t.replace('Fine-tuned', `Fine${NB}tuned`), { fill: C.navy, line: C.navy, color: 'FFFFFF', bold: true, size: 8.5, r: 0.08 }));
  const outs = ['8 aksi', '8 aksi', '2 kelas', '8 aksi', '2 kelas', '2 kelas'];
  outs.forEach((t, i) => {
    arrow(s, cx(i), Y.head + 0.46, cx(i), Y.out, { color: line });
    node(s, cx(i) - 0.45, Y.out, 0.9, 0.26, t, { fill: t === '8 aksi' ? 'EEEAF8' : C.blueSoft, line: t === '8 aksi' ? 'CFC6E8' : C.blueLine, size: 9, bold: true, color: C.navy, r: 0.14 });
    arrow(s, cx(i), Y.out + 0.26, cx(i), Y.score, { color: line });
    node(s, cx(i) - colW / 2, Y.score, colW, 0.48, 'Peluang curang', { fill: 'FFFFFF', line: C.pinkLine, size: 8, color: C.ink, r: 0.08 });
  });
  [2, 2, 1, 1, 1, 1].forEach((wt, i) => {
    arrow(s, cx(i), Y.score + 0.48, cx(i), Y.blend, { color: C.pink, width: 1.5 });
    label(s, cx(i) + 0.06, Y.score + 0.51, 0.6, 0.17, `bobot ${wt}`, { size: 8, bold: true, color: C.pinkDark, align: 'left' });
  });
  const bw = 6 * pitch - 0.12, bh = 0.44;
  await d.gradRect(s, x0, Y.blend, bw, bh, 0.1, C.navy, C.navy2, 'h');
  s.addText('Rata-rata berbobot skor curang', { x: x0, y: Y.blend, w: bw, h: bh, margin: 0, align: 'center', valign: 'middle', fontFace: d.HEAD, fontSize: 11.5, bold: true, color: 'FFFFFF' });
  const mid = Y.blend + bh / 2, dx = 9.2, dw = 1.75, dh = 0.82;
  arrow(s, x0 + bw, mid, dx, mid, { color: C.pink, width: 1.5 });
  node(s, dx, mid - dh / 2, dw, dh, '**Skor > 0,68?**', { shape: SH.DIAMOND, fill: C.pinkSoft, line: C.pink, size: 10, boldColor: C.pinkDark, lineW: 1.5 });
  const ox = 11.55, jx = ox - 0.3, yYes = mid - 0.32, yNo = mid + 0.32;
  d.seg(s, dx + dw, mid, jx, mid, { color: line });
  d.seg(s, jx, yYes, jx, yNo, { color: line });
  arrow(s, jx, yYes, ox, yYes, { color: line });
  arrow(s, jx, yNo, ox, yNo, { color: line });
  label(s, jx - 0.55, yYes - 0.1, 0.48, 0.2, 'Ya', { size: 8.5, bold: true, color: C.pinkDark, align: 'right' });
  label(s, jx - 0.55, yNo - 0.1, 0.48, 0.2, 'Tidak', { size: 8.5, bold: true, color: C.blueDark, align: 'right' });
  node(s, ox, yYes - 0.16, 1.18, 0.32, 'Curang', { fill: C.pink, line: C.pink, color: 'FFFFFF', bold: true, size: 10, r: 0.16 });
  node(s, ox, yNo - 0.16, 1.18, 0.32, 'Normal', { fill: C.blueDark, line: C.blueDark, color: 'FFFFFF', bold: true, size: 10, r: 0.16 });
  // inside a x5 head: one head per optical flow version, joined by a weighted average
  const px = 9.3, pw = 12.733 - px, py0 = pTop + pH + 0.32 + 0.21, ph = 1.68;
  d.group(s, px, py0, pw, ph, null, { dash: true });
  const cW = 0.6, cGap = (pw - 0.2 - 5 * cW) / 4, ccx = (i) => px + 0.1 + i * (cW + cGap) + cW / 2;
  const yC = py0 + 0.15, yH = yC + 0.5, yJ = yH + 0.5, yA = yJ + 0.15;
  ['0,2', '0,2', '0,4', '0,1', '0,1'].forEach((wt, i) => {
    node(s, ccx(i) - cW / 2, yC, cW, 0.36, `Fitur +\nflow v${i + 2}`, { fill: 'E6F5EF', line: '9FD3BD', size: 7, bold: true, color: '1E6B4F', r: 0.06 });
    arrow(s, ccx(i), yC + 0.36, ccx(i), yH, { color: line });
    node(s, ccx(i) - cW / 2, yH, cW, 0.26, 'Head', { fill: C.navy, line: C.navy, color: 'FFFFFF', bold: true, size: 8, r: 0.06 });
    d.seg(s, ccx(i), yH + 0.26, ccx(i), yJ, { color: C.pink, width: 1.25 });
    node(s, ccx(i) - cW / 2, yH + 0.3, cW, 0.17, `bobot ${wt}`, { fill: 'FFFFFF', line: C.pinkLine, size: 6.5, bold: true, color: C.pinkDark, r: 0.085 });
  });
  d.seg(s, ccx(0), yJ, ccx(4), yJ, { color: C.pink, width: 1.25 });
  arrow(s, ccx(2), yJ, ccx(2), yA, { color: C.pink, width: 1.25 });
  node(s, ccx(2) - 1.3, yA, 2.6, 0.28, '**Rata-rata berbobot skor curang**', { fill: C.pinkSoft, line: C.pink, size: 8, boldColor: C.pinkDark, r: 0.14 });
  const ty = Y.head + 0.23;
  d.seg(s, hgL + hgW, ty, px, ty, { color: C.navy2, width: 1, dash: true });
  // tabs last, so no line runs over them
  d.tab(s, cx(0) + 0.1, fTop - 0.13, 'Image/video features', { w: pitch - 0.2, size: 7.5 });
  d.tab(s, gx + 0.12, fTop - 0.13, 'Optical flow features');
  d.tab(s, gx + 0.12, pTop - 0.13, 'Pose features');
  d.tab(s, px + 0.12, py0 - 0.13, 'Head × 5 versi optical flow', { tab: C.navy2, size: 8 });
  d.appendixLink(s, APX.arch);
}

// ------------------------------------------------------------------ 15. components table
async function slideComponents() {
  const s = await d.content('Komponen', 'Detail komponen pada arsitektur', NAV.model);
  const cat = (a, b) => ({ text: [{ text: a, options: { bold: true, color: a === 'Head' ? C.pinkDark : C.blueDark, breakLine: true } }, { text: b, options: { color: C.body } }] });
  const bold = (t) => ({ text: t, bold: true, color: C.navy });
  d.table(s, 0.6, 1.55, [1.72, 1.52, 4.9, 1.95, 2.043], [
    ['Model', 'Kategori', 'Penjelasan', 'Input', 'Output'],
    [bold('DINOv3 ViT-H+'), cat('Feature extractor', 'Fitur gambar'), 'Model gambar besar yang sudah dilatih pada sekitar 1,7 miliar gambar, sehingga mampu menangkap isi gambar secara umum.', 'Frame', '2.560 angka per frame'],
    [bold('LeVJEPA'), cat('Feature extractor', 'Fitur video'), 'Model video yang membaca beberapa frame sekaligus, sehingga ikut menangkap gerakan antar frame.', 'Beberapa frame sekaligus', '1.024 angka per frame, ditambah 2 token ringkasan klip'],
    [bold('RT-DETR + ViTPose'), cat('Feature extractor', 'Fitur pose'), 'RT-DETR mencari kotak orang, lalu ViTPose menandai 17 titik tubuh (kepala, bahu, siku, pergelangan tangan, dan lainnya).', 'Frame', '19 sinyal per frame tentang posisi dan gerakan kepala, tangan, dan badan'],
    [bold('RAFT v2-v5 dan SEA\u2011RAFT (v6)'), cat('Feature extractor', 'Fitur optical flow'), 'Model yang menghitung arah dan besar gerakan antara dua frame berurutan. Dihitung di area badan, serta di crop kepala dan pergelangan tangan, dalam 5 versi (v2 sampai v6).', 'Dua frame berurutan', 'Angka gerakan per frame'],
    [bold('Logistic Regression'), cat('Head', 'Regression head'), 'Model sederhana yang memberi bobot pada setiap angka input lalu menjumlahkannya menjadi skor curang.', 'Satu baris ringkasan klip dari LeVJEPA dan pose (FE2)', 'Peluang curang per klip'],
    [bold('BiGRU'), cat('Head', 'Sequential head'), 'Model yang membaca 30 frame satu per satu, maju dan mundur, sambil mengingat frame yang sudah dilihat.', 'Deret 30 frame dari FE1', 'Peluang curang per klip'],
    [bold('Transformer'), cat('Head', 'Transformer head'), 'Model yang membuat setiap frame dibandingkan langsung dengan semua frame lain dalam klip, sehingga gerakan yang berulang atau singkat ikut terlihat.', 'Deret 30 frame dari FE1', 'Peluang curang per klip, atau peluang 8 aksi untuk versi 8 aksi'],
  ], { size: 11.5 });
  d.appendixLink(s, APX.feat);
}

// ------------------------------------------------------------------ 16. relations table
async function slideRelations() {
  const s = await d.content('Komponen', 'Daftar hubungan antar komponen', NAV.model);
  const ck = { text: '✓', align: 'center', bold: true, color: C.pinkDark, size: 17 };
  const no = { text: '', align: 'center' };
  const bold = (t) => ({ text: t, bold: true, color: C.navy });
  const out = (t) => ({ text: t, align: 'center', bold: true, color: t === '8 aksi' ? C.navy2 : C.blueDark });
  d.table(s, 0.6, 1.75, [4.1, 1.5, 1.7, 3.033, 1.8], [
    ['Feature extractor', { text: 'Pose', align: 'center' }, { text: 'Optical flow', align: 'center' }, 'Head', { text: 'Output', align: 'center' }],
    [bold('DINOv3 ViT-H+ fine-tuned 12 blok'), no, no, 'Head 8 aksi', out('8 aksi')],
    [bold('DINOv3 ViT-H+ fine-tuned 20 blok'), no, no, 'Head 8 aksi', out('8 aksi')],
    [bold('LeVJEPA'), ck, no, 'Logistic Regression', out('2 kelas')],
    [bold('DINOv3 ViT-H+ (beku)'), ck, ck, 'BiGRU', out('2 kelas')],
    [bold('DINOv3 ViT-H+ (beku)'), ck, ck, 'Transformer encoder', out('2 kelas')],
    [bold('LeVJEPA'), ck, ck, 'Transformer encoder', out('8 aksi')],
  ], { size: 14, rowH: 0.66 });
  d.appendixLink(s, APX.feat);
}

// ------------------------------------------------------------------ 17. FE1
async function slideFe1() {
  const s = await d.content('Feature Engineering 1: Input Model Urutan Frame', 'Dipakai oleh model seperti BiGRU dan Transformer', NAV.model);
  const steps = [
    ['**Fitur gambar distandardisasi dan diringkas.** Fitur DINOv3 atau LeVJEPA tiap frame distandardisasi, lalu diringkas dengan PCA menjadi 128 angka, dan skala disamakan.'],
    ['**Centering per klip.** Rata-rata klip dikurangkan dari setiap frame, sehingga yang tersisa hanya perubahan antar frame.'],
    ['**Fitur pose dan optical flow ditambahkan.** Keduanya disamakan skalanya, dan nilai ekstrem dari deteksi yang meleset dipotong.'],
    ['**Semua digabung per frame.** Hasilnya deret 30 frame yang dibaca model secara berurutan.'],
  ];
  const ch = 1.0, cg = 0.07;  // four cards of the same size and the same text size
  let fs = 13;
  while (fs > 10 && steps.some(([t]) => textLines(t, fs, 5.6 - 0.9 - 0.02) * fs * 1.2 * 1.08 / 72 + 0.2 > ch)) fs -= 0.5;
  steps.forEach(([t], i) => stepCard(s, 0.6, 1.55 + i * (ch + cg), 5.6, ch, i + 1, t, { size: fs, center: true, boldColor: C.navy }));
  // diagram
  const X = 6.4, Y = 1.55, Wc = 6.33, Hc = 4 * ch + 3 * cg, Yd = Y + (Hc - 3.44) / 2;
  d.card(s, X, Y, Wc, Hc);
  const c1 = X + 0.2, w1 = 1.5, c2 = X + 1.98, w2 = 1.82, cc = X + 4.18, c3 = X + 4.55, w3 = 1.58;
  node(s, c1, Yd + 0.22, w1, 0.4, 'Image/video features', { fill: 'EEEAF8', line: 'CFC6E8', size: 9.5, bold: true, color: C.navy, r: 0.2 });
  node(s, c2, Yd + 0.22, w2, 0.4, 'Standardisasi + PCA + centering', { fill: C.pinkSoft, line: C.pinkLine, size: 9.5, color: C.ink });
  arrow(s, c1 + w1, Yd + 0.42, c2, Yd + 0.42, { color: 'A79FCB' });
  node(s, c1, Yd + 0.76, w1, 0.4, 'Pose features', { fill: 'FFF1E3', line: 'F3C79A', size: 9.5, bold: true, color: '9A4D12', r: 0.2 });
  node(s, c2, Yd + 0.76, w2, 0.4, 'Samakan skala', { fill: C.pinkSoft, line: C.pinkLine, size: 9.5, color: C.ink });
  arrow(s, c1 + w1, Yd + 0.96, c2, Yd + 0.96, { color: 'A79FCB' });
  const lane0 = Yd + 1.42, lh = 0.4, lg = 0.02;
  const flows = ['RAFT v2', 'RAFT v3', 'RAFT v4', 'RAFT v5', 'SEA-RAFT v6'];
  node(s, c2, lane0, w2, 5 * (lh + lg) - lg, 'Samakan skala', { fill: C.pinkSoft, line: C.pinkLine, size: 9.5, color: C.ink });
  node(s, c3, lane0, w3, 5 * (lh + lg) - lg, '**5 fitur yang siap masuk head**', { fill: C.navy, line: C.navy, size: 10, boldColor: 'FFFFFF' });
  // bus from image + pose to concat nodes
  d.seg(s, c2 + w2, Yd + 0.42, cc, Yd + 0.42, { color: 'A79FCB' });
  d.seg(s, c2 + w2, Yd + 0.96, cc, Yd + 0.96, { color: 'A79FCB' });
  d.seg(s, cc, Yd + 0.42, cc, lane0 + 4 * (lh + lg) + lh / 2 - 0.12, { color: 'A79FCB' });
  label(s, cc - 0.55, Yd + 1.12, 1.1, 0.22, 'Concat', { size: 9.5, bold: true, color: C.navy2 });
  flows.forEach((t, i) => {
    const yy = lane0 + i * (lh + lg);
    node(s, c1, yy + 0.03, w1, lh - 0.06, t, { fill: 'E6F5EF', line: '9FD3BD', size: 9.5, bold: true, color: '1E6B4F', r: 0.15 });
    arrow(s, c1 + w1, yy + lh / 2, c2, yy + lh / 2, { color: '9FD3BD' });
    d.seg(s, c2 + w2, yy + lh / 2, cc - 0.12, yy + lh / 2, { color: 'A79FCB' });
    node(s, cc - 0.12, yy + lh / 2 - 0.12, 0.24, 0.24, '+', { shape: SH.OVAL, fill: 'FFFFFF', line: C.navy2, size: 10, bold: true, color: C.navy2, margin: 0 });
    arrow(s, cc + 0.12, yy + lh / 2, c3, yy + lh / 2, { color: 'A79FCB' });
  });
  await d.darkCard(s, 0.6, 5.86, 12.133, 0.88);
  d.icon(s, 'LuLightbulb', 0.88, 6.04, 0.52, 'pinkOnDark');
  s.addText('BiGRU dan Transformer membaca frame satu per satu secara berurutan, sehingga input yang ringkas dan hanya berisi gerakan membuat keduanya fokus mempelajari pola gerakan dari waktu ke waktu, cocok untuk data yang hanya berasal dari 26 peserta.',
    { x: 1.62, y: 5.9, w: 10.9, h: 0.8, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 13, color: 'FFFFFF', lineSpacingMultiple: 1.02 });
  d.appendixLink(s, APX.fe);
}

// ------------------------------------------------------------------ 18. FE2
async function slideFe2() {
  const s = await d.content('Feature Engineering 2: Input Logistic Regression', 'Dipakai oleh model Logistic Regression (LeVJEPA + pose)', NAV.model);
  stepCard(s, 0.6, 1.55, 5.6, 1.67, 1, '**Fitur LeVJEPA dan pose diringkas per klip.** Setiap fitur dihitung rata-ratanya selama 30 frame (posisi umum), sebarannya (seberapa jauh berubah), dan rata-rata selisih antar frame (seberapa cepat berubah).', { size: 13, center: true });
  stepCard(s, 0.6, 3.32, 5.6, 1.67, 2, '**Semua digabung dan distandardisasi.** Setiap klip menjadi satu baris, lalu setiap angka diubah ke skala yang sama, sehingga tidak ada fitur yang mendominasi hanya karena nilainya besar.', { size: 13, center: true });
  const X = 6.4, Y = 1.55, Wc = 6.33, Hc = 3.44;
  d.card(s, X, Y, Wc, Hc);
  const c1 = X + 0.2, w1 = 1.5, c2 = X + 2.0, w2 = 1.85, c3 = X + 4.3, w3 = 1.83;
  node(s, c1, Y + 0.62, w1, 0.46, 'Image/video features (LeVJEPA)', { fill: 'EEEAF8', line: 'CFC6E8', size: 8.5, bold: true, color: C.navy, r: 0.2 });
  node(s, c1, Y + 1.95, w1, 0.46, 'Pose features', { fill: 'FFF1E3', line: 'F3C79A', size: 8.5, bold: true, color: '9A4D12', r: 0.2 });
  d.card(s, c2, Y + 0.35, w2, 2.35, { fill: C.pinkSoft, line: C.pinkLine, flat: true });
  label(s, c2, Y + 0.45, w2, 0.3, '**Ringkasan per klip**', { size: 11, boldColor: C.pinkDark });
  ['Rata-rata', 'Sebaran', 'Selisih antar frame'].forEach((t, i) => node(s, c2 + 0.15, Y + 0.9 + i * 0.58, w2 - 0.3, 0.44, t, { fill: 'FFFFFF', line: C.pinkLine, size: 9, color: C.ink }));
  arrow(s, c1 + w1, Y + 0.85, c2, Y + 0.85, { color: 'A79FCB' });
  arrow(s, c1 + w1, Y + 2.18, c2, Y + 2.18, { color: 'A79FCB' });
  const chain = [['Concat', 'EEEAF8', 'CFC6E8', C.navy], ['Standardisasi', C.pinkSoft, C.pinkLine, C.ink]];
  chain.forEach(([t, f, l, col], i) => node(s, c3, Y + 0.4 + i * 0.78, w3, 0.44, t, { fill: f, line: l, size: 9, color: col, bold: i === 0 }));
  node(s, c3, Y + 1.96, w3, 0.62, '**1 fitur yang siap masuk head**', { fill: C.navy, line: C.navy, size: 9, boldColor: 'FFFFFF' });
  d.seg(s, c2 + w2, Y + 1.52, c3 - 0.18, Y + 1.52, { color: 'A79FCB' });
  d.seg(s, c3 - 0.18, Y + 1.52, c3 - 0.18, Y + 0.62, { color: 'A79FCB' });
  arrow(s, c3 - 0.18, Y + 0.62, c3, Y + 0.62, { color: 'A79FCB' });
  arrow(s, c3 + w3 / 2, Y + 0.84, c3 + w3 / 2, Y + 1.18, { color: 'A79FCB' });
  arrow(s, c3 + w3 / 2, Y + 1.62, c3 + w3 / 2, Y + 1.96, { color: 'A79FCB' });
  await d.darkCard(s, 0.6, 5.15, 12.133, 1.4);
  d.icon(s, 'LuLightbulb', 0.88, 5.58, 0.52, 'pinkOnDark');
  s.addText('Logistic Regression hanya menimbang setiap angka secara langsung, sehingga informasi gerakan perlu disediakan dalam bentuk ringkasan yang sudah jadi, dan skala yang sama membuat setiap fitur ditimbang dengan adil.',
    { x: 1.62, y: 5.2, w: 10.9, h: 1.3, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 14, color: 'FFFFFF', lineSpacingMultiple: 1.02 });
  d.appendixLink(s, APX.fe);
}

// ------------------------------------------------------------------ 19. config
async function slideConfig() {
  const s = await d.content('Konfigurasi', 'Konfigurasi yang digunakan pada tiap komponen', NAV.model);
  const bold = (t) => ({ text: t, bold: true, color: C.navy });
  const wt = (t) => ({ text: t, align: 'center', bold: true, color: C.pinkDark, size: 16 });
  d.table(s, 0.6, 1.6, [3.55, 3.35, 4.3, 0.933], [
    ['Komponen', 'Struktur', 'Pelatihan', { text: 'Bobot', align: 'center' }],
    [bold('DINOv3 ViT-H+ fine-tuned 12 blok dengan head 8 aksi'), '12 dari 32 blok dilatih, sisanya beku, dengan head 8 aksi', '2 epoch, batch 16, AdamW (blok 2e-5, head 1e-3), augmentasi, EMA', wt('2')],
    [bold('DINOv3 ViT-H+ fine-tuned 20 blok dengan head 8 aksi'), '20 dari 32 blok dilatih, sisanya beku, dengan head 8 aksi', '2 epoch, batch 16, AdamW (blok 2e-5, head 1e-3), augmentasi, EMA', wt('2')],
    [bold('LeVJEPA + pose dengan head Logistic Regression'), 'Regresi logistik dengan regularisasi kuat (C = 0,001)', '5 fold', wt('1')],
    [bold('DINOv3 + pose + optical flow dengan head BiGRU'), 'BiGRU 96 unit, 2 arah', '25 epoch, batch 128, AdamW + OneCycle, 5 fold × 3 seed × 5 versi flow', wt('1')],
    [bold('DINOv3 + pose + optical flow dengan head Transformer'), '2 lapis, 4 head, ukuran 64', 'Sama dengan BiGRU', wt('1')],
    [bold('LeVJEPA + pose + optical flow dengan head Transformer 8 aksi'), 'Sama dengan Transformer, output 8 aksi', 'Sama dengan BiGRU, ditambah salinan data augmentasi', wt('1')],
  ], { size: 12, rowH: 0.72 });
  d.appendixLink(s, APX.cfg);
}

// ------------------------------------------------------------------ 20. benchmark model
async function slideBenchModel() {
  const s = await d.content('Benchmark Model', 'Hasil eksplorasi dan perbandingan dengan model lain', NAV.model);
  d.card(s, 1.05, 1.55, 11.23, 5.15);
  cardTitle(s, 1.35, 1.68, 8, 'Model video, head Transformer', 'LuFilm');
  await imgW(s, F('tbl_bench_video.png'), 1.45, 2.12, 10.4);
  cardTitle(s, 1.35, 4.9, 8, 'Model gambar, head BiGRU / Transformer', 'LuCamera');
  await imgW(s, F('tbl_bench_image.png'), 1.45, 5.34, 10.4);
  d.appendixLink(s, APX.bench);
}

// ------------------------------------------------------------------ 21. benchmark config
async function slideBenchConfig() {
  const s = await d.content('Benchmark Konfigurasi', 'Hasil eksplorasi dan perbandingan dengan konfigurasi lain', NAV.model);
  d.card(s, 0.6, 1.55, 7.55, 5.05);
  cardTitle(s, 0.82, 1.65, 6, 'Ablasi konfigurasi', 'LuPuzzle');
  await imgW(s, F('tbl_ablation.png'), 0.85, 2.05, 7.05);
  d.card(s, 8.35, 1.55, 4.38, 2.75);
  cardTitle(s, 8.55, 1.65, 4, 'Konfigurasi tambahan', 'LuSlidersHorizontal');
  await imgW(s, F('tbl_tambahan.png'), 8.5, 2.15, 4.08);
  // stat tiles
  const tiles = [['0,8462', 'F1 validasi', 'Gabungan final'], ['0,9076', 'F1 public', 'Gabungan final']];
  for (let i = 0; i < tiles.length; i++) {
    const [v, a, b] = tiles[i];
    const y = 4.45 + i * 1.1;
    if (i === 1) await d.darkCard(s, 8.35, y, 4.38, 1.0); else d.card(s, 8.35, y, 4.38, 1.0);
    s.addText(v, { x: 8.6, y, w: 1.9, h: 1.0, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 30, bold: true, color: i === 1 ? C.pinkOnDark : C.pinkDark });
    s.addText([{ text: a, options: { bold: true, breakLine: true } }, { text: b }], { x: 10.55, y, w: 2.05, h: 1.0, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 11.5, color: i === 1 ? 'FFFFFF' : C.navy });
  }
  d.appendixLink(s, APX.bench);
}

// ------------------------------------------------------------------ 22. analysis based on EDA
async function slideAnalysisMap() {
  const s = await d.content('Berdasarkan EDA', 'Aksi yang telah dilakukan untuk handle temuan-temuan pada EDA', NAV.eval);
  const rows = [
    ['act_front_Looking_Around.jpg', 'Aksi curang dan normal terlihat mirip', 'LuScanEye', 'Optical flow di crop kepala dan pergelangan tangan, supaya gerakan kecil antar frame ikut terbaca.'],
    ['strip_8.jpg', 'Kecurangan hanya terjadi di sebagian video', 'LuTimer', 'Waktu mulai aksi ditandai di setiap video curang, lalu label diberikan per detik.'],
    ['act_side_Using_Smartwatch.jpg', 'Kamera side lebih sulit dibaca dan aksinya muncul lebih lambat', 'LuShuffle', 'Waktu mulai di kamera side disesuaikan, dan gambar latih divariasikan dengan augmentasi.'],
  ];
  rows.forEach(([img, find, icon, act], i) => {
    const y = 1.6 + i * 1.7, h = 1.52;
    d.card(s, 0.6, y, 5.55, h);
    const pw = 2.2, ph = h - 0.2;
    s.addImage({ path: F(img), x: 0.7, y: y + 0.1, w: pw, h: ph, sizing: { type: 'cover', w: pw, h: ph } });
    numBadge(s, 0.78, y + 0.18, i + 1, 0.42, { size: 12 });
    label(s, 3.05, y + 0.14, 2.9, 0.28, `**EDA ${i + 1}**`, { size: 11.5, align: 'left', boldColor: C.pinkDark });
    s.addText(find, { x: 3.05, y: y + 0.44, w: 2.95, h: 1.0, margin: 0, valign: 'top', fontFace: d.HEAD, fontSize: 14, bold: true, color: C.navy });
    node(s, 6.3, y + h / 2 - 0.22, 0.44, 0.44, '', { shape: SH.OVAL, fill: C.pink, line: 'FFFFFF', lineW: 2 });
    d.icon(s, 'LuArrowRight', 6.41, y + h / 2 - 0.11, 0.22, 'white');
    d.card(s, 6.9, y, 5.83, h, { fill: 'F2F7FE', line: C.blueLine });
    d.icon(s, icon, 7.15, y + h / 2 - 0.27, 0.54, 'blue');
    s.addText(act, { x: 7.95, y: y + 0.1, w: 4.6, h: h - 0.2, margin: 0, valign: 'middle', fontFace: d.BODY, fontSize: 14.5, color: C.ink, lineSpacingMultiple: 1.04 });
  });
}

// ------------------------------------------------------------------ 23-25. analyses
async function analysisSlide(title, chartFn, desc, concl) {
  const s = await d.content(title, null, NAV.eval);
  d.card(s, 0.6, 1.2, 7.4, 5.5);
  await chartFn(s, 0.85, 1.38, 6.9, 5.15);
  await textCard(s, 8.2, 1.2, 4.53, 1.95, 'Deskripsi visual', 'LuChartColumn', desc, { size: 13 });
  await textCard(s, 8.2, 3.3, 4.53, 3.4, 'Kesimpulan', 'LuLightbulb', concl, { dark: true, size: 13.5 });
  return s;
}
const pct = (v) => v.toFixed(1).replace('.', ',') + '%';
const dec = (v) => v.toFixed(4).replace('.', ',');
const BASE = 'C9C2E5', OURS = '5A3F95';

async function slideAnalysis1() {
  await analysisSlide('Analisis 1: Aksi yang Mirip', async (s, x, y, w, h) => {
    d.bars(s, { x, y, w, h, max: 45, fmt: pct, cats: ['Using\nSmartwatch', 'Checking\nSmartwatch', 'Repeated\nPeeking', 'Looking\nAround'],
      series: [{ name: 'Tanpa optical flow', color: BASE, values: [11.3, 8.2, 39.4, 12.6] }, { name: 'HONEST', color: OURS, values: [6.2, 9.3, 39.4, 9.9], bold: true }], valueSize: 11, catSize: 10.5 });
  },
  'Grafik batang berpasangan untuk empat aksi yang mirip, membandingkan persentase klip yang salah ditebak oleh gabungan final dengan dan tanpa optical flow.',
  'Optical flow **menaikkan F1 gabungan** final dari **0,8362** menjadi **0,8462** dan membantu membedakan aksi yang mirip. Kesalahan pada Using Smartwatch turun hampir setengahnya, dari 11,3% menjadi 6,2%, dan kesalahan pada Looking Around turun dari 12,6% menjadi 9,9%. Repeated Peeking masih menjadi aksi tersulit dengan 39,4% klip yang terlewat.');
}

async function slideAnalysis2() {
  await analysisSlide('Analisis 2: Kecurangan Hanya di Sebagian Video', async (s, x, y, w, h) => {
    // shared legend
    const ser = [{ name: 'Label dari nama folder', color: BASE }, { name: 'Dengan label per detik', color: OURS }];
    let lx = x + 0.1;
    ser.forEach((se) => {
      s.addShape(SH.ROUNDED_RECTANGLE, { x: lx, y: y + 0.1, w: 0.22, h: 0.18, rectRadius: 0.04, fill: { color: se.color }, line: { color: se.color, width: 0 } });
      const tw = 0.3 + se.name.length * 0.082;
      label(s, lx + 0.3, y + 0.03, tw, 0.32, se.name, { size: 10.5, color: C.body, align: 'left' });
      lx += 0.3 + tw + 0.15;
    });
    const panels = [['F1', 1, dec, [0.6692, 0.8126]], ['Salah tuduh pada\nklip menulis', 70, pct, [16.0, 3.3]], ['Klip curang\nyang terlewat', 70, pct, [57.2, 25.9]]];
    const pw = w / 3;
    panels.forEach(([cat, max, fmt, vals], i) => {
      d.bars(s, { x: x + i * pw + 0.08, y: y + 0.45, w: pw - 0.16, h: h - 0.45, max, fmt, legend: false, cats: [cat],
        series: [{ name: ser[0].name, color: BASE, values: [vals[0]] }, { name: ser[1].name, color: OURS, values: [vals[1]], bold: true }], fill: 0.8, valueSize: 11, catSize: 10.5 });
    });
  },
  'Grafik batang yang membandingkan model dengan label dari nama folder dan model dengan label per detik, pada tiga angka: F1, salah tuduh pada klip menulis, dan klip curang yang terlewat.',
  'Label per detik **menaikkan F1** dari **0,6692** menjadi **0,8126**. Dengan label dari nama folder, model belajar bahwa menulis di video curang adalah curang, sehingga 16% klip menulis ikut dituduh curang. Dengan label per detik, angka ini turun menjadi 3,3%, dan klip curang yang terlewat juga turun dari 57,2% menjadi 25,9%.');
}

async function slideAnalysis3() {
  await analysisSlide('Analisis 3: Kamera Side Lebih Sulit Dibaca', async (s, x, y, w, h) => {
    d.bars(s, { x, y, w, h, max: 1, fmt: dec, cats: ['Kamera front', 'Kamera side'],
      series: [{ name: 'DINOv3 fine-tuned', color: BASE, values: [0.8346, 0.7606] }, { name: 'HONEST', color: OURS, values: [0.8609, 0.8319], bold: true }], valueSize: 11.5, catSize: 11 });
  },
  'Grafik batang F1 kamera front dan side untuk DINOv3 fine-tuned dan gabungan final.',
  'Gabungan final **menaikkan F1** kamera side paling banyak, dari **0,7606** menjadi **0,8319**, sehingga selisih front dan side mengecil dari 0,074 menjadi 0,029. Pose, optical flow, dan model urutan frame membuat gerakan tetap terbaca walaupun wajah peserta terlihat dari samping.');
}

// ------------------------------------------------------------------ 26-28. deployment (content to be filled by the team)
async function slideDeploy(title, icon) {
  const s = await d.content(title, null, NAV.deploy);
  s.addShape(SH.ROUNDED_RECTANGLE, { x: 0.6, y: 1.25, w: 12.133, h: 5.45, rectRadius: 0.16, fill: { color: 'FFFFFF', transparency: 45 }, line: { color: 'C9C1E3', width: 1.25, dashType: 'dash' } });
  d.icon(s, icon, 6.267, 3.6, 0.8, 'pinkDark');
}
async function slideDemo() {
  const s = await d.content('Demo', null, NAV.deploy);
  const w = 9.4, h = w * 9 / 16 * 0.98, x = (13.333 - w) / 2;
  await d.gradRect(s, x, 1.25, w, h, 0.16, C.navy, C.navy2, 'diag');
  s.addText('', { shape: SH.OVAL, x: 6.667 - 0.55, y: 1.25 + h / 2 - 0.55, w: 1.1, h: 1.1, fill: { color: 'FFFFFF', transparency: 15 }, line: { color: 'FFFFFF', width: 0 } });
  d.icon(s, 'LuPlay', 6.667 - 0.27, 1.25 + h / 2 - 0.27, 0.54, 'pinkDark');
}

// ------------------------------------------------------------------ closing section: plans and conclusion
/** Gray italic run for text the team still has to fill in. */
const todo = (t) => ({ text: t, options: { fontFace: d.BODY, fontSize: 15, italic: true, color: '8C88AD' } });
async function slidePlan() {
  const s = await d.content('Rencana Pengembangan', null, NAV.none, null, 'Penutup');
  const cw = 5.98, gap = 0.173, y0 = 1.3;
  const cols = [
    ['LuCpu', 'Rencana pengembangan model', [
      '**Model yang lebih ringan.** HONEST memakai 6 komponen dengan DINOv3 ViT-H+ yang besar. Membuat model yang lebih kecil yang dilatih untuk meniru jawaban HONEST (distillation), **agar sistem bisa berjalan di laptop berspesifikasi rendah**.',
      '**Data yang lebih beragam.** Tambah variasi yang beragam peserta, sudut kamera, ruangan, dan kondisi cahaya, **agar model mengenali gerakan curang** dari lebih banyak orang.',
      '**Menyesuaikan kondisi kelas.** Data saat ini berisi satu peserta per video, sedangkan kelas asli berisi banyak peserta. Model dilatih dengan video kelas **agar tetap mengenali gerakan curang saat peserta terlihat kecil atau tertutup peserta lain**.',
    ]],
    ['LuMonitorSmartphone', 'Rencana pengembangan sistem', null],
  ];
  const bodyY = y0 + 0.78, cardH = 1.45, cardGap = 0.17, bodyH = 3 * cardH + 2 * cardGap;
  for (const [i, [icon, head, items]] of cols.entries()) {
    const x = 0.6 + i * (cw + gap);
    await d.darkCard(s, x, y0, cw, 0.62);
    cardTitle(s, x + 0.24, y0 + 0.12, cw - 0.48, head, icon, { dark: true, size: 14 });
    if (items) items.forEach((t, k) => stepCard(s, x, bodyY + k * (cardH + cardGap), cw, cardH, k + 1, t, { size: 14, center: true }));
    else s.addShape(SH.ROUNDED_RECTANGLE, { x, y: bodyY, w: cw, h: bodyH, rectRadius: 0.16, fill: { color: 'FFFFFF', transparency: 45 }, line: { color: 'C9C1E3', width: 1.25, dashType: 'dash' } });
  }
}
async function slideConclusion() {
  const s = await d.content('Kesimpulan', null, NAV.none, null, 'Penutup');
  const rows = [
    ['LuScale', 'Menjaga nilai tetap adil.', [{ text: 'HONEST ', options: { fontFace: d.BODY, fontSize: 15, bold: true, color: C.ink } }, { text: 'berhasil menjaga nilai tetap adil dengan cara kesulitan dari EDA berhasil ditangani dan dapat meraih sekitar ' }, { text: 'F1-Macro 0,85-0,9', options: { fontFace: d.BODY, fontSize: 17, bold: true, color: C.pinkDark } }, { text: ' pada data validasi dan uji yang mana sudah cukup untuk standar industri.' }]],
    ['LuScanEye', 'Membantu pengawas secara langsung.', [{ text: 'HONESTWATCH ', options: { fontFace: d.BODY, fontSize: 15, bold: true, color: C.ink } }, { text: 'melihat video ujian yang diunggah dan menandai waktu yang perlu diperiksa, sehingga pengawas cukup melihat bagian tersebut. ' }, todo('(Lengkapi setelah sistemnya jadi, misalnya dengan berapa lama satu video diproses.)')]],
    ['LuMonitorSmartphone', 'Bisa dipakai di semua perangkat.', [todo('(Isi setelah deploy: misalnya model berjalan di server sehingga guru cukup membuka sistem dari laptop apa pun, atau hasil uji kecepatan di laptop spesifikasi rendah.)')]],
  ];
  const y0 = 1.3, rh = 1.67, rg = 0.17, headW = 3.55;
  rows.forEach(([icon, head, body], i) => {
    const y = y0 + i * (rh + rg);
    d.card(s, 0.6, y, 12.133, rh);
    numBadge(s, 0.85, y + rh / 2 - 0.25, i + 1, 0.5, { size: 15 });
    d.icon(s, icon, 1.55, y + rh / 2 - 0.22, 0.44, 'blue');
    s.addText(head, { x: 2.15, y, w: headW - 1.55, h: rh, margin: 0, valign: 'middle', fontFace: d.HEAD, fontSize: 16, bold: true, color: C.navy });
    s.addShape(SH.LINE, { x: 0.6 + headW + 0.15, y: y + 0.25, w: 0, h: rh - 0.5, line: { color: C.pinkLine, width: 1.25 } });
    const runs = body.map((r) => (r.options ? r : { text: r.text, options: { fontFace: d.BODY, fontSize: 15, color: C.body } }));
    s.addText(runs, { x: 0.6 + headW + 0.4, y, w: 12.133 - headW - 0.65, h: rh, margin: 0, valign: 'middle', lineSpacingMultiple: 1.08 });
  });
}

// ------------------------------------------------------------------ system name (JOINTS-style divider)
async function slideSystemName() {
  const s = d.darkSlide();
  s.addText([
    { text: 'HONEST', options: { color: C.pinkOnDark } },
    { text: 'WATCH', options: { color: C.blue } },
  ], { x: 0.6, y: 2.5, w: 12.133, h: 1.5, margin: 0, align: 'center', valign: 'middle', fontFace: d.HEAD, fontSize: 80, bold: true, charSpacing: 2 });
  await d.gradRect(s, 6.667 - 1.3, 4.15, 2.6, 0.06, 0.03, C.pink, C.blue, 'h');
  const hl = { bold: true, color: C.blue }, rest = { color: 'FFFFFF' };
  s.addText([
    { text: 'HONEST', options: { bold: true, color: C.pinkOnDark } }, { text: ' + ', options: rest },
    { text: 'W', options: hl }, { text: 'atching, ', options: rest },
    { text: 'A', options: hl }, { text: 'lerting, ', options: rest },
    { text: 'T', options: hl }, { text: 'imestamping, and ', options: rest },
    { text: 'CH', options: hl }, { text: 'ecking', options: rest },
  ], { x: 0.6, y: 4.4, w: 12.133, h: 0.6, margin: 0, align: 'center', valign: 'middle', fontFace: d.HEAD, fontSize: 22, bold: true });
  s.addText(String(d.state.page), { x: 12.13, y: 7.08, w: 0.6, h: 0.3, align: 'right', valign: 'middle', margin: 0, fontFace: d.BODY, fontSize: 11.5, bold: true, color: 'DCD6F2' });
}

// ------------------------------------------------------------------ 29. closing
async function slideClosing() {
  const s = d.darkSlide();
  s.addImage({ path: F('dataslayer_logo.png'), x: 6.667 - 0.6, y: 2.3, w: 1.2, h: 1.2 });
  s.addText('Terima kasih', { x: 0.6, y: 3.7, w: 12.133, h: 1.35, margin: 0, align: 'center', valign: 'middle', fontFace: d.HEAD, fontSize: 64, bold: true, color: 'FFFFFF' });
  await d.gradRect(s, 6.667 - 1.3, 5.15, 2.6, 0.06, 0.03, C.pink, C.blue, 'h');
}

// ------------------------------------------------------------------ appendix
async function slideAppendixDivider() {
  const s = d.darkSlide();
  s.addText('Appendix', { x: 0.6, y: 3.04, w: 12.133, h: 1.3, margin: 0, align: 'center', valign: 'middle', fontFace: d.HEAD, fontSize: 60, bold: true, color: 'FFFFFF' });
  await d.gradRect(s, 6.667 - 1.3, 4.39, 2.6, 0.06, 0.03, C.pink, C.blue, 'h');
  s.addText(String(d.state.page), { x: 12.13, y: 7.08, w: 0.6, h: 0.3, align: 'right', valign: 'middle', margin: 0, fontFace: d.BODY, fontSize: 11.5, bold: true, color: 'DCD6F2' });
}
function apxTable(s, y, colW, rows, size = 9.5, rowH) { d.table(s, 0.6, y, colW, rows, { size, rowH }); }
const B = (t) => ({ text: t, bold: true, color: C.navy });

async function apxLabel() {
  const s = await d.content('Appendix: Pemotongan dan Pelabelan Klip', 'Detail dan alasan lengkap setiap langkah pelabelan', null);
  apxTable(s, 1.55, [2.3, 4.95, 4.883], [
    ['Langkah', 'Detail', 'Alasan'],
    [B('Pemotongan per detik'), 'Video latih dipotong per 30 frame (frame 0-29, 30-59, dan seterusnya), sama seperti bentuk data uji.', 'Data uji berupa potongan 1 detik, sehingga model belajar dan diuji pada satuan yang sama.'],
    [B('Penandaan waktu mulai aksi'), '95 dari 104 video curang kamera front berhasil ditandai, dengan rata-rata detik ke-7,4 (rentang 4,75 sampai 8,75 detik). 9 video front yang gagal ditandai beserta pasangan side-nya (18 video) dibuang.', 'Di video curang peserta menulis dulu, sehingga waktu mulai diperlukan agar detik menulis berlabel normal. Video yang gagal ditandai dibuang, sehingga semua klip latih punya label per detik yang jelas.'],
    [B('Penyesuaian kamera side'), 'Waktu mulai kamera side = waktu mulai kamera front + 0,5 detik.', 'Kamera side merekam aksi yang sama dengan jeda sekitar 0,5 detik, sehingga klip side di sekitar batas mendapat label yang sesuai dengan yang terlihat.'],
    [B('Label 2 kelas'), 'Klip berlabel curang jika titik tengah klip sudah melewati waktu mulai aksi. Hasilnya 6.166 klip, dengan 24,6% klip curang.', 'Klip di batas berisi campuran menulis dan aksi curang, sehingga titik tengah klip dipakai sebagai penentu.'],
    [B('Label 8 aksi'), 'Video curang: sebelum waktu mulai berlabel Writing Answers, sesudahnya berlabel aksi video itu, dan klip dalam 0,5 detik di sekitar waktu mulai dibuang. Video normal: sebelum detik 4,25 berlabel Writing Answers, sesudah detik 9,75 berlabel aksi video itu, dan bagian tengah dibuang.', 'Klip di sekitar batas berisi campuran dua aksi, sehingga dibuang agar model 8 aksi belajar dari contoh yang bersih. Video normal memakai batas aman 4,25 dan 9,75 detik sebagai pengganti waktu mulai.'],
  ], 12.5);
}

async function apxFormat() {
  const s = await d.content('Appendix: Format Frame dan Augmentasi', 'Detail dan alasan lengkap penyamaan format frame dan augmentasi gambar', null);
  apxTable(s, 1.55, [2.3, 4.95, 4.883], [
    ['Langkah', 'Detail', 'Alasan'],
    [B('Penyamaan resolusi'), 'Frame latih 1280×720 diperkecil ke 640×360, lalu disimpan sebagai JPEG kualitas 90.', 'Data uji beresolusi 640×360 dengan kompresi JPEG, sehingga model belajar dari kualitas gambar yang sama.'],
    [B('Ukuran input'), 'Frame diubah ke 224×400 piksel sebelum masuk DINOv3.', 'Perbandingan lebar dan tinggi frame asli (16:9) tetap terjaga, sehingga bentuk tubuh peserta tetap sama.'],
    [B('15 frame per detik'), 'Saat fine-tune, diambil setiap frame kedua dari 30 frame. Saat prediksi, semua 30 frame data uji dipakai.', 'Gerakan dalam 1 detik sudah terwakili, dan latihan menjadi dua kali lebih cepat.'],
    [B('Frame menulis dikurangi'), 'Di setiap epoch fine-tune, frame Writing Answers diambil acak sepertiganya.', 'Frame menulis paling banyak, sehingga dikurangi agar jumlah contoh tiap aksi lebih seimbang.'],
    [B('Flip horizontal'), 'Frame dicerminkan kiri-kanan secara acak.', 'Meniru arah hadap peserta yang berbeda.'],
    [B('Weather'), 'Kabut, bayangan, silau, hujan, dan salju, masing-masing muncul secara acak.', 'Menambah gangguan gambar, sehingga model tetap tepat pada gambar yang kurang jelas.'],
    [B('Hide'), 'Erase, cutout, griddrop, dan coarse dropout, masing-masing muncul secara acak.', 'Meniru bagian tubuh yang tertutup, seperti tangan yang tertutup badan di kamera side.'],
  ], 13, [0.36, 0.8, 0.84, 0.8, 0.6, 0.36, 0.6, 0.6]);
}

async function apxValid() {
  const s = await d.content('Appendix: Skema Validasi', 'Pembagian peserta, jumlah klip, dan proporsi klip curang di setiap fold', null);
  const pctB = (t) => ({ text: t, align: 'center', bold: true, color: C.pinkDark });
  const ctr = (t) => ({ text: t, align: 'center' });
  apxTable(s, 1.6, [1.4, 4.5, 1.8, 1.8, 2.633], [
    ['Fold', 'Peserta', { text: 'Jumlah peserta', align: 'center' }, { text: 'Jumlah klip', align: 'center' }, { text: 'Klip curang', align: 'center' }],
    [B('Fold 1'), '3, 7, 9, 10, 21, 22', ctr('6'), ctr('1.364'), pctB('24,3%')],
    [B('Fold 2'), '8, 13, 14, 17, 18', ctr('5'), ctr('1.207'), pctB('24,9%')],
    [B('Fold 3'), '1, 2, 11, 16, 23', ctr('5'), ctr('1.210'), pctB('25,0%')],
    [B('Fold 4'), '4, 15, 19, 24, 25', ctr('5'), ctr('1.208'), pctB('25,2%')],
    [B('Fold 5'), '5, 6, 12, 20, 26', ctr('5'), ctr('1.177'), pctB('23,4%')],
    [B('Total'), '26 peserta', ctr('26'), ctr('6.166'), pctB('24,6%')],
  ], 11, 0.55);
  await textCard(s, 0.6, 5.5, 12.133, 1.15, 'Cara pembagian', 'LuSplit', 'StratifiedGroupKFold dengan 5 fold (random_state 42): peserta sebagai grup dan aksi sebagai dasar proporsi. Skor validasi di slide benchmark dan analisis 1 dan 3 dihitung pada Fold 1, sedangkan analisis 2 memakai kelima fold.', { size: 12 });
}

async function apxArch() {
  const s = await d.content('Appendix: Arsitektur Lengkap', 'Ukuran input dan output setiap bagian arsitektur', null);
  apxTable(s, 1.55, [2.75, 4.3, 5.083], [
    ['Bagian', 'Input', 'Output'],
    [B('DINOv3 ViT-H+ (beku)'), 'Frame 224×400', '2.560 angka per frame (token CLS 1.280 + rata-rata token patch 1.280)'],
    [B('LeVJEPA (beku)'), 'Klip 30 frame, dibaca sebagai dua bagian selang-seling (frame ganjil dan genap)', '1.024 angka per frame, ditambah 2 token ringkasan klip'],
    [B('RT-DETR + ViTPose'), 'Frame', '17 titik tubuh, diubah menjadi 19 sinyal pose per frame'],
    [B('Optical flow'), 'Dua frame berurutan', 'v2: 27 angka per frame, v3 sampai v6: 72 angka per frame'],
    [B('FE1'), 'Fitur gambar (PCA 128) + pose 19 + satu versi optical flow', 'Deret 30 × 174 (v2) atau 30 × 219 (v3 sampai v6)'],
    [B('FE2'), 'Fitur LeVJEPA dan pose satu klip', '4.096 + 57 = 4.153 angka per klip'],
    [B('DINOv3 fine-tuned 12 dan 20 blok'), 'Frame 224×400 (15 frame per detik saat latihan, 30 frame saat prediksi)', 'Peluang 8 aksi per frame, dirata-rata per klip'],
    [B('Head × 5 versi optical flow'), '5 set fitur FE1, satu per versi optical flow', '5 skor, dirata-rata berbobot 0,2 / 0,2 / 0,4 / 0,1 / 0,1 (v2 sampai v6)'],
    [B('Gabungan akhir'), '6 skor curang', 'Rata-rata berbobot 2, 2, 1, 1, 1, 1 (total 8), skor > 0,68 berarti curang'],
  ], 12.5, [0.33, 0.58, 0.56, 0.33, 0.57, 0.53, 0.33, 0.57, 0.55, 0.55]);
}

async function apxFeatures() {
  const s = await d.content('Appendix: Fitur Pose dan Optical Flow', '19 sinyal pose dan 5 versi optical flow', null);
  apxTable(s, 1.55, [1.15, 0.6, 4.1], [
    ['Kelompok', { text: 'Isi', align: 'center' }, 'Sinyal'],
    [B('Kepala'), { text: '4', align: 'center' }, 'Arah toleh kepala (hidung terhadap telinga), arah toleh dari mata, tinggi kepala terhadap bahu, beda keterlihatan telinga kiri dan kanan'],
    [B('Tangan'), { text: '9', align: 'center' }, 'Jarak kedua pergelangan, jarak tangan terdekat ke wajah, posisi pergelangan kiri dan kanan terhadap bahu (x, y), tinggi siku kiri dan kanan, keyakinan deteksi pergelangan'],
    [B('Badan'), { text: '4', align: 'center' }, 'Posisi tengah bahu (x, y), kemiringan bahu, lebar bahu'],
    [B('Kecepatan'), { text: '2', align: 'center' }, 'Kecepatan kepala dan kecepatan tangan antar frame'],
  ], 12, [0.4, 0.85, 1.05, 0.7, 0.7]);
  label(s, 0.6, 5.5, 5.85, 0.8, 'Semua posisi diukur relatif terhadap kotak orang dari RT-DETR, sehingga hasilnya sama untuk peserta yang dekat maupun jauh dari kamera.', { size: 12, align: 'left', valign: 'top', color: C.body });
  d.table(s, 6.65, 1.55, [0.75, 1.15, 2.3, 0.9, 0.983], [
    ['Versi', 'Model', 'Area', { text: 'Ukuran', align: 'center' }, { text: 'Bobot', align: 'center' }],
    [B('v2'), 'RAFT-small', 'Badan, bahu, dan siku', { text: '27', align: 'center' }, { text: '0,2', align: 'center', bold: true, color: C.pinkDark }],
    [B('v3'), 'RAFT-small', 'Crop kepala dan pergelangan tangan', { text: '72', align: 'center' }, { text: '0,2', align: 'center', bold: true, color: C.pinkDark }],
    [B('v4'), 'RAFT-large', 'Crop kepala dan pergelangan tangan', { text: '72', align: 'center' }, { text: '0,4', align: 'center', bold: true, color: C.pinkDark }],
    [B('v5'), 'RAFT-large', 'Crop kepala dan pergelangan, frame dibandingkan dengan 2 frame sesudahnya', { text: '72', align: 'center' }, { text: '0,1', align: 'center', bold: true, color: C.pinkDark }],
    [B('v6'), 'SEA-RAFT', 'Crop kepala dan pergelangan tangan', { text: '72', align: 'center' }, { text: '0,1', align: 'center', bold: true, color: C.pinkDark }],
  ], { size: 12, rowH: [0.4, 0.5, 0.62, 0.62, 0.95, 0.62] });
  label(s, 6.65, 5.5, 6.08, 0.8, 'Ukuran = jumlah angka gerakan per frame. v4 mendapat bobot terbesar karena paling kuat di data validasi.', { size: 12, align: 'left', valign: 'top', color: C.body });
}

async function apxFe() {
  const s = await d.content('Appendix: Detail Feature Engineering', 'Ukuran fitur di FE1 dan FE2, dan alasan sebaran dan selisih dipakai bersama', null);
  await textCard(s, 0.6, 1.55, 3.95, 3.35, 'FE1', 'LuLayers', [
    'PCA 128 komponen dihitung dari 60.000 frame sampel data latih.',
    'Skala tiap komponen PCA disamakan, lalu rata-rata klip dikurangkan (centering).',
    'Pose dan optical flow distandardisasi, lalu nilai ekstrem dipotong di ±5.',
    'Concat per frame: 128 + 19 + 27 = 174 (v2) atau 128 + 19 + 72 = 219 (v3 sampai v6).'], { bullet: true, size: 11.5 });
  await textCard(s, 4.7, 1.55, 3.95, 3.35, 'FE2', 'LuListChecks', [
    'LeVJEPA: rata-rata, sebaran, dan rata-rata selisih antar frame (3 × 1.024), ditambah rata-rata 2 token ringkasan (1.024), total 4.096 angka.',
    'Pose: 19 sinyal × 3 ringkasan = 57 angka.',
    'Total 4.153 angka per klip, lalu distandardisasi.'], { bullet: true, size: 11.5 });
  // why both spread and diff
  d.card(s, 8.8, 1.55, 3.93, 5.1);
  cardTitle(s, 9.0, 1.68, 3.6, 'Sebaran dan selisih', 'LuChartLine');
  const panel = (y, title, pts, col) => {
    label(s, 9.0, y, 3.5, 0.28, title, { size: 11, align: 'left', bold: true, color: C.navy });
    const px = 9.05, pw = 3.45, ph = 0.85, py = y + 0.34;
    s.addShape(SH.RECTANGLE, { x: px, y: py, w: pw, h: ph, fill: { color: C.soft }, line: { color: C.line, width: 0.75 } });
    for (let i = 0; i < pts.length - 1; i++) d.seg(s, px + 0.1 + pts[i][0] * (pw - 0.2), py + ph - 0.1 - pts[i][1] * (ph - 0.2), px + 0.1 + pts[i + 1][0] * (pw - 0.2), py + ph - 0.1 - pts[i + 1][1] * (ph - 0.2), { color: col, width: 2 });
  };
  panel(2.2, 'Peserta A menoleh pelan', [[0, 0], [1, 1]], C.blueDark);
  const zig = []; for (let i = 0; i <= 8; i++) zig.push([i / 8, 0.22 + 0.56 * (i % 2)]);
  panel(3.5, 'Peserta B melirik bolak-balik', zig, C.pink);
  s.addText('Sebaran keduanya mirip, tetapi rata-rata selisih antar frame peserta B jauh lebih besar. Inilah beda Looking Around dan Repeated Peeking, sehingga kedua ringkasan dipakai bersama.',
    { x: 9.0, y: 4.85, w: 3.55, h: 1.7, margin: 0, valign: 'top', fontFace: d.BODY, fontSize: 11.5, color: C.body, lineSpacingMultiple: 1.04 });
  await textCard(s, 0.6, 5.05, 8.05, 1.6, 'Kenapa PCA dan centering', 'LuLightbulb', 'Data latih hanya berasal dari 26 peserta, sehingga input yang besar membuat model urutan frame mudah menghafal. PCA meringkas 2.560 angka menjadi 128 angka yang paling membedakan antar frame, dan centering membuang tampilan yang tetap selama 1 detik (baju, ruangan, sudut kamera), sehingga yang tersisa adalah gerakan.', { size: 11.5, dark: true });
}

async function apxConfig() {
  const s = await d.content('Appendix: Konfigurasi Lengkap', 'Detail struktur dan pelatihan tiap komponen, serta cara skor digabung', null);
  apxTable(s, 1.55, [2.9, 9.233], [
    ['Komponen', 'Detail'],
    [B('DINOv3 fine-tuned 12 dan 20 blok'), 'Head BatchNorm, Dropout 0,2, Linear 2.560 ke 8. AdamW (blok 2e-5, head 1e-3, weight decay 0,05), warmup lalu cosine, bobot kelas (1/frekuensi)^0,5, label smoothing 0,1, grad clip 1,0, EMA di 20% langkah terakhir. 2 epoch, batch 16, 100% data latih.'],
    [B('BiGRU'), 'Dropout 0,2, Linear 96 + GELU, BiGRU 96 unit 2 arah, gabungan rata-rata dan maksimum antar frame, Dropout 0,3, output.'],
    [B('Transformer encoder'), 'Linear 64 + posisi frame, encoder 2 lapis (4 head, feed-forward 128, dropout 0,2, pre-norm), gabungan rata-rata dan maksimum, Dropout 0,3, output.'],
    [B('Pelatihan model urutan frame'), '25 epoch, batch 128, AdamW 1e-3 (weight decay 0,05), OneCycle maksimum 2e-3, noise 0,1 pada input. Binary cross entropy untuk 2 kelas, cross entropy dengan label smoothing 0,1 untuk 8 aksi. 5 fold × 3 seed.'],
    [B('Logistic Regression'), 'StandardScaler, C = 0,001, max_iter 3000, 5 fold.'],
    [B('Gabungan akhir'), 'Skor tiap model diubah menjadi posisinya dibanding skor klip validasi (0 sampai 1), sehingga skala semua model sama. Skor lalu dirata-rata berbobot: 2 model fine-tuned (bobot 2), Logistic Regression (bobot 1), dan 3 head urutan frame × 5 versi optical flow (total bobot 1 per head), sehingga ada 18 model. Klip dengan skor > 0,68 ditebak curang.'],
  ], 13, [0.36, 0.9, 0.64, 0.66, 0.88, 0.42, 1.08]);
}

async function apxBench() {
  const s = await d.content('Appendix: Benchmark Tambahan', 'Skor validasi untuk satu versi optical flow dan varian lain yang diuji', null);
  d.card(s, 0.6, 1.55, 5.3, 4.75);
  cardTitle(s, 0.82, 1.65, 4.9, 'Satu versi optical flow di semua head', 'LuGauge');
  await imgW(s, F('tbl_apx_flow.png'), 0.85, 2.2, 4.8);
  d.card(s, 6.1, 1.55, 6.633, 4.75);
  cardTitle(s, 6.32, 1.65, 6.2, 'Varian lain yang diuji', 'LuFlag');
  await imgW(s, F('tbl_apx_variants.png'), 6.35, 2.2, 6.15);
}

// ------------------------------------------------------------------ build
(async () => {
  d.loadIcons(ICONS);
  await d.prepareIcons();
  const only = process.env.ONLY ? process.env.ONLY.split(',') : null;
  if (only) {  // debug: build only the named slide functions
    for (const name of only) await eval(name)();
    console.log('wrote', await d.save(OUT));
    return;
  }
  await slideCover();
  await slideProblem();
  await slideGoal();
  await slideCrisp();
  await slideData();
  await slideEda1();
  await slideEda2();
  await slideEda3();
  await slideEdaSummary();
  await slideClips();
  await slideFormat();
  await slideAug();
  await slideValid();
  await slideArch();
  await slideComponents();
  await slideRelations();
  await slideFe1();
  await slideFe2();
  await slideConfig();
  await slideBenchModel();
  await slideBenchConfig();
  await slideAnalysisMap();
  await slideAnalysis1();
  await slideAnalysis2();
  await slideAnalysis3();
  await slideSystemName();
  await slideDeploy(['Alur Kerja Sistem ', { text: 'HONEST', color: C.pink }, { text: 'WATCH', color: C.blue }], 'LuWorkflow');
  await slideDeploy('Tech Stack', 'LuLayers');
  await slideDemo();
  await slidePlan();
  await slideConclusion();
  await slideClosing();
  await slideAppendixDivider();
  const first = d.state.page + 1;
  if (first !== APX.label) throw new Error(`appendix starts at ${first}, links expect ${APX.label}`);
  await apxLabel();
  await apxFormat();
  await apxValid();
  await apxArch();
  await apxFeatures();
  await apxFe();
  await apxConfig();
  await apxBench();
  console.log('slides:', d.state.page);
  console.log('wrote', await d.save(OUT));
})().catch((e) => { console.error(e); process.exit(1); });
