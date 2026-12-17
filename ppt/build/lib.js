'use strict';
/**
 * Deck helpers for the Data Slayer 4.0 deck: the JOINTS layout (title, rule, one sentence, bottom navigation, cards)
 * in the data-slayer.com palette (navy and plum with pastel pink and blue) on a thin blue-lavender-pink background.
 * Geometry is in inches on a 13.333 x 7.5 slide.
 */
const path = require('path');
const PptxGenJS = require('pptxgenjs');
const sharp = require('sharp');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const lu = require('react-icons/lu');

const ROOT = path.resolve(__dirname, '..', '..');
const FIG = path.join(ROOT, 'ppt', 'figures');
const DK = path.join(FIG, 'deck');

const C = {
  navy: '1E2766', navy2: '5A3F95', ink: '27234A', body: '35314F', dim: '6B6889', gray: '8A86A3',
  pink: 'E07BB9', pinkDark: 'B03A86', pinkSoft: 'FCE6F2', pinkLine: 'F2B8D9', pinkOnDark: 'F7B5DE',
  blue: '79AEE5', blueDark: '2F6FB3', blueSoft: 'E4F0FC', blueLine: 'B9D6F3', blueOnDark: 'B7DAFF',
  line: 'E2DCF2', soft: 'F6F3FC', white: 'FFFFFF',
};
const HEAD = 'Montserrat';
const BODY = 'Poppins';
const W = 13.333, H = 7.5;
const X0 = 0.6, CW = 12.133;
const PX = 150;

function svgGrad(w, h, r, c1, c2, dir = 'diag') {
  const [x2, y2] = dir === 'h' ? [1, 0] : dir === 'v' ? [0, 1] : [1, 1];
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><defs><linearGradient id="g" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="#${c1}"/><stop offset="1" stop-color="#${c2}"/></linearGradient></defs><rect width="${w}" height="${h}" rx="${r}" fill="url(#g)"/></svg>`;
}

function createDeck(opts) {
  const pres = new PptxGenJS();
  pres.layout = 'LAYOUT_WIDE';
  pres.title = opts.title;
  pres.author = opts.author || '';
  const sections = opts.sections;
  const state = { page: 0 };
  const cache = new Map();
  const icons = new Map();

  async function grad(w, h, r, c1, c2, dir) {
    const key = [w, h, r, c1, c2, dir].join('|');
    if (!cache.has(key)) {
      const png = await sharp(Buffer.from(svgGrad(Math.max(2, Math.round(w * PX)), Math.max(2, Math.round(h * PX)), Math.round(r * PX), c1, c2, dir))).png().toBuffer();
      cache.set(key, 'image/png;base64,' + png.toString('base64'));
    }
    return cache.get(key);
  }
  /** Gradient rectangles are rendered with sharp, so callers await them; drawing order then follows code order. */
  async function gradRect(s, x, y, w, h, r, c1, c2, dir) { s.addImage({ data: await grad(w, h, r, c1, c2, dir), x, y, w, h }); }

  function loadIcons(names) {
    for (const n of names) {
      if (!lu[n]) throw new Error('unknown icon ' + n);
      for (const [tag, color] of [['navy', C.navy], ['pink', C.pink], ['pinkDark', C.pinkDark], ['white', 'FFFFFF'], ['pinkOnDark', C.pinkOnDark], ['blue', C.blueDark]]) {
        const svg = renderToStaticMarkup(React.createElement(lu[n], { color: '#' + color, size: '256', strokeWidth: 2 }));
        icons.set(n + ':' + tag, svg);
      }
    }
  }
  const iconData = new Map();
  async function prepareIcons() {
    for (const [k, svg] of icons) {
      const png = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
      iconData.set(k, 'image/png;base64,' + png.toString('base64'));
    }
  }
  function icon(s, name, x, y, size, tag = 'navy') {
    const d = iconData.get(name + ':' + tag);
    if (!d) throw new Error('icon not prepared ' + name + ':' + tag);
    s.addImage({ data: d, x, y, w: size, h: size });
  }

  /** '**bold**' markup to text runs. On light cards bold is navy, on dark cards bold is light pink. */
  function runs(str, o = {}) {
    const size = o.size || 12, color = o.color || C.body, dark = !!o.dark;
    return String(str).split('**').map((t, i) => ({
      text: t,
      options: {
        fontFace: o.face || BODY, fontSize: size, bold: i % 2 === 1 || !!o.bold,
        color: i % 2 === 1 ? (o.boldColor || (dark ? C.pinkOnDark : C.navy)) : color,
      },
    })).filter((r) => r.text.length);
  }
  function paras(list, o = {}) {
    const out = [];
    list.forEach((str, idx) => {
      const rs = runs(str, o);
      rs.forEach((r, j) => {
        if (j === 0 && o.bullet) r.options.bullet = { indent: 13 };
        if (j === 0 && o.numbered) r.options.bullet = { type: 'number', indent: 18 };
        if (j === rs.length - 1 && idx < list.length - 1) r.options.breakLine = true;
        r.options.paraSpaceAfter = o.gap === undefined ? 5 : o.gap;
      });
      out.push(...rs);
    });
    return out;
  }
  const shadow = () => ({ type: 'outer', color: '7D76A8', opacity: 0.18, blur: 8, offset: 2, angle: 90 });

  function card(s, x, y, w, h, o = {}) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w, h, rectRadius: o.r === undefined ? 0.14 : o.r,
      fill: { color: o.fill || 'FFFFFF', transparency: o.transparency || 0 }, line: { color: o.line || C.line, width: o.lineW || 1 },
      shadow: o.flat ? undefined : shadow(),
    });
  }
  async function darkCard(s, x, y, w, h, r = 0.14) { await gradRect(s, x, y, w, h, r, C.navy, C.navy2, 'diag'); }

  function heading(s, x, y, w, text, iconName, o = {}) {
    const dark = !!o.dark;
    let tx = x;
    if (iconName) { icon(s, iconName, x, y + 0.03, 0.34, o.iconTag || (dark ? 'pinkOnDark' : 'pinkDark')); tx = x + 0.46; }
    s.addText(text, { x: tx, y, w: w - (tx - x), h: o.h || 0.42, margin: 0, valign: 'middle', fontFace: HEAD, fontSize: o.size || 15, bold: true, color: dark ? 'FFFFFF' : C.navy });
  }

  function infoCard(s, x, y, w, h, o) {
    card(s, x, y, w, h);
    heading(s, x + 0.22, y + 0.16, w - 0.44, o.heading, o.icon, { size: o.headSize });
    s.addText(paras(o.paras, { size: o.size || 11.5, bullet: o.bullet, gap: o.gap }), { x: x + 0.24, y: y + 0.66, w: w - 0.48, h: h - 0.8, margin: 0, valign: o.valign || 'top', lineSpacingMultiple: 1.05 });
  }
  async function navyCard(s, x, y, w, h, o) {
    await darkCard(s, x, y, w, h);
    heading(s, x + 0.22, y + 0.16, w - 0.44, o.heading, o.icon, { dark: true, size: o.headSize });
    s.addText(paras(o.paras, { size: o.size || 11.5, color: 'FFFFFF', dark: true, bullet: o.bullet, gap: o.gap }), { x: x + 0.24, y: y + 0.66, w: w - 0.48, h: h - 0.8, margin: 0, valign: o.valign || 'top', lineSpacingMultiple: 1.05 });
  }

  // ------------------------------------------------------------------ frames
  async function nav(s, active) {
    s.addShape(pres.shapes.LINE, { x: X0, y: 7.02, w: CW, h: 0, line: { color: 'C9C1E3', width: 0.75 } });
    const x0 = X0, span = 11.45, step = span / sections.length;
    for (let i = 0; i < sections.length; i++) {
      const label = sections[i];
      const cx = x0 + step * (i + 0.5), on = i === active;
      if (on) await gradRect(s, cx - 0.62, 6.985, 1.24, 0.07, 0.035, C.pink, C.blue, 'h');
      s.addText(label, { x: cx - step / 2, y: 7.08, w: step, h: 0.3, align: 'center', valign: 'middle', margin: 0, fontFace: BODY, fontSize: 11.5, bold: on, color: on ? C.ink : C.gray });
    }
    s.addText(String(state.page), { x: 12.13, y: 7.08, w: 0.6, h: 0.3, align: 'right', valign: 'middle', margin: 0, fontFace: BODY, fontSize: 11.5, bold: true, color: C.dim });
  }

  /** Content slide; the small stage label above the title is the active nav section, or `stage` when given. */
  async function content(title, subtitle, active, notes, stage) {
    const s = pres.addSlide();
    state.page += 1;
    s.background = { path: path.join(DK, 'bg_content.png') };
    // a title can be a list of parts; a part {text, color} gets its own color
    const t = Array.isArray(title) ? title.map((p) => (typeof p === 'string' ? { text: p } : { text: p.text, options: { color: p.color } })) : title;
    const stageText = stage || (active !== null && active !== undefined ? sections[active] : null);
    if (stageText) s.addText(stageText, { x: X0, y: 0.14, w: CW, h: 0.26, margin: 0, valign: 'middle', fontFace: BODY, fontSize: 12, bold: true, color: C.pinkDark });
    s.addText(t, { x: X0, y: 0.38, w: CW, h: 0.52, margin: 0, valign: 'middle', fontFace: HEAD, fontSize: 28, bold: true, color: C.ink, fit: 'shrink' });
    await gradRect(s, X0, 0.94, CW, 0.035, 0.0, C.pink, C.blue, 'h');
    // long subtitles drop to 12.5pt so they stay on one line above the content
    if (subtitle) s.addText(subtitle, { x: X0, y: 1.02, w: CW, h: 0.4, margin: 0, valign: 'middle', fontFace: BODY, fontSize: subtitle.length > 110 ? 12.5 : 14, color: C.body });
    if (active !== null && active !== undefined) await nav(s, active);
    else s.addText(String(state.page), { x: 12.13, y: 7.08, w: 0.6, h: 0.3, align: 'right', valign: 'middle', margin: 0, fontFace: BODY, fontSize: 11.5, bold: true, color: C.dim });
    if (notes) s.addNotes(notes);
    s._page = state.page;
    return s;
  }

  function darkSlide() {
    const s = pres.addSlide();
    state.page += 1;
    s.background = { path: path.join(DK, 'bg_dark.png') };
    s._page = state.page;
    return s;
  }

  /** Small "Appendix halaman N" link at the bottom right of the content area. */
  function appendixLink(s, page) {
    s.addText([{ text: 'Appendix halaman ' + page, options: { hyperlink: { slide: page }, color: C.pinkDark, bold: true } }], { x: 9.6, y: 6.68, w: 3.13, h: 0.26, align: 'right', valign: 'middle', margin: 0, fontFace: BODY, fontSize: 10 });
  }

  // ------------------------------------------------------------------ diagram pieces
  function pill(s, x, y, w, h, text, o = {}) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: o.r === undefined ? h / 2 : o.r, fill: { color: o.fill || C.blueSoft }, line: { color: o.line || C.blueLine, width: o.lineW || 1 } });
    if (text) s.addText(runs(text, { size: o.size || 9.5, color: o.color || C.ink, bold: o.bold, boldColor: o.boldColor }), { x: x + 0.04, y, w: w - 0.08, h, align: 'center', valign: 'middle', margin: 0, lineSpacingMultiple: 0.95 });
  }
  function shapeText(s, kind, x, y, w, h, text, o = {}) {
    s.addShape(kind, { x, y, w, h, fill: { color: o.fill || C.pinkSoft }, line: { color: o.line || C.pinkLine, width: 1 } });
    s.addText(runs(text, { size: o.size || 9, color: o.color || C.ink, bold: o.bold }), { x: x + (o.pad || 0.1), y, w: w - 2 * (o.pad || 0.1), h, align: 'center', valign: 'middle', margin: 0, lineSpacingMultiple: 0.95 });
  }
  /** Straight line between two points; arrow at the end unless o.arrow === false. */
  function seg(s, x1, y1, x2, y2, o = {}) {
    const opt = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), line: { color: o.color || '8C88AD', width: o.width || 1.25, dashType: o.dash ? 'dash' : 'solid' } };
    // pptxgenjs writes only the arrow type, so the size attributes ride along in the same string (small head by default)
    if (o.arrow) { const hs = o.headSize || 'sm'; opt.line.endArrowType = `triangle" w="${hs}" len="${hs}`; }
    if (x2 < x1) opt.flipH = true;
    if (y2 < y1) opt.flipV = true;
    s.addShape(pres.shapes.LINE, opt);
  }
  /** Polyline through points [[x, y], ...], arrow on the last segment when o.arrow. */
  function poly(s, pts, o = {}) {
    for (let i = 0; i < pts.length - 1; i++) seg(s, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], { ...o, arrow: o.arrow && i === pts.length - 2 });
  }
  /** Section frame with a tab label, used to group nodes in a diagram. */
  function group(s, x, y, w, h, label, o = {}) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: 'FFFFFF', transparency: o.transparency === undefined ? 35 : o.transparency }, line: { color: o.line || 'CFC6E8', width: 1, dashType: o.dash ? 'dash' : 'solid' } });
    if (label) tab(s, x + 0.1, y - 0.13, label, { ...o, maxW: w - 0.1 });
  }
  /** Small navy tab label (the group heading); o.w fixes its width, o.size its font size. */
  function tab(s, x, y, label, o = {}) {
    const size = o.size || 8.5;
    const tw = o.w || Math.min(o.maxW || 99, 0.12 + label.length * 0.075 * size / 8.5);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: tw, h: 0.26, rectRadius: 0.06, fill: { color: o.tab || C.navy }, line: { color: o.tab || C.navy, width: 0 } });
    s.addText(label, { x, y, w: tw, h: 0.26, align: 'center', valign: 'middle', margin: 0, fontFace: BODY, fontSize: size, bold: true, color: 'FFFFFF' });
    return tw;
  }

  /** Bars drawn with shapes so the labels use Indonesian decimal commas. */
  function bars(s, o) {
    const { x, y, w, h, cats, series } = o;
    const max = o.max, fmt = o.fmt || ((v) => String(v));
    const top = y + (o.legend === false ? 0.05 : 0.42), bottom = y + h - 0.55, ph = bottom - top;
    if (o.legend !== false) {
      let lx = x + 0.1;
      series.forEach((se) => {
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: lx, y: y + 0.1, w: 0.22, h: 0.18, rectRadius: 0.04, fill: { color: se.color }, line: { color: se.color, width: 0 } });
        const tw = 0.3 + se.name.length * 0.082;
        s.addText(se.name, { x: lx + 0.3, y: y + 0.03, w: tw, h: 0.32, margin: 0, valign: 'middle', fontFace: BODY, fontSize: o.legendSize || 10.5, color: C.body });
        lx += 0.3 + tw + 0.15;
      });
    }
    s.addShape(pres.shapes.LINE, { x, y: bottom, w, h: 0, line: { color: 'B8B2D3', width: 1 } });
    const n = cats.length, groupW = w / n, inner = groupW * (o.fill || 0.72), bw = inner / series.length;
    cats.forEach((cat, i) => {
      const gx = x + i * groupW + (groupW - inner) / 2;
      series.forEach((se, j) => {
        const v = se.values[i], bh = Math.max(0.01, ph * v / max), bx = gx + j * bw + 0.03;
        s.addShape(pres.shapes.RECTANGLE, { x: bx, y: bottom - bh, w: bw - 0.06, h: bh, fill: { color: se.color }, line: { color: se.color, width: 0 } });
        s.addText(fmt(v), { x: bx - 0.2, y: bottom - bh - 0.3, w: bw + 0.34, h: 0.28, align: 'center', valign: 'bottom', margin: 0, fontFace: BODY, fontSize: o.valueSize || 10.5, bold: !!se.bold, color: C.ink });
      });
      s.addText(cat, { x: x + i * groupW, y: bottom + 0.05, w: groupW, h: 0.48, align: 'center', valign: 'top', margin: 0, fontFace: BODY, fontSize: o.catSize || 10.5, color: C.body });
    });
    if (o.axisTitle) s.addText(o.axisTitle, { x, y: y + h - 0.02, w, h: 0.01, margin: 0, fontSize: 1, color: 'FFFFFF' });
  }

  /** Native table: navy header, zebra rows, thin row lines. rows[0] is the header. */
  function table(s, x, y, colW, rows, o = {}) {
    const fs = o.size || 10.5;
    const body = rows.map((r, i) => r.map((cell, j) => {
      const head = i === 0;
      const c = typeof cell === 'object' && cell !== null && 'text' in cell ? cell : { text: String(cell) };
      return {
        text: Array.isArray(c.text) ? c.text : c.text,
        options: {
          fontFace: BODY, fontSize: c.size || fs, bold: head || !!c.bold, color: head ? 'FFFFFF' : (c.color || C.ink),
          fill: { color: head ? C.navy : (c.fill || (i % 2 === 0 ? C.soft : 'FFFFFF')) }, align: c.align || (o.align && o.align[j]) || 'left', valign: 'middle',
          border: [{ type: 'none' }, { type: 'none' }, { type: 'solid', pt: 0.5, color: C.line }, { type: 'none' }], margin: [0.04, 0.09, 0.04, 0.09],
        },
      };
    }));
    s.addTable(body, { x, y, colW, rowH: o.rowH, autoPage: false });
  }

  function image(s, file, x, y, w, h, o = {}) {
    if (o.frame !== false) s.addShape(pres.shapes.RECTANGLE, { x: x - 0.03, y: y - 0.03, w: w + 0.06, h: h + 0.06, fill: { color: 'FFFFFF' }, line: { color: o.line || C.line, width: o.lineW || 1 }, shadow: o.shadow ? shadow() : undefined });
    s.addImage({ path: file, x, y, w, h, sizing: { type: 'cover', w, h } });
  }

  async function save(file) {
    await pres.writeFile({ fileName: file });
    return file;
  }

  return { pres, C, W, H, X0, CW, HEAD, BODY, DK, FIG, state, runs, paras, card, darkCard, gradRect, loadIcons, prepareIcons, icon, heading, infoCard, navyCard, content, darkSlide, appendixLink, pill, shapeText, seg, poly, group, tab, bars, table, image, save, shadow };
}

module.exports = { createDeck, C };
