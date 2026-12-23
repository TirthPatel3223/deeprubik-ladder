// Helpers over docx-js that imitate a LaTeX article: Latin Modern, justified text with paragraph indents,
// numbered black headings, booktabs tables, numbered equations, "Figure n:" captions.
const fs = require("fs");
const path = require("path");
const d = require("docx");
const { Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType,
        HeadingLevel, TabStopType, LineRuleType } = d;
const EXACT = (pt) => ({ line: Math.round(pt * 20), lineRule: LineRuleType.EXACT });

const FONT = "LM Roman TT";
const MONO = "LM Mono TT";
const PAGE_W = 8640;          // 6.0 in text width (1.25 in margins on US Letter)
const INDENT = 340;           // paragraph indent, about 1.5 em at 11 pt
let FIGDIR = "";
let figN = 0, tabN = 0, eqN = 0;
let noIndent = true;          // LaTeX: the first paragraph after a heading or display is not indented
const setFigDir = (p) => { FIGDIR = p; };

// x^58, 2^{64}, h_k, S_(i+1), G_{k-1}: typeset as real super/subscripts, as LaTeX would.
const smart = (t) => t.replace(/"([^"]*)"/g, "\u201C$1\u201D").replace(/'/g, "\u2019");
function plain(text, { sup, ...base }, out) {          // sup: the size of superscripts, if they carry the result
  text = smart(text);
  const re = /(?<![A-Za-z0-9])([A-Za-z])_(\{[^}]+\}|\([^)]+\)|[A-Za-z0-9]+)|\^(\{[^}]+\}|-?\d+(?:\.\d+)?)/g;
  let last = 0, m;
  const strip = (t) => (t.startsWith("{") ? t.slice(1, -1) : t);
  while ((m = re.exec(text)) !== null) {
    if (m[1]) {
      out.push(new TextRun({ text: text.slice(last, m.index) + m[1], ...base }));
      out.push(new TextRun({ text: strip(m[2]), subScript: true, ...base }));
    } else {
      if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
      out.push(new TextRun({ text: strip(m[3]), superScript: true, ...base, ...(sup ? { size: sup } : {}) }));
    }
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
}

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) plain(text.slice(last, m.index), base, out);
    const t = m[0];
    if (t.startsWith("**")) plain(t.slice(2, -2), { ...base, bold: true }, out);
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: MONO, ...base }));
    else plain(t.slice(1, -1), { ...base, italics: true }, out);
    last = m.index + t.length;
  }
  if (last < text.length) plain(text.slice(last), base, out);
  return out;
}

function P(text, opts = {}) {
  const indent = noIndent ? 0 : INDENT;
  noIndent = false;
  return new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED,
                         spacing: { after: 0, ...EXACT(13.6) }, indent: { firstLine: indent }, ...opts });
}
const NOINDENT = () => { noIndent = true; };

// "1. The problem" -> "1  The problem" (LaTeX puts a quad, not a period, after the number)
const latexNum = (t) => t.replace(/^(\d+(?:\.\d+)*)\.?\s+/, "$1\u2003").replace(/^Appendix ([A-Z])\.\s+/, "$1\u2003");
function head(level, text, opts = {}) {
  noIndent = true;
  return new Paragraph({ heading: level, children: [new TextRun(smart(latexNum(text)))], ...opts });
}
const H1 = (t) => head(HeadingLevel.HEADING_1, t);
const H1c = H1;
const H2 = (t) => head(HeadingLevel.HEADING_2, t);
const H3 = (t) => head(HeadingLevel.HEADING_3, t);

const B = (text, level = 0) => { noIndent = true; return new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED,
  numbering: { reference: "bullets", level }, spacing: { before: 40, after: 40, ...EXACT(13.6) } }); };
const N = (text, ref = "steps") => { noIndent = true; return new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED,
  numbering: { reference: ref, level: 0 }, spacing: { before: 40, after: 40, ...EXACT(13.6) } }); };

// Displayed equation, centred, number flush right.
function EQ(text) {
  eqN += 1;
  noIndent = true;
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: PAGE_W / 2 }, { type: TabStopType.RIGHT, position: PAGE_W }],
    spacing: { before: 140, after: 140 },
    children: [new TextRun({ text: "\t" }), ...runs(text), new TextRun({ text: "\t" }), new TextRun({ text: `(${eqN})` })] });
}

// quote environment: indented both sides, no box.
const NOTE = (text) => { noIndent = true; return new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED,
  spacing: { before: 140, after: 140, ...EXACT(13.6) }, indent: { left: 560, right: 560 } }); };

function caption(label, n, text) {
  const plain = text.replace(/[*`]/g, "");
  return new Paragraph({ alignment: plain.length < 95 ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    spacing: { before: 80, after: 220, ...EXACT(12) }, indent: { left: 360, right: 360 }, keepNext: label === "Table",
    children: [new TextRun({ text: `${label} ${n}: `, size: 20 }), ...runs(text, { size: 20 })] });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function FIG(name, text, widthIn = 5.9) {
  figN += 1;
  noIndent = false;
  const file = path.join(FIGDIR, name + ".png");
  const { w, h } = pngSize(file);
  const wpx = Math.round(Math.min(widthIn, 6.0) * 96);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
        transformation: { width: wpx, height: Math.round(wpx * h / w) },
        altText: { title: `Figure ${figN}`, description: text, name } })] }),
    caption("Figure", figN, text),
  ];
}

// booktabs: \toprule (heavy) above the header, \midrule (light) below it, \bottomrule (heavy) at the end.
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = (sz) => ({ style: BorderStyle.SINGLE, size: sz, color: "000000" });

function cell(text, width, { header = false, first = false, last = false, split = false, sup } = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders: { left: NONE, right: NONE,
               top: header ? RULE(10) : NONE,
               bottom: header ? RULE(5) : (last ? RULE(10) : NONE) },
    margins: { top: header ? 60 : (first ? 50 : 20), bottom: header ? 60 : (last ? 60 : 20), left: 80, right: 80 },
    children: String(text).split("\n").map((line) => new Paragraph({ spacing: { after: 0, ...EXACT(11.5) }, keepNext: !last && !split,
      children: runs(line, { size: 19, sup }) })),
  });
}

function TABLE(text, headers, rows, rel, { split = false, sup, block } = {}) {       // block(row): the row starts a block that stays on one page
  if (text) tabN += 1;
  noIndent = false;
  const total = rel.reduce((a, b) => a + b, 0);
  const widths = rel.map((r) => Math.floor(PAGE_W * r / total));
  widths[widths.length - 1] += PAGE_W - widths.reduce((a, b) => a + b, 0);
  const t = new Table({
    width: { size: PAGE_W, type: WidthType.DXA }, columnWidths: widths,
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], { header: true })) }),
           ...rows.map((r, k) => new TableRow({ cantSplit: true,
             children: r.map((c, i) => cell(c, widths[i], { first: k === 0, last: k === rows.length - 1, sup,
               split: block ? k + 1 === rows.length || block(rows[k + 1]) : split })) }))],
  });
  return [...(text ? [caption("Table", tabN, text)] : []), t, new Paragraph({ spacing: { after: 160 }, children: [] })];
}

// Bibliography entry: hanging indent, as in an author-year LaTeX bibliography.
const REF = (text) => new Paragraph({ children: runs(text, { size: 20 }), alignment: AlignmentType.LEFT,
  spacing: { after: 80, ...EXACT(12) }, indent: { left: 400, hanging: 400 } });

module.exports = { d, P, H1, H1c, H2, H3, B, N, EQ, NOTE, FIG, TABLE, REF, NOINDENT, runs, setFigDir, FONT, MONO, PAGE_W };
