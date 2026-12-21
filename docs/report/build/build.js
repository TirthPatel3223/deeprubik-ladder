const fs = require("fs");
const lib = require("./lib");
const { d } = lib;
const { Document, Packer, Footer, Paragraph, TextRun, PageNumber, AlignmentType, LevelFormat } = d;
lib.setFigDir(process.argv[2]);
const out = process.argv[3];
const body = [...require("./content1")(), ...require("./content2")(), ...require("./content3")()];
const numbered = (ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.RIGHT,
  style: { paragraph: { indent: { left: 560, hanging: 300 } } } }] });
const F = lib.FONT;
const heading = (id, name, size, before, after, outline) => ({ id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: F, size, bold: true, color: "000000" },
  paragraph: { spacing: { before, after, line: 240 }, keepNext: true, keepLines: true, outlineLevel: outline } });
const doc = new Document({
  creator: "Cube Solving Pipeline", title: "Solving Permutation Puzzles with a Subgroup Ladder and Learned Values",
  styles: {
    default: { document: { run: { font: F, size: 22, color: "000000" } } },
    paragraphStyles: [
      heading("Heading1", "Heading 1", 29, 420, 200, 0),      // \section: 14.4 pt bold
      heading("Heading2", "Heading 2", 24, 300, 140, 1),      // \subsection: 12 pt bold
      heading("Heading3", "Heading 3", 22, 240, 100, 2),      // \subsubsection: 11 pt bold
      { id: "TOC1", name: "toc 1", basedOn: "Normal", next: "Normal", run: { font: F, bold: true, size: 22 },
        paragraph: { spacing: { before: 160, after: 0 } } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", next: "Normal", run: { font: F, size: 22 },
        paragraph: { spacing: { before: 0, after: 0 }, indent: { left: 360 } } },
      { id: "FootnoteText", name: "footnote text", basedOn: "Normal", run: { font: F, size: 18 }, paragraph: { spacing: { after: 0 } } },
    ],
  },
  footnotes: { 1: { children: [new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: [new TextRun({ size: 18,
    text: "All experiments ran on one laptop: an NVIDIA RTX 5070 Ti laptop GPU (12 GB), 32 GB RAM, Python 3.11 and PyTorch 2.11. Every number was measured in the project and is recorded in its notes (docs/*.md) and run logs; where a result rests on one seed or a small test set, the text says so." })] })] } },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 260 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "\u2013", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 960, hanging: 260 } } } } ] },
    ...["steps", "r1", "r2", "r3", "r4", "r5", "r6"].map(numbered) ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1800, bottom: 1440, left: 1800, footer: 720 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out, b.length); });
