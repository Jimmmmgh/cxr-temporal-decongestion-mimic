const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  HeadingLevel,
  ImageRun,
  LevelFormat,
  LineNumberRestartFormat,
  PageBreak,
  PageNumber,
  Packer,
  Paragraph,
  ShadingType,
  Table,
  TableCell,
  TableRow,
  TextRun,
  VerticalAlign,
  WidthType,
} = require("docx");

function argumentValue(name) {
  const index = process.argv.indexOf(name);
  if (index < 0) return null;
  if (index + 1 >= process.argv.length) throw new Error(`Missing value for ${name}`);
  return process.argv[index + 1];
}

const CONFIG_FILE = argumentValue("--config");
const FORCE_OVERWRITE = process.argv.includes("--force");
const BUILD_CONFIG = CONFIG_FILE
  ? JSON.parse(fs.readFileSync(path.resolve(CONFIG_FILE), "utf8"))
  : null;
if (BUILD_CONFIG && BUILD_CONFIG.schema_version !== 1) {
  throw new Error(`Unsupported build configuration schema_version=${BUILD_CONFIG.schema_version}; expected 1.`);
}
const ROOT = BUILD_CONFIG
  ? path.resolve(path.dirname(path.resolve(CONFIG_FILE)), BUILD_CONFIG.project_root || "..")
  : path.resolve(__dirname, "..");
function configuredPath(key, legacyRelative) {
  const value = BUILD_CONFIG && BUILD_CONFIG.paths ? BUILD_CONFIG.paths[key] : null;
  return path.resolve(ROOT, value || legacyRelative);
}
const SOURCE = configuredPath("sources_dir", "manuscript_plos");
const OUTPUT = configuredPath("submission_dir", "submission_plos_digital_health_v7");
const TABLES = configuredPath("tables_dir", "tables_plos");
const CLAIM_SOURCE_FILE =
  (BUILD_CONFIG && BUILD_CONFIG.claim && BUILD_CONFIG.claim.source_file) || "CLAIM_2024_checklist.md";
const CLAIM_OUTPUT_FILE =
  (BUILD_CONFIG && BUILD_CONFIG.claim && BUILD_CONFIG.claim.submission_file) || "06_S3_CLAIM_2024_Checklist.docx";
const BUILD_ID = (BUILD_CONFIG && BUILD_CONFIG.build_id) || "legacy_v7";
fs.mkdirSync(OUTPUT, { recursive: true });

function sha256(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

const PAGE = {
  size: { width: 12240, height: 15840 },
  margin: { top: 1440, right: 1440, bottom: 1440, left: 1440, footer: 720 },
};

const border = { style: BorderStyle.SINGLE, size: 2, color: "A7A7A7" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 70, bottom: 70, left: 80, right: 80 };

const displayItems = {
  FIG1: { legend: 1 },
  FIG2: { legend: 2 },
  FIG3: { legend: 3 },
  FIG4: { legend: 4 },
  FIG5: { legend: 5 },
  FIG6: { legend: 6 },
};

const tableItems = {
  TABLE1: {
    file: "table1_expert_performance.csv",
    title: "Table 1. Five-seed reference-standard temporal classification performance",
    note: "Values in parentheses are 95% patient-clustered bootstrap confidence intervals. AUROC, area under the receiver operating characteristic curve.",
    widths: [1320, 1320, 600, 1540, 1400, 1440, 1740],
    fontSize: 17,
  },
  TABLE2: {
    file: "table2_clinical_characteristics.csv",
    title: "Table 2. Characteristics of the corrected later-period clinical cohort",
    note: "Continuous values are medians [interquartile ranges]; categorical values are counts (percentages). Missingness is reported explicitly and structured-label missingness is not treated as an observed negative value. Calendar-period classification counts are shown in Fig 1 and S1 Appendix.",
    widths: [3540, 2100, 2100, 1620],
    fontSize: 18,
  },
  TABLE3: {
    file: "table3_clinical_validation.csv",
    title: "Table 3. Exploratory calendar-period associations and sensitivity analyses",
    note: "Effects are differences per 0.5-unit higher score; adjustment and analysis role are identified in the table. Parentheses in the sample-size column contain unique patients. Calendar-era adjusted rows and the three component rows use Holm-adjusted P values; unadjusted, complete-case, multiple-imputation, and procedure-excluded rows use nominal same-estimand sensitivity P values. Nonurine output is interpreted only as an endpoint-component diagnostic. The full analysis set is provided in S1 Appendix.",
    widths: [1600, 1850, 1350, 2500, 750, 1310],
    fontSize: 17,
  },
};

function documentStyles() {
  return {
    default: { document: { run: { font: "Arial", size: 24 } } },
    paragraphStyles: [
      {
        id: "Heading1",
        name: "Heading 1",
        basedOn: "Normal",
        next: "Normal",
        quickFormat: true,
        run: { font: "Arial", size: 28, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120, line: 480 }, outlineLevel: 0, keepNext: true },
      },
      {
        id: "Heading2",
        name: "Heading 2",
        basedOn: "Normal",
        next: "Normal",
        quickFormat: true,
        run: { font: "Arial", size: 24, bold: true, color: "000000" },
        paragraph: { spacing: { before: 180, after: 80, line: 480 }, outlineLevel: 1, keepNext: true },
      },
    ],
  };
}

function numbering() {
  return {
    config: [
      {
        reference: "plos-bullets",
        levels: [
          {
            level: 0,
            format: LevelFormat.BULLET,
            text: "•",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } },
          },
        ],
      },
    ],
  };
}

function inlineRuns(text, size = 24) {
  const runs = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let start = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > start) runs.push(new TextRun({ text: text.slice(start, match.index), size }));
    const value = match[0];
    if (value.startsWith("**")) runs.push(new TextRun({ text: value.slice(2, -2), bold: true, size }));
    else runs.push(new TextRun({ text: value.slice(1, -1), italics: true, size }));
    start = pattern.lastIndex;
  }
  if (start < text.length) runs.push(new TextRun({ text: text.slice(start), size }));
  return runs.length ? runs : [new TextRun({ text, size })];
}

function parseCsvLine(line) {
  const values = [];
  let value = "";
  let quoted = false;
  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (char === '"') {
      if (quoted && line[index + 1] === '"') {
        value += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (char === "," && !quoted) {
      values.push(value);
      value = "";
    } else {
      value += char;
    }
  }
  values.push(value);
  return values;
}

function csvRows(filePath) {
  return fs
    .readFileSync(filePath, "utf8")
    .replace(/^\uFEFF/, "")
    .trim()
    .split(/\r?\n/)
    .map(parseCsvLine);
}

function buildTable(marker) {
  const config = tableItems[marker];
  const rows = csvRows(path.join(TABLES, config.file));
  if (!rows.length || rows[0].length !== config.widths.length) {
    throw new Error(
      `${config.file} has ${rows.length ? rows[0].length : 0} columns; ` +
      `${config.widths.length} column widths are configured.`,
    );
  }
  if (rows.some((values) => values.length !== rows[0].length)) {
    throw new Error(`${config.file} contains rows with inconsistent column counts.`);
  }
  const tableRows = rows.map((values, rowIndex) =>
    new TableRow({
      cantSplit: true,
      tableHeader: rowIndex === 0,
      children: values.map(
        (value, columnIndex) =>
          new TableCell({
            width: { size: config.widths[columnIndex], type: WidthType.DXA },
            borders,
            margins: cellMargins,
            verticalAlign: VerticalAlign.CENTER,
            shading: rowIndex === 0 ? { fill: "E6E6E6", type: ShadingType.CLEAR } : undefined,
            children: [
              new Paragraph({
                spacing: { before: 0, after: 0, line: 220 },
                children: [new TextRun({ text: value, size: config.fontSize, bold: rowIndex === 0 })],
              }),
            ],
          }),
      ),
    }),
  );
  return [
    new Paragraph({
      indent: { left: 180 },
      keepNext: true,
      spacing: { before: 180, after: 80, line: 480 },
      children: [new TextRun({ text: config.title, bold: true, size: 22 })],
    }),
    new Table({
      width: { size: 9360, type: WidthType.DXA },
      columnWidths: config.widths,
      rows: tableRows,
    }),
    new Paragraph({
      spacing: { before: 80, after: 180, line: 360 },
      children: [new TextRun({ text: config.note, size: 18 })],
    }),
  ];
}

function figureLegends() {
  const text = fs.readFileSync(path.join(SOURCE, "figure_legends_plos.md"), "utf8");
  const legends = {};
  for (const paragraph of text.split(/\n\s*\n/)) {
    const match = paragraph.trim().match(/^\*\*Fig (\d+)\. ([^*]+)\*\*\s+([\s\S]+)$/);
    if (match) legends[Number(match[1])] = `**Fig ${match[1]}. ${match[2]}** ${match[3]}`;
  }
  return legends;
}

const legends = figureLegends();

function buildFigure(marker) {
  const config = displayItems[marker];
  const legend = legends[config.legend];
  if (!legend) throw new Error(`Missing legend for ${marker}`);
  return [
    new Paragraph({
      indent: { left: 480 },
      keepNext: true,
      keepLines: true,
      spacing: { before: 180, after: 120, line: 480 },
      children: inlineRuns(legend, 22),
    }),
  ];
}

function markdownTable(lines, contentWidth = 9360, fontSize = 18) {
  const parsed = lines
    .filter((line, index) => index !== 1)
    .map((line) => line.trim().replace(/^\||\|$/g, "").split("|").map((value) => value.trim()));
  const columns = parsed[0].length;
  const base = Math.floor(contentWidth / columns);
  const widths = Array(columns).fill(base);
  widths[columns - 1] += contentWidth - widths.reduce((sum, value) => sum + value, 0);
  const rows = parsed.map(
    (values, rowIndex) =>
      new TableRow({
        cantSplit: true,
        tableHeader: rowIndex === 0,
        children: values.map(
          (value, columnIndex) =>
            new TableCell({
              width: { size: widths[columnIndex], type: WidthType.DXA },
              borders,
              margins: cellMargins,
              shading: rowIndex === 0 ? { fill: "E6E6E6", type: ShadingType.CLEAR } : undefined,
              children: [
                new Paragraph({
                  spacing: { before: 0, after: 0, line: 240 },
                  children: [new TextRun({ text: value.replace(/\*\*/g, ""), size: fontSize, bold: rowIndex === 0 })],
                }),
              ],
            }),
        ),
      }),
  );
  return new Table({ width: { size: contentWidth, type: WidthType.DXA }, columnWidths: widths, rows });
}

function markdownBlocks(text, { mainManuscript = false, compact = false } = {}) {
  const lines = text.replace(/\r/g, "").split("\n");
  const output = [];
  let index = 0;
  let titlePage = mainManuscript;
  while (index < lines.length) {
    const line = lines[index].trim();
    if (!line) {
      index += 1;
      continue;
    }
    if (line === "[[PAGEBREAK]]") {
      output.push(new Paragraph({ children: [new PageBreak()] }));
      titlePage = false;
      index += 1;
      continue;
    }
    const marker = line.match(/^\[\[(FIG[1-6]|TABLE[1-3])\]\]$/);
    if (marker) {
      output.push(...(marker[1].startsWith("FIG") ? buildFigure(marker[1]) : buildTable(marker[1])));
      index += 1;
      continue;
    }
    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const level = heading[1].length;
      const value = heading[2];
      if (level === 1) {
        output.push(
          new Paragraph({
            alignment: AlignmentType.CENTER,
            spacing: { before: 0, after: 300, line: 360 },
            children: [new TextRun({ text: value, bold: true, size: 30 })],
          }),
        );
      } else {
        output.push(
          new Paragraph({
            heading: level === 2 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2,
            children: [new TextRun(value)],
          }),
        );
      }
      index += 1;
      continue;
    }
    if (line.startsWith("|") && index + 1 < lines.length && /^\s*\|?\s*:?-+/.test(lines[index + 1])) {
      const tableLines = [];
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        tableLines.push(lines[index]);
        index += 1;
      }
      output.push(markdownTable(tableLines));
      output.push(new Paragraph({ spacing: { after: 120 } }));
      continue;
    }
    if (/^-\s+/.test(line)) {
      output.push(
        new Paragraph({
          numbering: { reference: "plos-bullets", level: 0 },
          spacing: { before: 0, after: compact ? 40 : 80, line: compact ? 300 : 480 },
          children: inlineRuns(line.replace(/^-\s+/, "")),
        }),
      );
      index += 1;
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      output.push(
        new Paragraph({
          indent: { left: 360, hanging: 360 },
          spacing: { before: 0, after: 80, line: 480 },
          children: inlineRuns(line),
        }),
      );
      index += 1;
      continue;
    }
    const paragraphLines = [line];
    index += 1;
    while (index < lines.length) {
      const next = lines[index].trim();
      if (
        !next ||
        /^(#{1,3})\s+/.test(next) ||
        /^-\s+/.test(next) ||
        /^\d+\.\s+/.test(next) ||
        next.startsWith("|") ||
        /^\[\[(FIG[1-6]|TABLE[1-3]|PAGEBREAK)\]\]$/.test(next)
      ) {
        break;
      }
      paragraphLines.push(next);
      index += 1;
    }
    const textValue = paragraphLines.join(" ");
    const prefixMatch = titlePage
      ? textValue.match(/^(Short title|Authors|Affiliations|Corresponding authors?|Author note):\s*(.*)$/)
      : null;
    const children = prefixMatch
      ? [new TextRun({ text: `${prefixMatch[1]}: `, bold: true, size: 24 }), new TextRun({ text: prefixMatch[2], size: 24 })]
      : inlineRuns(textValue);
    output.push(
      new Paragraph({
        alignment: AlignmentType.LEFT,
        spacing: { before: 0, after: compact ? 70 : 120, line: compact ? 300 : 480 },
        children,
      }),
    );
  }
  return output;
}

function footer() {
  return new Footer({
    children: [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "Page ", size: 18 }), new TextRun({ children: [PageNumber.CURRENT], size: 18 })],
      }),
    ],
  });
}

async function writeDoc(fileName, children, { lineNumbers = false } = {}) {
  const destination = path.join(OUTPUT, fileName);
  if (BUILD_CONFIG && fs.existsSync(destination) && !FORCE_OVERWRITE) {
    throw new Error(`Configured build refuses to overwrite an existing DOCX: ${destination}`);
  }
  const doc = new Document({
    styles: documentStyles(),
    numbering: numbering(),
    sections: [
      {
        properties: {
          page: PAGE,
          lineNumbers: lineNumbers
            ? { countBy: 1, start: 1, restart: LineNumberRestartFormat.CONTINUOUS, distance: 720 }
            : undefined,
        },
        footers: { default: footer() },
        children,
      },
    ],
  });
  fs.writeFileSync(destination, await Packer.toBuffer(doc));
}

async function main() {
  const manuscript = fs.readFileSync(path.join(SOURCE, "manuscript_plos.md"), "utf8");
  const supplement = fs.readFileSync(path.join(SOURCE, "S1_Appendix.md"), "utf8");
  const coverLetter = fs.readFileSync(path.join(SOURCE, "cover_letter_plos.md"), "utf8");
  const fields = fs.readFileSync(path.join(SOURCE, "submission_fields_READY_FOR_ENTRY.md"), "utf8");
  const strobe = fs.readFileSync(path.join(SOURCE, "STROBE_checklist.md"), "utf8");
  let claim = fs.readFileSync(path.join(SOURCE, CLAIM_SOURCE_FILE), "utf8");
  if (BUILD_CONFIG && BUILD_CONFIG.claim && BUILD_CONFIG.claim.mode === "reporting_map") {
    claim = claim.replace(
      /^#\s+S3\s+Checklist\.\s+CLAIM\s+2024(?:\s+44-item)?\s+reporting\s+map/im,
      "# S3 Reporting map. CLAIM 2024",
    );
  }

  await writeDoc(
    "01_PLOS_Digital_Health_manuscript.docx",
    markdownBlocks(manuscript, { mainManuscript: true }),
    { lineNumbers: true },
  );
  await writeDoc("02_S1_Appendix.docx", markdownBlocks(supplement, { compact: true }), { lineNumbers: true });
  await writeDoc("03_cover_letter.docx", markdownBlocks(coverLetter, { compact: true }));
  await writeDoc("04_submission_fields_READY_FOR_ENTRY.docx", markdownBlocks(fields, { compact: true }));
  await writeDoc("05_S2_STROBE_Checklist.docx", markdownBlocks(strobe, { compact: true }));
  await writeDoc(CLAIM_OUTPUT_FILE, markdownBlocks(claim, { compact: true }));

  const compliance = JSON.parse(fs.readFileSync(path.join(SOURCE, "plos_source_compliance.json"), "utf8"));
  const generatedFiles = [
    "01_PLOS_Digital_Health_manuscript.docx",
    "02_S1_Appendix.docx",
    "03_cover_letter.docx",
    "04_submission_fields_READY_FOR_ENTRY.docx",
    "05_S2_STROBE_Checklist.docx",
    CLAIM_OUTPUT_FILE,
  ];
  const inputFiles = [
    path.join(SOURCE, "manuscript_plos.md"),
    path.join(SOURCE, "S1_Appendix.md"),
    path.join(SOURCE, "cover_letter_plos.md"),
    path.join(SOURCE, "submission_fields_READY_FOR_ENTRY.md"),
    path.join(SOURCE, "STROBE_checklist.md"),
    path.join(SOURCE, CLAIM_SOURCE_FILE),
    path.join(SOURCE, "figure_legends_plos.md"),
    path.join(SOURCE, "plos_source_compliance.json"),
    ...Object.values(tableItems).map((item) => path.join(TABLES, item.file)),
  ];
  const missingInputs = inputFiles.filter((filePath) => !fs.existsSync(filePath));
  if (missingInputs.length) throw new Error(`DOCX build inputs are missing: ${JSON.stringify(missingInputs)}`);
  const inputHashes = Object.fromEntries(
    inputFiles.map((filePath) => [path.relative(ROOT, filePath).replace(/\\/g, "/"), sha256(filePath)]),
  );
  const outputHashes = Object.fromEntries(
    generatedFiles.map((fileName) => [fileName, sha256(path.join(OUTPUT, fileName))]),
  );
  const manifest = {
    status: compliance.status,
    build_id: BUILD_ID,
    generated: new Date().toISOString(),
    journal: "PLOS Digital Health",
    article_type: "Research Article",
    section: "Medical Imaging",
    page_size: "US Letter",
    font: "Arial 12 pt",
    main_text_spacing: "double",
    continuous_line_numbers: true,
    page_numbers: true,
    title_page_merged: true,
    editable_tables_embedded_after_first_citation: 3,
    figure_captions_after_first_citation: 6,
    figures_embedded_in_manuscript: 0,
    figure_files_for_separate_upload: 6,
    abstract_words: compliance.abstract_words,
    author_summary_words: compliance.author_summary_words,
    technical_submission_ready: compliance.technical_submission_ready,
    author_signoff_required: compliance.author_signoff_required,
    submission_ready: compliance.submission_ready,
    author_actions: compliance.author_actions,
    config_file: CONFIG_FILE ? path.relative(ROOT, path.resolve(CONFIG_FILE)).replace(/\\/g, "/") : null,
    config_sha256: CONFIG_FILE ? sha256(path.resolve(CONFIG_FILE)) : null,
    claim_mode: BUILD_CONFIG && BUILD_CONFIG.claim ? BUILD_CONFIG.claim.mode : "legacy_checklist",
    human_participants_required:
      Boolean(BUILD_CONFIG && BUILD_CONFIG.human_participants && BUILD_CONFIG.human_participants.required),
    required_external_files:
      BUILD_CONFIG && BUILD_CONFIG.human_participants && BUILD_CONFIG.human_participants.required
        ? [
            BUILD_CONFIG.human_participants.completed_file,
            BUILD_CONFIG.human_participants.status_file,
          ]
        : [],
    input_sha256: inputHashes,
    output_sha256: outputHashes,
    files: generatedFiles,
  };
  const manifestPath = path.join(OUTPUT, "plos_docx_build_manifest.json");
  if (BUILD_CONFIG && fs.existsSync(manifestPath) && !FORCE_OVERWRITE) {
    throw new Error(`Configured build refuses to overwrite an existing manifest: ${manifestPath}`);
  }
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));
  process.stdout.write(`${JSON.stringify(manifest, null, 2)}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error.stack || error}\n`);
  process.exitCode = 1;
});
