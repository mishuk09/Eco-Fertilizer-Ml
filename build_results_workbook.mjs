import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const suiteDir = process.argv[2];
if (!suiteDir) throw new Error("Usage: node build_results_workbook.mjs <comparison-directory>");

function parseCsv(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(field); field = ""; }
    else if (ch === '\n') { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += ch;
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  const headers = rows.shift();
  return rows.filter(r => r.some(v => v !== "")).map(r => Object.fromEntries(headers.map((h, i) => [h, r[i] ?? ""])));
}

function number(value) {
  if (value === "" || value === undefined) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : value;
}

const selected = parseCsv(await fs.readFile(path.join(suiteDir, "selected_model_by_strategy.csv"), "utf8"));
const allModels = parseCsv(await fs.readFile(path.join(suiteDir, "all_models_all_strategies.csv"), "utf8"));
const methods = parseCsv(await fs.readFile(path.join(suiteDir, "methodology_registry.csv"), "utf8"));

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const detail = workbook.worksheets.add("All Models");
const methodSheet = workbook.worksheets.add("Methods");
const font = "Arial";
const navy = "#285980", light = "#DDEBF7", pale = "#F4F7FA", border = "#B8C6D1";

function title(sheet, address, text) {
  sheet.getRange(address).values = [[text]];
  sheet.getRange(address).format.font = { name: font, size: 15, bold: true, color: "#1F2937" };
}

function styleTable(sheet, range, headerRange) {
  range.format.font = { name: font, size: 10, color: "#1F2937" };
  range.format.verticalAlignment = "center";
  headerRange.format = { fill: navy, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true, borders: { preset: "all", style: "thin", color: "#FFFFFF" } };
}

summary.showGridLines = false;
summary.tabColor = navy;
title(summary, "A2", "Fixed-split model and augmentation comparison");
summary.getRange("A3:N3").merge();
summary.getRange("A3").values = [["Primary analysis: real-only. Model and strategy comparisons use the same 31 original validation observations; all test metrics use the same 18 locked original observations."]];
summary.getRange("A3").format = { font: { name: font, size: 9, italic: true, color: "#4B5563" }, wrapText: true };
const summaryHeaders = ["Analysis", "Methodological role", "Selected model", "Validation MSE", "Validation RMSE", "Validation MAE", "Validation R²", "Change vs real-only", "Test MSE", "Test RMSE", "Test MAE", "Test R²", "Synthetic rows: validation fit", "Synthetic rows: final refit"];
const summaryRows = selected.map(r => [r.Strategy, r.Methodological_Role, r.Model, number(r.Validation_MSE), number(r.Validation_RMSE), number(r.Validation_MAE), number(r.Validation_R2), number(r.Validation_MSE_Change_vs_Real_Only_Percent) / 100, number(r.Test_MSE), number(r.Test_RMSE), number(r.Test_MAE), number(r.Test_R2), number(r.Synthetic_Training_Rows_Validation_Fit), number(r.Synthetic_Training_Rows_Final)]);
summary.getRange("A5:N5").values = [summaryHeaders];
summary.getRange(`A6:N${5 + summaryRows.length}`).values = summaryRows;
styleTable(summary, summary.getRange(`A5:N${5 + summaryRows.length}`), summary.getRange("A5:N5"));
summary.getRange(`D6:G${5 + summaryRows.length}`).format.numberFormat = "0.00000";
summary.getRange(`I6:L${5 + summaryRows.length}`).format.numberFormat = "0.00000";
summary.getRange(`H6:H${5 + summaryRows.length}`).format.numberFormat = "0.00%";
summary.getRange(`M6:N${5 + summaryRows.length}`).format.numberFormat = "0";
summary.getRange("A6:N6").format.fill = light;
summary.getRange(`A7:N${5 + summaryRows.length}`).format.fill = pale;
summary.getRange(`H6:H${5 + summaryRows.length}`).conditionalFormats.add("colorScale", { colors: ["#C6EFCE", "#FFF2CC", "#F4CCCC"], thresholds: ["min", { type: "num", value: 0 }, "max"] });
summary.freezePanes.freezeRows(5);
summary.getRange("A:N").format.verticalAlignment = "center";
summary.getRange("A:A").format.columnWidth = 29;
summary.getRange("B:B").format.columnWidth = 28;
summary.getRange("C:C").format.columnWidth = 25;
summary.getRange("D:L").format.columnWidth = 14;
summary.getRange("M:N").format.columnWidth = 18;
summary.getRange("A5:N14").format.rowHeight = 29;

summary.getRange("A17:B26").values = [["Analysis", "Validation MSE"], ...selected.map(r => [r.Strategy, number(r.Validation_MSE)])];
const chart = summary.charts.add("bar", summary.getRange("A17:B26"));
chart.title = "Selected-model validation MSE by analysis";
chart.titleTextStyle.typeface = font;
chart.hasLegend = false;
chart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
chart.yAxis = { numberFormatCode: "0.000", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
chart.setPosition("D17", "N34");
summary.getRange("A17:B26").format.font = { name: font, size: 9 };
summary.getRange("B18:B26").format.numberFormat = "0.00000";

detail.showGridLines = false;
title(detail, "A2", "All five models under every analysis");
detail.getRange("A3:M3").merge();
detail.getRange("A3").values = [["Forty-five model-analysis combinations. Lower MSE, RMSE and MAE are better; higher R² is better. Validation metrics control selection; test metrics are descriptive final evaluation."]];
detail.getRange("A3").format = { font: { name: font, size: 9, italic: true, color: "#4B5563" }, wrapText: true };
const detailHeaders = ["Analysis", "Role", "Model", "Validation MSE", "Validation RMSE", "Validation MAE", "Validation R²", "Test MSE", "Test RMSE", "Test MAE", "Test R²", "Synthetic: validation fit", "Synthetic: final refit"];
const detailRows = allModels.map(r => [r.Strategy, r.Methodological_Role, r.Model, number(r.Validation_MSE), number(r.Validation_RMSE), number(r.Validation_MAE), number(r.Validation_R2), number(r.Test_MSE), number(r.Test_RMSE), number(r.Test_MAE), number(r.Test_R2), number(r.Synthetic_Training_Rows_Validation_Fit), number(r.Synthetic_Training_Rows_Final)]);
detail.getRange("A5:M5").values = [detailHeaders];
detail.getRange(`A6:M${5 + detailRows.length}`).values = detailRows;
styleTable(detail, detail.getRange(`A5:M${5 + detailRows.length}`), detail.getRange("A5:M5"));
detail.getRange(`D6:K${5 + detailRows.length}`).format.numberFormat = "0.00000";
detail.getRange(`L6:M${5 + detailRows.length}`).format.numberFormat = "0";
for (let row = 6; row <= 5 + detailRows.length; row++) if ((row - 6) % 5 === 0) detail.getRange(`A${row}:M${Math.min(row + 4, 5 + detailRows.length)}`).format.fill = ((row - 6) / 5) % 2 === 0 ? "#EDF3F8" : "#FFFFFF";
detail.freezePanes.freezeRows(5);
detail.freezePanes.freezeColumns(3);
detail.getRange("A:A").format.columnWidth = 29;
detail.getRange("B:B").format.columnWidth = 27;
detail.getRange("C:C").format.columnWidth = 25;
detail.getRange("D:K").format.columnWidth = 14;
detail.getRange("L:M").format.columnWidth = 18;
detail.getRange(`A5:M${5 + detailRows.length}`).format.rowHeight = 24;

methodSheet.showGridLines = false;
title(methodSheet, "A2", "Method registry and evaluation safeguards");
const methodHeaders = ["Analysis", "Method", "Methodological role", "Validation and test data", "Selection metric", "Test used for selection"];
const methodRows = methods.map(r => [r.Strategy, r.Augmentation_Method, r.Methodological_Role, r.Validation_and_Test_Data, r.Selection_Metric, r.Test_Used_For_Selection]);
methodSheet.getRange("A5:F5").values = [methodHeaders];
methodSheet.getRange(`A6:F${5 + methodRows.length}`).values = methodRows;
styleTable(methodSheet, methodSheet.getRange(`A5:F${5 + methodRows.length}`), methodSheet.getRange("A5:F5"));
methodSheet.getRange("A6:F6").format.fill = light;
methodSheet.getRange(`A7:F${5 + methodRows.length}`).format.fill = pale;
methodSheet.freezePanes.freezeRows(5);
methodSheet.getRange("A:A").format.columnWidth = 30;
methodSheet.getRange("B:B").format.columnWidth = 37;
methodSheet.getRange("C:C").format.columnWidth = 31;
methodSheet.getRange("D:D").format.columnWidth = 35;
methodSheet.getRange("E:F").format.columnWidth = 22;
methodSheet.getRange(`A5:F${5 + methodRows.length}`).format.rowHeight = 28;
methodSheet.getRange("A17:F17").merge();
methodSheet.getRange("A17").values = [["Source and scope"]];
methodSheet.getRange("A17").format = { fill: navy, font: { name: font, size: 10, bold: true, color: "#FFFFFF" } };
methodSheet.getRange("A18:F21").values = [["Source dataset", "data.xls (238 original observations)", "", "", "", ""], ["Cleaning", "63 exact extra copies removed automatically; 175 real observations retained", "", "", "", ""], ["Fixed partitions", "126 real training; 31 real validation; 18 locked real test", "", "", "", ""], ["Important limitation", "Single fixed split and small 18-row test set; GAN/CTGAN are exploratory", "", "", "", ""]];
methodSheet.getRange("A18:F21").format.font = { name: font, size: 10 };
methodSheet.getRange("A18:A21").format.font = { name: font, size: 10, bold: true };

workbook.recalculate();
const summaryCheck = await workbook.inspect({ kind: "table", range: "Summary!A1:N14", include: "values,formulas", tableMaxRows: 14, tableMaxCols: 14 });
console.log(summaryCheck.ndjson);
const errorCheck = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 100 }, summary: "final formula error scan" });
console.log(errorCheck.ndjson);

const previewDir = path.join(suiteDir, "workbook_previews");
await fs.mkdir(previewDir, { recursive: true });
for (const sheetName of ["Summary", "All Models", "Methods"]) {
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(suiteDir, "final_augmentation_comparison.xlsx"));
