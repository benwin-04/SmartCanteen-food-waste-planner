const guard = (s) => (/^[=+\-@\t\r]/.test(s) ? "'" + s : s); // stop spreadsheet formula injection from typed text

function cell(v) {
  if (v == null) return "";
  const s = guard(String(v));
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

export function toCSV(rows, columns) {
  const head = columns.map((c) => cell(c.label)).join(",");
  const body = rows.map((r) => columns.map((c) => cell(typeof c.get === "function" ? c.get(r) : r[c.key])).join(","));
  return [head, ...body].join("\r\n");
}

export function saveBlob(filename, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export const saveCSV = (filename, rows, columns) =>
  saveBlob(filename, new Blob(["\ufeff" + toCSV(rows, columns)], { type: "text/csv;charset=utf-8" }));
