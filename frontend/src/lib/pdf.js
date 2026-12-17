// jsPDF is ~300 KB, so it is only fetched when someone presses a PDF button.
export async function makePDF({ title, subtitle, blocks, filename }) {
  const [{ jsPDF }, autoTableMod] = await Promise.all([import("jspdf"), import("jspdf-autotable")]);
  const autoTable = autoTableMod.default || autoTableMod.autoTable;
  const doc = new jsPDF({ unit: "pt", format: "a4", orientation: "landscape" });
  const W = doc.internal.pageSize.getWidth();
  const M = 36;
  doc.setFillColor(16, 47, 39);
  doc.rect(0, 0, W, 64, "F");
  doc.setTextColor(255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(18);
  doc.text(title, M, 30);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.text(subtitle, M, 48);
  doc.setTextColor(30, 50, 42);
  let y = 86;
  const ensure = (h) => {
    if (y + h > doc.internal.pageSize.getHeight() - 40) {
      doc.addPage();
      y = 48;
    }
  };
  for (const b of blocks) {
    if (b.type === "h") {
      ensure(30);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      doc.text(b.text, M, y);
      y += 16;
    } else if (b.type === "p") {
      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      const lines = doc.splitTextToSize(b.text, W - 2 * M);
      ensure(lines.length * 12 + 6);
      doc.text(lines, M, y);
      y += lines.length * 12 + 6;
    } else if (b.type === "table") {
      autoTable(doc, {
        startY: y, head: [b.head], body: b.body, margin: { left: M, right: M }, theme: "grid",
        styles: { fontSize: 8, cellPadding: 3, textColor: [30, 50, 42] },
        headStyles: { fillColor: [23, 107, 75], textColor: 255 }, alternateRowStyles: { fillColor: [244, 249, 246] },
      });
      y = doc.lastAutoTable.finalY + 14;
    }
  }
  const pages = doc.getNumberOfPages();
  for (let i = 1; i <= pages; i++) {
    doc.setPage(i);
    doc.setFontSize(8);
    doc.setTextColor(120);
    doc.text(`Smart Canteen planner · page ${i} of ${pages}`, M, doc.internal.pageSize.getHeight() - 18);
  }
  doc.save(filename);
}
