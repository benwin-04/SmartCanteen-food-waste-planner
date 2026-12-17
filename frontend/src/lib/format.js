const nf0 = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });

export const n0 = (v) => (v == null || Number.isNaN(v) ? "–" : nf0.format(v));
export const n1 = (v) => (v == null || Number.isNaN(v) ? "–" : nf1.format(v));
export const n2 = (v) => (v == null || Number.isNaN(v) ? "–" : nf2.format(v));
export const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : (v * 100).toFixed(d) + "%");
export const money = (v) => (v == null || Number.isNaN(v) ? "–" : "₹" + nf0.format(v));
/** 1_250_000 -> "1.25M" for large cost totals */
export const compact = (v) => {
  if (v == null || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return nf0.format(v);
};
export const shortDate = (iso) => {
  const d = new Date(iso + "T00:00:00");
  return d.toLocaleDateString("en-GB", { day: "2-digit", month: "short" });
};
export const longDate = (iso) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
