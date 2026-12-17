import React from "react";
import { Field } from "./ui.jsx";
import { n0 } from "../lib/format.js";

export default function OutletSelect({ centers, center, onChange }) {
  return (
    <Field label="Outlet (fulfilment centre)">
      <select value={center ?? ""} onChange={(e) => onChange(Number(e.target.value))}>
        {centers.map((c) => (
          <option key={c.id} value={c.id}>Outlet {c.id} · {c.meals} items · {n0(c.weekly_units)} units/wk</option>
        ))}
      </select>
    </Field>
  );
}
