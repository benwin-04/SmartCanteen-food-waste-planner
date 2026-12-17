import React from "react";
import { RotateCcw } from "lucide-react";
import { Field, Panel } from "./ui.jsx";
import { useApp } from "../lib/store.jsx";

export default function CostPanel({ compact = false }) {
  const { costs, setCosts, resetCosts } = useApp();
  const crTypical = (() => {
    const cu = 1 - costs.costRatio + costs.penaltyRatio;
    const co = costs.costRatio * (1 - costs.salvageRatio);
    return cu > 0 ? cu / (cu + co) : 0;
  })();
  return (
    <Panel title="Cost matrix & safety rules" sub="Declared assumptions – every saving and quantity in this app depends on them."
      actions={<button className="btn small" onClick={resetCosts}><RotateCcw size={14} /> Reset</button>}>
      <div className="controls" style={{ gridTemplateColumns: compact ? "1fr" : undefined }}>
        <Field label={`Unit cost = ${Math.round(costs.costRatio * 100)}% of menu price`} hint="Food + labour cost to make one portion">
          <input type="range" min="0.1" max="0.9" step="0.01" value={costs.costRatio} onChange={(e) => setCosts({ costRatio: +e.target.value })} />
        </Field>
        <Field label={`Salvage = ${Math.round(costs.salvageRatio * 100)}% of unit cost`} hint="Value recovered from a leftover portion">
          <input type="range" min="0" max="0.6" step="0.01" value={costs.salvageRatio} onChange={(e) => setCosts({ salvageRatio: +e.target.value })} />
        </Field>
        <Field label={`Shortage penalty = ${Math.round(costs.penaltyRatio * 100)}% of price`} hint="Goodwill lost when a customer is turned away">
          <input type="range" min="0" max="1.5" step="0.05" value={costs.penaltyRatio} onChange={(e) => setCosts({ penaltyRatio: +e.target.value })} />
        </Field>
        <Field label={`Safety cap = ${costs.capMult.toFixed(1)}× busiest week`} hint="Never plan above what kitchen / shelf life can handle">
          <input type="range" min="1" max="5" step="0.1" value={costs.capMult} onChange={(e) => setCosts({ capMult: +e.target.value })} />
        </Field>
      </div>
      <p className="footnote">
        With these settings a typical item is stocked to the <b>{Math.round(crTypical * 100)}th percentile</b> of its demand
        (critical ratio = cost of one unit short ÷ (short + left-over cost)). Raise the penalty and the plan stocks more; raise the unit cost and it stocks less.
      </p>
    </Panel>
  );
}
