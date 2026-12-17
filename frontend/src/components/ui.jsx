import React from "react";
import { AlertTriangle, Info } from "lucide-react";

export function Metric({ label, value, sub, tone = "", Icon }) {
  return (
    <div className={"metric " + tone}>
      <div className="metric-top">
        <span>{label}</span>
        {Icon && <Icon size={17} aria-hidden="true" />}
      </div>
      <strong>{value}</strong>
      {sub && <small>{sub}</small>}
    </div>
  );
}

export function Panel({ title, sub, actions, children, className = "" }) {
  return (
    <section className={"panel " + className}>
      {(title || actions) && (
        <header className="panel-head">
          <div>
            {title && <h3>{title}</h3>}
            {sub && <p>{sub}</p>}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function PageTitle({ kicker, title, sub, children }) {
  return (
    <div className="page-title">
      <div>
        <small>{kicker}</small>
        <h1>{title}</h1>
        {sub && <p>{sub}</p>}
      </div>
      {children && <div className="page-actions">{children}</div>}
    </div>
  );
}

export function Notice({ tone = "info", children }) {
  const Icon = tone === "warn" ? AlertTriangle : Info;
  return (
    <div className={"notice " + tone} role={tone === "warn" ? "alert" : "note"}>
      <Icon size={17} aria-hidden="true" />
      <div>{children}</div>
    </div>
  );
}

export function Field({ label, children, hint }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <em>{hint}</em>}
    </label>
  );
}

export function Segmented({ value, onChange, options, label }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" className={value === o.value ? "on" : ""} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={!!checked} onChange={(e) => onChange(e.target.checked)} />
      <i aria-hidden="true" />
      <span>{label}</span>
    </label>
  );
}

export function Skeleton({ h = 120 }) {
  return <div className="skeleton" style={{ height: h }} aria-busy="true" aria-label="Loading" />;
}

export function Loading({ error }) {
  if (error)
    return (
      <Notice tone="warn">
        {error.message}. If you opened <code>index.html</code> directly from a folder, serve it with a web server instead
        (<code>npm run preview</code>) – browsers block data files on <code>file://</code>.
      </Notice>
    );
  return (
    <div className="grid4">
      <Skeleton h={96} /><Skeleton h={96} /><Skeleton h={96} /><Skeleton h={96} />
    </div>
  );
}

export function Pager({ page, pages, onChange }) {
  return (
    <div className="pager">
      <button disabled={page <= 0} onClick={() => onChange(page - 1)}>Previous</button>
      <span>Page {pages ? page + 1 : 0} of {pages}</span>
      <button disabled={page >= pages - 1} onClick={() => onChange(page + 1)}>Next</button>
    </div>
  );
}
