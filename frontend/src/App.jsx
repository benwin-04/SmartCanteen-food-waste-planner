import React, { Suspense, lazy, useEffect, useState } from "react";
import { BarChart3, FileDown, History, LayoutDashboard, Leaf, Menu as MenuIcon, TrendingUp, Utensils, X } from "lucide-react";
import { Loading } from "./components/ui.jsx";
import { getJSON } from "./lib/data.js";

const load = {
  dashboard: () => import("./tabs/Dashboard.jsx"),
  menu: () => import("./tabs/Menu.jsx"),
  predict: () => import("./tabs/Predict.jsx"),
  history: () => import("./tabs/History.jsx"),
  model: () => import("./tabs/Model.jsx"),
  reports: () => import("./tabs/Reports.jsx"),
};
const TABS = [
  { id: "dashboard", label: "Dashboard", Icon: LayoutDashboard },
  { id: "menu", label: "Menu & costs", Icon: Utensils },
  { id: "predict", label: "Predict", Icon: TrendingUp },
  { id: "history", label: "History", Icon: History },
  { id: "model", label: "Model", Icon: BarChart3 },
  { id: "reports", label: "Downloads", Icon: FileDown },
].map((t) => ({ ...t, Page: lazy(load[t.id]) }));

// Data each tab needs first. Fetched in parallel with the tab's code, before React even renders.
const DATA = {
  dashboard: ["model.json", "waste_log.json"], menu: ["centers.json", "calibration.json"],
  predict: ["centers.json", "calibration.json", "meta.json", "model.json"], history: ["waste_log.json"],
  model: ["model.json"], reports: ["model.json", "waste_log.json", "meta.json"],
};
const prefetch = (id) => {
  load[id]();
  DATA[id].forEach((n) => getJSON(n).catch(() => {}));
};

const fromHash = () => {
  const id = window.location.hash.replace(/^#\/?/, "");
  return TABS.some((t) => t.id === id) ? id : "dashboard";
};

prefetch(fromHash());

export default function App() {
  const [page, setPage] = useState(fromHash);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const onHash = () => setPage(fromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // Warm the other tabs and the shared data once the first screen is up, so tab switches feel instant.
  useEffect(() => {
    const warm = () => {
      Object.values(load).forEach((f) => f());
      ["model.json", "calibration.json", "centers.json", "waste_log.json"].forEach((n) => getJSON(n).catch(() => {}));
    };
    const id = "requestIdleCallback" in window ? window.requestIdleCallback(warm, { timeout: 2500 }) : setTimeout(warm, 1200);
    return () => ("cancelIdleCallback" in window ? window.cancelIdleCallback(id) : clearTimeout(id));
  }, []);

  useEffect(() => {
    document.title = `${TABS.find((t) => t.id === page).label} · Smart Canteen`;
    window.scrollTo({ top: 0 });
  }, [page]);

  const go = (id) => {
    window.location.hash = "/" + id;
    setOpen(false);
  };
  const cur = TABS.find((t) => t.id === page);

  return (
    <div className="shell">
      <aside className={"sidebar" + (open ? " open" : "")} aria-label="Main navigation">
        <div className="brand">
          <div className="brand-mark"><Leaf size={20} color="#fff" /></div>
          <div><b>Smart Canteen</b><small>FOOD WASTE PLANNER</small></div>
          <button className="close-btn" onClick={() => setOpen(false)} aria-label="Close menu"><X size={18} /></button>
        </div>
        <div className="side-label">WORKSPACE</div>
        <nav>
          {TABS.map(({ id, label, Icon }) => (
            <a key={id} href={"#/" + id} className={"nav-item" + (page === id ? " active" : "")} aria-current={page === id ? "page" : undefined}
              onMouseEnter={() => prefetch(id)} onFocus={() => prefetch(id)} onClick={(e) => { e.preventDefault(); go(id); }}>
              <Icon size={18} aria-hidden="true" /> {label}
            </a>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="source-card">
            <b>Trained on real data</b>
            Kaggle Food Demand Forecasting (456k weekly records) and the University Canteen waste log (2,600 records).
          </div>
          <span>Static site · no server · v3.0</span>
        </div>
      </aside>
      <div className={"scrim" + (open ? " open" : "")} onClick={() => setOpen(false)} />
      <main>
        <header className="topbar">
          <button className="menu-btn" onClick={() => setOpen(true)} aria-label="Open menu"><MenuIcon size={18} /></button>
          <span className="hide-sm">Workspace /</span> <b>{cur.label}</b>
          <span className="grow" />
          <span className="chip">REAL DATA</span>
        </header>
        <div className="content">
          <Suspense fallback={<Loading />}>
            <cur.Page go={go} />
          </Suspense>
        </div>
      </main>
    </div>
  );
}
