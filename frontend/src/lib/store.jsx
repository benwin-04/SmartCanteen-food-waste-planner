import React, { createContext, useCallback, useContext, useMemo, useState } from "react";

const Ctx = createContext(null);
export const useApp = () => useContext(Ctx);

export const DEFAULT_COSTS = { costRatio: 0.4, salvageRatio: 0, penaltyRatio: 0.25, capMult: 2 };

function load(key, fallback) {
  try {
    const v = JSON.parse(localStorage.getItem(key));
    return v ?? fallback;
  } catch {
    return fallback;
  }
}
function save(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode / storage blocked: the app still works, settings just don't persist */
  }
}

export function AppProvider({ children }) {
  const [costs, setCostsRaw] = useState(() => ({ ...DEFAULT_COSTS, ...load("sc.costs", {}) }));
  const [overrides, setOverridesRaw] = useState(() => load("sc.overrides", {}));
  const [scenario, setScenario] = useState({ promo: 0, feat: 0, disc: 0 });
  const [sel, setSel] = useState({ center: load("sc.center", null), meal: null });

  const setCosts = useCallback((patch) => {
    setCostsRaw((c) => {
      const next = { ...c, ...patch };
      save("sc.costs", next);
      return next;
    });
  }, []);
  const resetCosts = useCallback(() => {
    setCostsRaw(DEFAULT_COSTS);
    save("sc.costs", DEFAULT_COSTS);
  }, []);
  const setOverride = useCallback((key, value) => {
    setOverridesRaw((o) => {
      const next = { ...o };
      if (value == null) delete next[key];
      else next[key] = { ...(o[key] || {}), ...value };
      save("sc.overrides", next);
      return next;
    });
  }, []);
  const clearOverrides = useCallback(() => {
    setOverridesRaw({});
    save("sc.overrides", {});
  }, []);
  const pickOutlet = useCallback((center) => {
    save("sc.center", center);
    setSel({ center, meal: null });
  }, []);

  const value = useMemo(
    () => ({ costs, setCosts, resetCosts, overrides, setOverride, clearOverrides, scenario, setScenario, sel, setSel, pickOutlet }),
    [costs, setCosts, resetCosts, overrides, setOverride, clearOverrides, scenario, sel, pickOutlet]
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
