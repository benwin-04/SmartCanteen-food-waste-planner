import { useEffect, useState } from "react";

const cache = new Map();
const BASE = import.meta.env.BASE_URL || "./";

/** Fetch a static JSON file once; repeated calls share the same promise. */
export function getJSON(name) {
  if (!cache.has(name)) {
    cache.set(
      name,
      fetch(`${BASE}data/${name}`).then((r) => {
        if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`);
        return r.json();
      })
    );
  }
  return cache.get(name);
}

export function useData(name) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    let live = true;
    if (!name) return undefined;
    setState({ data: null, error: null });
    getJSON(name)
      .then((data) => live && setState({ data, error: null }))
      .catch((error) => {
        cache.delete(name);
        live && setState({ data: null, error });
      });
    return () => {
      live = false;
    };
  }, [name]);
  return state;
}

export const downloadUrl = (file) => `${BASE}data/downloads/${file}`;

/** Expand the compact column-wise waste log into row objects. */
export function expandWaste(w) {
  return w.rows.map(([d, m, s, c, kg, price]) => ({
    date: w.dates[d], meal: w.meals[m], section: w.sections[s], category: w.categories[c],
    kg, price, cost: Math.round(kg * price * 100) / 100,
  }));
}
