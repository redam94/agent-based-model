import { NavLink, Outlet } from "react-router-dom";

import styles from "./Layout.module.css";

const NAV = [
  { to: "/datasets", label: "Datasets" },
  { to: "/configs", label: "Configs" },
  { to: "/runs", label: "Runs" },
  { to: "/calibrations", label: "Calibrations" },
  { to: "/scenarios", label: "Scenarios" },
  { to: "/optimizations", label: "Optimizations" },
  { to: "/studies", label: "Studies" },
  { to: "/results", label: "Results" },
];

export default function Layout() {
  return (
    <div className={styles.root}>
      <aside className={styles.sidebar}>
        <h1 className={styles.brand}>ABM</h1>
        <p className={styles.tagline}>Counterfactual media planning</p>
        <nav className={styles.nav}>
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                isActive ? `${styles.link} ${styles.linkActive}` : styles.link
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className={styles.main}>
        <Outlet />
      </main>
    </div>
  );
}
