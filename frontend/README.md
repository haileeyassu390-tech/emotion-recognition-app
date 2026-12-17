# frontend/

Flask requires HTML templates and static assets to live in specific
directories (`templates/` and `static/`) so it can find and serve them,
so that's where the actual frontend source lives:

- **`templates/index.html`** — the dashboard markup (Bootstrap layout,
  viewfinder frame, readout panels).
- **`static/css/style.css`** — the design system: color tokens, dark/light
  theme, viewfinder and panel styling, responsive rules.
- **`static/js/main.js`** — all client-side behavior: camera start/stop/
  reset, status polling, the Chart.js emotion-distribution chart, the
  activity log, and the theme toggle.

This folder exists to document that architecture and keep the project's
top-level structure easy to scan; there's no separate build step (no
npm/webpack) since the frontend is plain HTML/CSS/JS plus Bootstrap and
Chart.js loaded from a CDN.
