# Design System: `asp doc` Industrial Workbench (`page.css`)

`design.html` is an offline hardware engineering instrument and datasheet—not a marketing page or SaaS dashboard. Every visual choice follows one **industrial workbench** style: flat white or near-black surfaces, light-gray panels, near-black or near-white text, hairline rules and square corners, with color kept for live hardware state.

## 1. Core Principles
- **Sharp geometry (`0px–2px`):** Containers, panels, figures, waveforms, and source blocks use `0px` corners with crisp `1px` structural hairlines. Interactive controls (buttons, inputs, tags) use `0px–2px` max. Never use `8px+` rounded cards or `99px` pill badges.
- **Monochrome structure, functional color only:**
  - Schematic boxes (modules, registers, memories, ports) use neutral white/gray surfaces and crisp dark strokes—**never pastel fills**. Shape, double borders, and clock glyphs distinguish element types.
  - Color is reserved strictly for **live hardware state and active focus**:
    - `--accent` (`#0f62fe` light / `#78a9ff` dark): active tab/nav indicator, selected cycle cursor, focused net, links.
    - `--ok` (`#198038` / `#42be65`): active `valid && ready` handshake transfers, passing checks.
    - `--warn` (`#9f580a` / `#f1c21b`): backpressure stalls (`valid && !ready`), A/B delta cursor, warnings, radix overrides.
- **Flat, aligned workbench chrome:** Solid `#f4f4f4` (light) / `#262626` (dark) topbar and sidebar separated by `1px solid var(--line)`. No `backdrop-filter: blur`, no decorative drop shadows (shadows only on true floating popovers: `#sigcard`, `#qres`, docked `.wv`), no decorative `border-left: 3px` callout stripes.
- **Instrument typography:** Compact `13.5px–14px` sans-serif for prose, strong monospace (`--mono`) with `tabular-nums` for module names, cycle counters, addresses, parameters, and signal values.
- **Zero-network offline determinism:** System font stacks only; zero external CDNs or webfont requests.

## 2. Token Reference
- **Light (white surfaces, light-gray panels):** `--bg: #ffffff`, `--panel: #ffffff`, `--panel-2: #f4f4f4`, `--fg: #161616`, `--muted: #525252`, `--faint: #8d8d8d`, `--line: #e0e0e0`, `--line-strong: #8d8d8d`.
- **Dark (near-black surfaces, dark-gray panels):** `--bg: #161616`, `--panel: #161616`, `--panel-2: #262626`, `--fg: #f4f4f4`, `--muted: #c6c6c6`, `--faint: #8d8d8d`, `--line: #393939`, `--line-strong: #6f6f6f`.
