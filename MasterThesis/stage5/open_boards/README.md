# Open-source KiCad boards (downloaded 28 Nov 2026)

These boards come from projects listed in the KiCad "Made with KiCad" gallery
(https://www.kicad.org/made-with-kicad/). Each was shallow-cloned from its public repository.
The files are used **only as data**: the boards are read with KiCad's Python, and nothing from
these repositories is executed.

## Folders

- `downloads/` holds the raw clones, untouched. This is the source of truth; do not edit.
- `train/`, `validate/` and `test/` hold copies of the selected boards' folders.

## Split

Selection rules:
- Single board.
- At most 136 parts with pads; for top-side-only use, the top-side count must be at most 136.
- Has a board outline.
- Opens in KiCad 9.

Split rules:
- Boards from the same designer and family stay in the **same** split.
- The power-related boards are held out as `test/`, so they are never seen in training.

| Split | Folder | Board | Parts (top/bottom) | Layers | Size mm | Source repo | License |
|---|---|---|---|---|---|---|---|
| train | anavi_flex | Raspberry Pi HAT (IR, relay, I2C) | 46 (46/0) | 2 | 65×56 | github.com/AnaviTechnology/anavi-flex | CC BY-SA 4.0 |
| train | anavi_infrared | Pi pHAT, IR TX/RX | 26 (26/0) | 2 | 65×30 | github.com/AnaviTechnology/anavi-infrared | CC BY-SA 4.0 |
| train | nucleo2usb | USB shield for NUCLEO-64 | 46 (44/2) | 2 | 70×53 | github.com/dmitrystu/Nucleo2USB | CERN-OHL-W v2 |
| train | nuco_v | STM32 NUCLEO-compatible dev board | 141 (119/22) | 2 | 70×83 | github.com/dmitrystu/nuco-v | CERN-OHL-W v2 |
| train | ilda_dac | 16-bit 6-ch DAC (laser ILDA) | 94 (94/0) | 2 | 76×55 | github.com/jemtech/ILDA | **none found** |
| train | open_smartwatch | ESP32 smartwatch | 70 (65/5) | 4 | 45×41 | github.com/Open-Smartwatch/kicad-project | GPL |
| validate | anavi_light | Pi pHAT, 12 V RGB LED strip (MOSFETs) | 27 (27/0) | 2 | 65×30 | github.com/AnaviTechnology/anavi-light | CC BY-SA 4.0 |
| validate | anavi_light_ctrl | WiFi 12 V RGB LED controller | 27 (27/0) | 2 | 75×41 | github.com/AnaviTechnology/anavi-light-controller | CC BY-SA 4.0 |
| validate | memtype | USB password keeper (ATtiny85) | 19 (15/4) | 2 | 26×15 | github.com/jim17/memtype | CC BY 4.0 |
| test | driverino_bldc | BLDC motor driver shield (TI MCT8316Z) | 58 (58/0) | 2 | 69×54 | github.com/weirdgyn/Driverino-Shield | GPL |
| test | boat_cc60a | 60 A common-cathode switch add-on | 18 (15/3) | 4 | 153×114 | github.com/antevens/boatcontrol | Solderpad HW 2.1 |
| test | boat_relay30a | 30 A relay add-on | 27 (23/4) | 4 | 153×114 | github.com/antevens/boatcontrol | Solderpad HW 2.1 |

The existing circuits keep their roles:
- Train: buck28, boost, flyback, stm32, stimulator.
- Test: buck12.

Notes on individual folders:
- In `ilda_dac`, use `ildagenerator.kicad_pcb`; the `.brd` is an old, incomplete version.
- `memtype` contains a stray copy inside `memotype.pretty/`; use `electronic_design_kicad.kicad_pcb`.

## Downloaded but not used

| Repo | Reason |
|---|---|
| ATMEGA328-Motor-Board | 259 parts (too big) |
| SmartPrintCoreH7x | 567 parts, double-sided |
| boatcontrol (main board) | 683 parts |
| Bad-Thing-of-the-Edge keyboard | mostly a switch matrix; low value |
| echo-debug-gen3 | 13 parts, trivial adapter |
| boatcontrol CurrentSensor | no board outline |
| OpenRemise S3Main | saved in KiCad 10 (not readable by KiCad 9) |
| Blixten | KiCad 4 file that failed to load; large Linux board |
| HadesFCS, LABDOS01 | no KiCad board files in the repo |

## Caveats

- **Licenses.** All except ILDA have an open-hardware or open license. Using them as research data
  is normal, but the paper must cite every board and its repository. Consider dropping `ilda_dac`
  (no license found).
- **Double-sided boards** (nuco_v, open_smartwatch, nucleo2usb, memtype, boat_*) will use the
  **top side only**, as was done for the stimulator.
- **Mostly digital boards.** Their critical loops (decoupling caps ↔ IC power pins, crystals) still
  have to be defined; the plan is to do this automatically.
- **The test boards are power-related but are not DC-DC converters.** buck12 stays the main
  converter test.
- **Opening old boards** in KiCad 9 can show a "Legacy zone fill strategy" popup. It is harmless; click OK.

## Update: setup in the code (28 Nov 2026)

`memtype` was **dropped** and moved to `excluded/`: its USB plug and joystick are on the bottom
side, so a top-only version has no connectors. Validate is now anavi_light and anavi_light_ctrl.

**How the boards are set up** (`code/multicircuit/circuits.py`, `OPEN_BOARDS`):
- **Derived board `<name>_prep.kicad_pcb`** (the original file is untouched):
  - logos removed;
  - bottom-side parts removed, except through-hole mechanical headers (nucleo2usb X3/X4);
  - duplicate or placeholder references renamed (`REF**` → MH1..).
- **Netlist** is read from the PCB.
- **Fixed parts** are the mechanical interfaces: Pi / Arduino / Nucleo headers, mounting holes,
  and the boat board's 40-pin header.
- **Edge connectors** are only those the designer put within about 3 mm of the edge; internal
  headers are declared `not_connectors`.
- **Rules:** courtyards may touch but not overlap (min gap 0), edge clearance 0.3 mm.
- **Loops** set by hand:

  | Board | Loops |
  |---|---|
  | anavi_flex | relay coil loop `SW_RELAY` (REL1-D2-Q2); IR TX/RX; buzzer |
  | anavi_infrared | IR TX/RX |
  | nucleo2usb | USB ESD ×2 |
  | nuco_v | crystals ×3, USB ESD, VDDA filter |
  | ilda_dac | isolated DC-DC input loop `SW_DCDC` |
  | open_smartwatch | charger, power mux |
  | anavi_light / _ctrl | LED channels `SW_R/G/B` (supply-terminal-MOSFET), gate loops, LDO |
  | driverino_bldc | integrated buck `SW_BUCK` (U1-L1-C1), motor supply `SW_VM` (U1-C2-C3-C4), charge pump |
  | boat_* | each relay's load path `SW_Kn` (terminal-relay-terminal) |

- **Decoupling loops** are added automatically: each capacitor between a ground and a power rail
  is paired with the nearest IC on that rail in the designer's layout. That gives 25 on nuco_v,
  18 on the smartwatch, 7 on ilda, 5 on nucleo2usb, and 1–2 elsewhere.

**Remaining human-layout issues under our rules** (they only matter for the human comparison):
- **Real courtyard overlaps:** nuco_v 14, smartwatch 6, driverino 5, ilda 2, anavi_flex 1,
  light_ctrl 1. Partly due to estimated courtyards where the footprint has none.
- **Connectors 1–3 mm from the edge,** flagged as "not on edge".
- **Non-rectangular outlines:** nucleo2usb (84% of its bounding box) and the smartwatch (86%) are
  treated as rectangles. They are training only; do not use them for the human comparison.
