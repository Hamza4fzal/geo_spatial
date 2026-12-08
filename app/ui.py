"""Shared look: styles and animations, page headers, cards, the map legend and the plain-language location report.

Animations are CSS only and use just `transform` and `opacity` (the browser's cheapest properties), run once when
an element appears, and switch off for visitors who ask their system for reduced motion. The map is not affected.
"""

from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import streamlit as st

import plain
from plain import is_num

CSS = """
<style>
:root {
  --k-ink:#0f172a; --k-text:#334155; --k-muted:#64748b; --k-line:#e2e8f0; --k-teal:#0f766e; --k-teal2:#14b8a6;
  --k-amber:#f59e0b; --k-shadow:0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.06);
  --k-shadow2:0 2px 6px rgba(15,23,42,.06), 0 16px 36px rgba(15,23,42,.12);
}
.block-container {padding-top:3.6rem; padding-bottom:3rem; max-width:1480px;}

/* ---------- motion ---------- */
@keyframes k-rise  {from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:none;}}
@keyframes k-slide {from {opacity:0; transform:translateX(22px);} to {opacity:1; transform:none;}}
@keyframes k-fade  {from {opacity:0;} to {opacity:1;}}
@keyframes k-grow  {from {transform:scaleX(0);} to {transform:scaleX(1);}}
@keyframes k-float {0%,100% {transform:translate(0,0) scale(1);} 50% {transform:translate(40px,-26px) scale(1.12);}}
@keyframes k-ring  {from {stroke-dashoffset:var(--k-c);}}
@keyframes k-pulse {0% {transform:scale(1); opacity:.6;} 100% {transform:scale(2.4); opacity:0;}}
@keyframes k-bob   {0%,100% {transform:translateY(0);} 50% {transform:translateY(-6px);}}
.k-anim  {animation:k-rise .65s cubic-bezier(.2,.75,.25,1) both; animation-delay:var(--d,0ms);}
.k-slide {animation:k-slide .5s cubic-bezier(.2,.75,.25,1) both; animation-delay:var(--d,0ms);}
.k-fadein {animation:k-fade .5s ease both;}
@media (prefers-reduced-motion: reduce) {
  .k-anim, .k-slide, .k-fadein, .k-orb, .k-bar i, .k-ring .fg, .k-dot::after, .k-bob {animation:none !important;}
}

/* ---------- icons (Material Symbols, already loaded by Streamlit) ---------- */
.k-ic {font-family:'Material Symbols Rounded'; font-weight:normal; font-style:normal; font-size:1.15em; line-height:1;
       display:inline-block; vertical-align:-0.18em; letter-spacing:normal; text-transform:none; white-space:nowrap;
       font-feature-settings:'liga'; -webkit-font-smoothing:antialiased;}

/* ---------- page header ---------- */
.k-eyebrow {display:inline-flex; align-items:center; gap:.4rem; font-size:.78rem; font-weight:700; letter-spacing:.08em;
            text-transform:uppercase; color:var(--k-teal); background:#e6f6f4; padding:.28rem .7rem; border-radius:999px;}
.k-title1 {font-size:2.05rem; font-weight:800; color:var(--k-ink); letter-spacing:-.02em; line-height:1.15; margin:.55rem 0 .35rem 0;}
.k-lead {font-size:1.05rem; color:var(--k-text); max-width:900px; line-height:1.55; margin:0 0 1.1rem 0;}
.k-grad {background:linear-gradient(90deg,#14b8a6,#f59e0b 55%,#ef4444); -webkit-background-clip:text; background-clip:text; color:transparent;}

/* ---------- hero (Overview) ---------- */
.k-hero {position:relative; overflow:hidden; border-radius:22px; padding:2.6rem 2.6rem 2.4rem 2.6rem; color:#fff;
         background:linear-gradient(135deg,#071a22 0%,#0b3b3f 55%,#0f766e 100%); box-shadow:var(--k-shadow2);}
.k-orb {position:absolute; border-radius:50%; pointer-events:none; animation:k-float 16s ease-in-out infinite; will-change:transform;}
.k-orb.o1 {width:380px; height:380px; right:-90px; top:-140px; background:radial-gradient(circle,rgba(45,212,191,.45),transparent 65%);}
.k-orb.o2 {width:300px; height:300px; right:22%; bottom:-170px; background:radial-gradient(circle,rgba(245,158,11,.35),transparent 65%); animation-delay:-5s;}
.k-orb.o3 {width:220px; height:220px; left:-60px; bottom:-90px; background:radial-gradient(circle,rgba(239,68,68,.28),transparent 65%); animation-delay:-9s;}
.k-hero-in {position:relative; max-width:860px;}
.k-pill {display:inline-flex; align-items:center; gap:.45rem; font-size:.8rem; font-weight:600; color:#ccfbf1;
         background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18); padding:.32rem .8rem; border-radius:999px;}
.k-dot {position:relative; width:8px; height:8px; border-radius:50%; background:#2dd4bf; display:inline-block;}
.k-dot::after {content:''; position:absolute; inset:0; border-radius:50%; background:#2dd4bf; animation:k-pulse 1.8s ease-out infinite;}
.k-hero-title {font-size:2.7rem; font-weight:800; line-height:1.12; letter-spacing:-.025em; margin:1rem 0 .8rem 0;}
.k-hero p {font-size:1.12rem; line-height:1.6; color:#d1e7e5; margin:0;}

/* ---------- number tiles ---------- */
.k-stats {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:1rem; margin:1.2rem 0 .4rem 0;}
.k-stat {background:#fff; border:1px solid var(--k-line); border-radius:16px; padding:1.05rem 1.15rem; box-shadow:var(--k-shadow);
         transition:transform .2s ease, box-shadow .2s ease;}
.k-stat:hover {transform:translateY(-3px); box-shadow:var(--k-shadow2);}
.k-stat .k-ic {font-size:1.5rem; color:var(--k-teal); background:#e6f6f4; border-radius:12px; padding:.4rem;}
.k-num {font-size:1.75rem; font-weight:800; color:var(--k-ink); letter-spacing:-.02em; margin-top:.55rem; font-variant-numeric:tabular-nums; white-space:nowrap;}
.k-stat .k-num {display:block;}
.k-lab {font-size:.9rem; color:var(--k-muted); margin-top:.1rem;}

/* ---------- cards ---------- */
.k-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:1rem; margin:.6rem 0 1rem 0;}
.k-feat {background:#fff; border:1px solid var(--k-line); border-radius:16px; padding:1.15rem 1.2rem; box-shadow:var(--k-shadow);
         transition:transform .2s ease, box-shadow .2s ease; position:relative; overflow:hidden;}
.k-feat:hover {transform:translateY(-4px); box-shadow:var(--k-shadow2);}
.k-feat::before {content:''; position:absolute; left:0; top:0; right:0; height:4px; background:var(--accent,#0f766e);}
.k-feat .k-ic {font-size:1.6rem; color:var(--accent,#0f766e); background:color-mix(in srgb, var(--accent,#0f766e) 12%, white);
               border-radius:12px; padding:.45rem;}
.k-feat h3, .k-feat .k-h {font-size:1.08rem; font-weight:700; color:var(--k-ink); margin:.7rem 0 .3rem 0; padding:0;}
.k-feat p {font-size:.93rem; color:var(--k-text); line-height:1.5; margin:0;}
.k-sec {font-size:1.35rem; font-weight:800; color:var(--k-ink); letter-spacing:-.01em; margin:1.8rem 0 .2rem 0;}
.k-secsub {color:var(--k-muted); font-size:.98rem; margin:0 0 .6rem 0;}

/* ---------- steps timeline ---------- */
.k-steps {display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; position:relative; margin:.8rem 0 1rem 0;}
.k-step {background:#fff; border:1px solid var(--k-line); border-radius:16px; padding:1rem 1.1rem; box-shadow:var(--k-shadow);}
.k-step .n {display:inline-flex; width:2rem; height:2rem; align-items:center; justify-content:center; border-radius:50%;
            background:linear-gradient(135deg,#0f766e,#14b8a6); color:#fff; font-weight:800;}
.k-step b {display:block; margin:.55rem 0 .2rem 0; color:var(--k-ink); font-size:1rem;}
.k-step span.t {font-size:.9rem; color:var(--k-text); line-height:1.45;}

/* ---------- story (findings) ---------- */
.k-story {background:#fff; border:1px solid var(--k-line); border-radius:18px; padding:1.4rem 1.5rem; box-shadow:var(--k-shadow);
          position:relative; overflow:hidden; margin:.4rem 0 .6rem 0;}
.k-story::before {content:''; position:absolute; left:0; top:0; bottom:0; width:5px; background:var(--accent,#0f766e);}
.k-kicker {display:inline-flex; align-items:center; gap:.35rem; font-size:.78rem; font-weight:700; letter-spacing:.08em;
           text-transform:uppercase; color:var(--accent,#0f766e);}
.k-story-title {font-size:1.45rem; font-weight:800; color:var(--k-ink); line-height:1.25; letter-spacing:-.015em; margin:.45rem 0 .7rem 0;}
.k-big {display:flex; align-items:baseline; gap:.7rem; flex-wrap:wrap; margin:.2rem 0 .7rem 0;}
.k-big .k-num {font-size:2.6rem; margin:0; color:var(--accent,#0f766e);}
.k-big small {font-size:.95rem; color:var(--k-muted); max-width:340px; line-height:1.35;}
.k-story p {font-size:1rem; color:var(--k-text); line-height:1.6; margin:0 0 .55rem 0;}
.k-note2 {font-size:.86rem; color:var(--k-muted); background:#f8fafc; border-radius:10px; padding:.55rem .75rem; margin-top:.6rem;}
.k-rules {margin:.3rem 0 .2rem 0; padding:0; list-style:none;}
.k-rules li {background:#f8fafc; border:1px solid var(--k-line); border-radius:12px; padding:.65rem .8rem; margin:.45rem 0;
             font-size:.95rem; color:var(--k-text); line-height:1.5;}

/* ---------- map legend ---------- */
.k-legend {font-size:.85rem; color:var(--k-text); margin-top:.5rem; background:#fff; border:1px solid var(--k-line);
           border-radius:14px; padding:.7rem .9rem; box-shadow:var(--k-shadow);}
.k-legend .t {font-weight:700; color:var(--k-ink);}
.k-ramp {height:12px; border-radius:6px; margin:.4rem 0 .2rem 0; transform-origin:left; animation:k-grow .6s cubic-bezier(.2,.75,.25,1) both;}
.k-ticks {display:flex; justify-content:space-between; color:var(--k-muted); font-variant-numeric:tabular-nums; font-size:.78rem;}
.k-ends {display:flex; justify-content:space-between; font-weight:600; font-size:.8rem; color:var(--k-text); margin-top:.05rem;}
.k-cats {display:flex; flex-wrap:wrap; gap:.35rem 1rem; margin-top:.4rem;}
.k-cats span {display:inline-flex; align-items:center; gap:.4rem;}
.k-sw {width:12px; height:12px; border-radius:4px; display:inline-block; border:1px solid rgba(0,0,0,.08);}
.k-note {color:var(--k-muted); font-size:.82rem; margin-top:.45rem; line-height:1.45;}

/* ---------- location report ---------- */
.k-card {background:#fff; border:1px solid var(--k-line); border-radius:16px; padding:.95rem 1.05rem; margin-bottom:.75rem;
         box-shadow:var(--k-shadow);}
.k-card h4 {display:flex; align-items:center; gap:.4rem; font-size:.78rem; text-transform:uppercase; letter-spacing:.07em;
            color:var(--k-muted); margin:0 0 .6rem 0; padding:0; font-weight:700;}
.k-town {font-size:1.25rem; font-weight:800; color:var(--k-ink); display:flex; align-items:center; gap:.35rem;}
.k-town .k-ic {color:var(--k-teal);}
.k-sub {font-size:.84rem; color:var(--k-muted); margin-top:.15rem;}
.k-chips {margin-top:.6rem; display:flex; flex-direction:column; gap:.3rem;}
.k-chip {font-size:.85rem; color:#134e4a; background:#ecfdf9; border:1px solid #c6f0e8; border-radius:10px; padding:.32rem .6rem;}
.k-score {display:flex; align-items:center; gap:1rem;}
.k-ring {flex:none;}
.k-ring .bg {fill:none; stroke:#eef2f6; stroke-width:11;}
.k-ring .fg {fill:none; stroke-width:11; stroke-linecap:round; transform:rotate(-90deg); transform-origin:60px 60px;
             animation:k-ring 1.1s cubic-bezier(.2,.75,.25,1) both;}
.k-ring text {font-family:inherit; text-anchor:middle;}
.k-ring .big {font-size:30px; font-weight:800; fill:#0f172a;}
.k-ring .small {font-size:11px; fill:#64748b;}
.k-badge {display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.8rem; font-weight:700; color:#fff;}
.k-say {font-size:.92rem; color:var(--k-text); line-height:1.45; margin:.35rem 0 .3rem 0;}
.k-dims {margin-top:.75rem;}
.k-dim {display:grid; grid-template-columns:7rem 1fr 4.2rem; align-items:center; gap:.55rem; font-size:.86rem; padding:.22rem 0;}
.k-dim .w {text-align:right; color:var(--k-muted); font-size:.8rem;}
.k-bar {height:8px; background:#eef2f6; border-radius:5px; position:relative; overflow:hidden;}
.k-bar i {position:absolute; left:0; top:0; bottom:0; border-radius:5px; transform-origin:left;
          animation:k-grow .9s cubic-bezier(.2,.75,.25,1) both; animation-delay:var(--d,0ms);}
.k-row {display:flex; gap:.65rem; padding:.55rem 0; border-bottom:1px dashed #e8edf2;}
.k-row:last-child {border-bottom:none;}
.k-row > .k-ic {font-size:1.25rem; color:var(--accent,#0f766e); background:color-mix(in srgb, var(--accent,#0f766e) 12%, white);
                border-radius:10px; padding:.35rem; height:fit-content;}
.k-row > div > b {display:block; color:var(--k-ink); font-size:.92rem; margin-bottom:.12rem;}
.k-row span {display:block; font-size:.87rem; color:var(--k-text); line-height:1.45;}
.k-facts {display:flex; flex-direction:column; gap:.55rem; font-size:.86rem;}
.k-fact .l {display:flex; justify-content:space-between; gap:.6rem; align-items:baseline; margin-bottom:.22rem;}
.k-fact .l b {font-variant-numeric:tabular-nums; white-space:nowrap; color:var(--k-ink);}
.k-fact .k-bar {height:5px;}
.k-fact .k-bar i {background:linear-gradient(90deg,#99f6e4,#0f766e);}
.k-empty {text-align:center; padding:1.6rem .8rem 1.2rem .8rem;}
.k-empty .k-ic.big {font-size:2.6rem; color:var(--k-teal); background:#e6f6f4; border-radius:50%; padding:.7rem;}
.k-bob {animation:k-bob 1.6s ease-in-out 3;}
.k-empty b {display:block; font-size:1.05rem; color:var(--k-ink); margin:.8rem 0 .3rem 0;}
.k-empty p {font-size:.9rem; color:var(--k-text); margin:0 0 .9rem 0; line-height:1.5;}
.k-tips {text-align:left; display:flex; flex-direction:column; gap:.45rem; font-size:.88rem; color:var(--k-text);}
.k-tips div {display:flex; gap:.5rem; align-items:flex-start;}
.k-tips .k-ic {color:var(--k-teal);}

/* ---------- How it works ---------- */
.k-stephead {display:flex; align-items:center; gap:.9rem; margin:.6rem 0 .3rem 0;}
.k-stephead .n {flex:none; display:inline-flex; width:2.6rem; height:2.6rem; align-items:center; justify-content:center;
                border-radius:14px; background:linear-gradient(135deg,#0f766e,#14b8a6); color:#fff; font-weight:800; font-size:1.2rem;
                box-shadow:0 6px 16px rgba(15,118,110,.25);}
.k-stephead .k-story-title {margin:0;}
.k-tech {font-size:.85rem; color:var(--k-muted);}
.k-found {margin:.5rem 0 0 0; padding:0; list-style:none;}
.k-found li {position:relative; padding:.35rem 0 .35rem 1.9rem; font-size:.98rem; color:var(--k-text); line-height:1.5;}
.k-found li::before {content:'check_circle'; font-family:'Material Symbols Rounded'; position:absolute; left:0; top:.32rem;
                     font-size:1.25rem; color:var(--accent,#0f766e);}
.k-groups {display:flex; flex-direction:column; gap:.55rem; margin:.4rem 0;}
.k-group {display:flex; flex-direction:column; gap:.3rem; font-size:.93rem; color:var(--k-text);}
.k-group .top {display:flex; gap:.55rem; align-items:baseline; line-height:1.4;}
.k-group .k-sw {width:12px; height:12px; flex:none; transform:translateY(1px);}
.k-group .bot {display:grid; grid-template-columns:1fr 2.8rem; gap:.6rem; align-items:center; padding-left:1.35rem;}
.k-group .k-bar {height:9px;}
.k-group .n {text-align:right; color:var(--k-muted); font-variant-numeric:tabular-nums; font-size:.85rem;}
.k-tree {font-size:.92rem; color:var(--k-text);}
.k-tree .q {display:inline-flex; align-items:center; gap:.4rem; background:#fff; border:1px solid var(--k-line); border-radius:10px;
            padding:.35rem .7rem; font-weight:600; color:var(--k-ink); box-shadow:var(--k-shadow);}
.k-tree .br {margin:.35rem 0 .35rem 1.1rem; padding-left:1rem; border-left:2px dashed #cbd5e1;}
.k-tree .lab {display:inline-block; min-width:2.2rem; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
              color:var(--k-muted); margin-right:.3rem;}
.k-tree .yes > .lab {color:#0f766e;} .k-tree .no > .lab {color:#b45309;}
.k-tree .yes, .k-tree .no {margin:.3rem 0;}
.k-leaf {display:inline-flex; align-items:center; gap:.3rem; border-radius:999px; padding:.22rem .7rem; font-weight:700; font-size:.85rem;}
.k-leaf.wet {background:#dbeafe; color:#1d4ed8;} .k-leaf.dry {background:#f1f5f9; color:#475569;}
.k-ds {display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:1rem; margin:.6rem 0 1rem 0;}
.k-ds .k-feat p.src {font-size:.8rem; color:var(--k-muted); margin-top:.5rem;}
.k-ds .k-feat p.src .k-ic {font-size:1.05em; background:none; padding:0; color:var(--k-muted); border-radius:0;}
.k-ds .k-feat code {font-size:.75rem; background:#f1f5f9; border-radius:6px; padding:.05rem .35rem; color:#334155;}

/* ---------- What we found: chapters, quiz and interactive pieces ---------- */
@keyframes k-pop {from {opacity:0; transform:scale(.2);} to {opacity:1; transform:none;}}
@keyframes k-up {from {transform:scaleY(0);} to {transform:scaleY(1);}}
.k-progress {display:flex; align-items:center; gap:.8rem; font-size:.85rem; color:var(--k-muted); margin:.2rem 0 .6rem 0;}
.k-progress .k-bar {flex:1; max-width:340px; height:6px;}
.k-progress .k-bar i {background:linear-gradient(90deg,#14b8a6,#0f766e);}
.k-chq {font-size:1.9rem; font-weight:800; color:var(--k-ink); letter-spacing:-.02em; line-height:1.2; margin:.35rem 0 .2rem 0;}
.k-quiz {background:linear-gradient(135deg,#0b2b33,#0f766e); color:#fff; border-radius:18px; padding:1.1rem 1.3rem .9rem 1.3rem;
         box-shadow:var(--k-shadow2); position:relative; overflow:hidden; margin:.5rem 0 .2rem 0;}
.k-quiz .k-kicker {color:#99f6e4;}
.k-quiz .t {font-size:1.25rem; font-weight:700; margin:.35rem 0 0 0; line-height:1.35;}
.k-quiz .s {font-size:.88rem; color:#ccfbf1; margin:.3rem 0 0 0;}
.k-fb {display:flex; gap:.7rem; align-items:flex-start; border-radius:14px; padding:.8rem 1rem; margin:.4rem 0 .6rem 0;
       animation:k-pop .45s cubic-bezier(.2,.9,.3,1.3) both; font-size:.98rem; line-height:1.45;}
.k-fb .k-ic {font-size:1.6rem;}
.k-fb.ok {background:#ecfdf5; border:1px solid #a7f3d0; color:#065f46;}
.k-fb.no {background:#fffbeb; border:1px solid #fde68a; color:#92400e;}
.k-opts {display:flex; flex-wrap:wrap; gap:.5rem; margin:.6rem 0 .3rem 0;}
.k-opt {display:inline-flex; align-items:center; gap:.35rem; padding:.38rem .85rem; border-radius:999px; font-size:.9rem;
        border:1px solid var(--k-line); background:#fff; color:#94a3b8;}
.k-opt .k-ic {font-size:1.05rem;}
.k-opt small {font-size:.68rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; opacity:.85; margin-left:.15rem;}
.k-opt.right {background:#ecfdf5; border-color:#34d399; color:#065f46; font-weight:600; animation:k-pop .45s cubic-bezier(.2,.9,.3,1.3) both;}
.k-opt.picked {background:#fef2f2; border-color:#fca5a5; color:#991b1b;}
.k-opt.picked .o {text-decoration:line-through;}
.k-try {display:flex; align-items:center; gap:.45rem; font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
        color:#7c3aed; margin-bottom:.2rem;}
.k-sayit {position:relative; background:#fff; border:1px solid var(--k-line); border-radius:18px; padding:1.1rem 1.3rem 1rem 3.6rem;
          box-shadow:var(--k-shadow); margin:.7rem 0 .5rem 0;}
.k-sayit > .k-ic {position:absolute; left:1rem; top:1.05rem; font-size:1.7rem; color:#d97706; background:#fef3c7; border-radius:12px; padding:.3rem;}
.k-sayit .k-kicker {color:#b45309;}
.k-sayit .q {font-size:1.08rem; color:var(--k-ink); line-height:1.55; margin:.3rem 0 .5rem 0; font-weight:600;}
.k-sayit .w {font-size:.93rem; color:var(--k-text); line-height:1.5; margin:0;}
.k-waffles {display:flex; flex-wrap:wrap; gap:1.6rem; align-items:flex-start;}
.k-wbox {flex:1; min-width:200px; max-width:300px;}
.k-wbox .h {font-size:.88rem; font-weight:700; color:var(--k-ink); margin-bottom:.45rem; line-height:1.35;}
.k-waffle {display:grid; grid-template-columns:repeat(10,1fr); gap:4px; max-width:230px;}
.k-waffle i {aspect-ratio:1; border-radius:4px; background:#e2e8f0; animation:k-pop .35s ease both; animation-delay:calc(var(--i) * 7ms);}
.k-wbox .n {font-size:.9rem; color:var(--k-text); margin-top:.45rem; line-height:1.4;}
.k-wbox .n b {font-size:1.35rem; color:var(--k-ink);}
.k-div {display:flex; flex-direction:column; gap:.7rem; margin:.4rem 0;}
.k-drow {display:grid; grid-template-columns:8.5rem 1fr 4.8rem; gap:.7rem; align-items:center; font-size:.93rem;}
.k-dtrack {position:relative; height:22px; background:#f1f5f9; border-radius:6px;}
.k-dtrack::after {content:''; position:absolute; left:50%; top:-4px; bottom:-4px; width:2px; background:#94a3b8;}
.k-dtrack i {position:absolute; top:0; bottom:0; border-radius:6px; animation:k-grow .7s cubic-bezier(.2,.75,.25,1) both;}
.k-drow .v {font-weight:700; text-align:right; font-variant-numeric:tabular-nums;}
.k-dlab {display:flex; justify-content:space-between; font-size:.78rem; color:var(--k-muted); margin:0 5.5rem 0 9.2rem;}
.k-hb {display:flex; flex-direction:column; gap:.5rem;}
.k-hbr {display:grid; grid-template-columns:var(--lab,7.5rem) 1fr var(--val,5.6rem); gap:.6rem; align-items:center; font-size:.9rem;}
.k-hbr .k-bar {height:12px; border-radius:6px;}
.k-hbr .k-bar i {border-radius:6px;}
.k-hbr .v {text-align:right; font-variant-numeric:tabular-nums; color:var(--k-ink); font-weight:600;}
.k-gauge {display:flex; gap:1.6rem; align-items:flex-end; height:220px; padding:0 .5rem;}
.k-tube {display:flex; flex-direction:column; align-items:center; gap:.35rem; width:92px; height:100%; justify-content:flex-end;}
.k-tube .fill {width:56px; border-radius:10px 10px 4px 4px; transform-origin:bottom; animation:k-up .8s cubic-bezier(.2,.75,.25,1) both;}
.k-tube b {font-size:1.05rem; color:var(--k-ink); font-variant-numeric:tabular-nums;}
.k-tube span {font-size:.8rem; color:var(--k-muted); text-align:center; line-height:1.3;}
.k-result {border-radius:16px; padding:1rem 1.1rem; text-align:center; animation:k-pop .45s cubic-bezier(.2,.9,.3,1.3) both;}
.k-result .k-ic {font-size:2.3rem;}
.k-result b {display:block; font-size:1.35rem; margin-top:.2rem;}
.k-result span {font-size:.88rem;}
.k-result.wet {background:#dbeafe; color:#1e3a8a;} .k-result.dry {background:#fef3c7; color:#78350f;}
.k-truth {font-size:.88rem; border-radius:12px; padding:.55rem .75rem; margin-top:.6rem; background:#f8fafc; border:1px dashed #cbd5e1;}
.k-tree .off {opacity:.32;} .k-tree .off .off {opacity:1;}
.k-tree .q.on {border-color:#0f766e; box-shadow:0 0 0 3px rgba(20,184,166,.18);}
.k-leaf.hit {box-shadow:0 0 0 3px currentColor; animation:k-pop .45s cubic-bezier(.2,.9,.3,1.3) both;}
.k-glance .k-num {font-size:2rem; color:var(--accent,#0f766e);}
.k-glance .k-kicker {color:var(--accent,#0f766e);}
.k-glance .t {font-size:1.02rem; font-weight:700; color:var(--k-ink); margin:.35rem 0 .25rem 0; line-height:1.3;}
.k-glance p {font-size:.9rem; color:var(--k-text); line-height:1.45; margin:0;}
@media (prefers-reduced-motion: reduce) {
  .k-fb, .k-opt, .k-waffle i, .k-dtrack i, .k-tube .fill, .k-result, .k-leaf.hit {animation:none !important;}
}

/* ---------- Streamlit widgets ---------- */
[data-testid^="stBaseButton"] {transition:transform .15s ease, box-shadow .15s ease, background .15s ease;}
[data-testid^="stBaseButton"]:hover {transform:translateY(-1px); box-shadow:0 6px 16px rgba(15,118,110,.16);}
[data-testid="stBaseButton-primary"] {background:linear-gradient(135deg,#0f766e,#14b8a6); border:none;}
[data-testid="stExpander"] details {border-radius:14px; background:#fff;}
[data-testid="stSidebar"] .k-side {font-size:.84rem; color:#94a3b8; line-height:1.5;}
[data-testid="stSidebar"] .k-side b {color:#e2e8f0;}
</style>
"""

CLASS_COLOURS = {"Very low": "#1a8a5a", "Low": "#6aa84f", "Moderate": "#c9a227", "High": "#e07b2a", "Very high": "#c7262b"}
DIM_NAMES = {"heat": "Heat", "flood": "Flood risk", "urbanization": "Growth pressure", "environmental": "Lack of greenery"}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def icon(name: str, cls: str = "") -> str:
    return f"<span class='k-ic {cls}'>{name}</span>"


def page_header(icon_name: str, eyebrow: str, title: str, lead: str = "") -> None:
    st.markdown(f"<div class='k-anim'><span class='k-eyebrow'>{icon(icon_name)} {eyebrow}</span>"
                f"<div class='k-title1'>{title}</div>" + (f"<p class='k-lead'>{lead}</p>" if lead else "") + "</div>",
                unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='k-anim'><div class='k-sec'>{title}</div>"
                + (f"<p class='k-secsub'>{subtitle}</p>" if subtitle else "") + "</div>", unsafe_allow_html=True)


def number(value: float, decimals: int = 0, prefix: str = "", suffix: str = "") -> str:
    """A number that counts up from zero when it appears (see animate_numbers). Shows the final value without JS."""
    text = f"{prefix}{value:,.{decimals}f}{suffix}"
    return (f"<span class='k-num' data-to='{value}' data-dec='{decimals}' data-prefix='{html.escape(prefix)}' "
            f"data-suffix='{html.escape(suffix)}'>{text}</span>")


COUNT_UP_JS = """
<script>
(() => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll('.k-num[data-to]:not([data-done])').forEach((el) => {
    el.dataset.done = '1';
    const to = parseFloat(el.dataset.to), dec = parseInt(el.dataset.dec || '0');
    const fmt = (v) => (el.dataset.prefix || '') + v.toLocaleString('en-US',
      {minimumFractionDigits: dec, maximumFractionDigits: dec}) + (el.dataset.suffix || '');
    if (reduce || !isFinite(to)) { el.textContent = fmt(to); return; }
    el.textContent = fmt(0);              // start from zero at once, even if the first frame comes late
    let t0 = null; const dur = 1500;
    const tick = (t) => {
      if (t0 === null) t0 = t;
      const k = Math.min(1, (t - t0) / dur), eased = 1 - Math.pow(1 - k, 4);
      el.textContent = fmt(to * eased);
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
})();
</script>
"""


def animate_numbers(tag: str = "") -> None:
    """Call once at the end of a page: every number() on the page counts up once. Pass a different tag when the page
    shows different content on a rerun (e.g. another step), so the script runs again."""
    st.html(f"<!-- {html.escape(tag)} -->" + COUNT_UP_JS, unsafe_allow_javascript=True)


def scroll_to_top(tag: str) -> None:
    """Smoothly scroll the page back to the top (used by Next / Previous buttons)."""
    st.html(f"<!-- {html.escape(tag)} --><script>(document.querySelector('[data-testid=\"stMain\"]') || window)"
            ".scrollTo({top: 0, behavior: 'smooth'});</script>", unsafe_allow_javascript=True)


def stat_tiles(items: list[tuple[str, str, str]]) -> None:
    """items: (icon, number html, label)."""
    tiles = "".join(f"<div class='k-stat k-anim' style='--d:{80 * i}ms'>{icon(ic)}<div>{num}</div>"
                    f"<div class='k-lab'>{lab}</div></div>" for i, (ic, num, lab) in enumerate(items))
    st.markdown(f"<div class='k-stats'>{tiles}</div>", unsafe_allow_html=True)


def feature_cards(items: list[tuple[str, str, str, str]]) -> None:
    """items: (icon, title, text, accent colour)."""
    cards = "".join(f"<div class='k-feat k-anim' style='--d:{90 * i}ms; --accent:{acc}'>{icon(ic)}"
                    f"<div class='k-h'>{t}</div><p>{txt}</p></div>" for i, (ic, t, txt, acc) in enumerate(items))
    st.markdown(f"<div class='k-grid'>{cards}</div>", unsafe_allow_html=True)


def story(kicker_icon: str, kicker: str, title: str, big: str, big_label: str, paragraphs: list[str],
          accent: str = "#0f766e", note: str = "") -> None:
    body = "".join(f"<p>{p}</p>" for p in paragraphs if p)
    st.markdown(
        f"<div class='k-story k-anim' style='--accent:{accent}'><span class='k-kicker'>{icon(kicker_icon)} {kicker}</span>"
        f"<div class='k-story-title'>{title}</div><div class='k-big'>{big}<small>{big_label}</small></div>{body}"
        + (f"<div class='k-note2'>{icon('info')} {note}</div>" if note else "") + "</div>", unsafe_allow_html=True)


def waffle(parts: list[tuple[float, str]], title: str, caption: str, total: int = 100) -> str:
    """100 squares; parts = [(how many, colour), ...] filled in order, the rest grey."""
    cells, i = [], 0
    for count, colour in parts:
        for _ in range(int(round(count))):
            if i < total:
                cells.append(f"<i style='--i:{i}; background:{colour}'></i>")
                i += 1
    cells += [f"<i style='--i:{k}'></i>" for k in range(i, total)]
    return f"<div class='k-wbox'><div class='h'>{title}</div><div class='k-waffle'>{''.join(cells)}</div><div class='n'>{caption}</div></div>"


def diverging_bars(rows: list[tuple[str, float, str]], max_abs: float, unit: str = "°C") -> str:
    """Bars growing left (negative) or right (positive) from a middle line. rows = (label, value, colour)."""
    out = []
    for label, v, colour in rows:
        w = 50 * min(abs(v), max_abs) / max_abs
        pos = f"left:50%; width:{w:.1f}%; transform-origin:left" if v >= 0 else f"right:50%; width:{w:.1f}%; transform-origin:right"
        out.append(f"<div class='k-drow'><span>{label}</span><div class='k-dtrack'><i style='{pos}; background:{colour}'></i></div>"
                   f"<span class='v' style='color:{colour}'>{v:+.1f} {unit}</span></div>")
    return f"<div class='k-div'>{''.join(out)}</div>"


def hbars(rows: list[tuple[str, float, str, str]], label_width: str = "7.5rem", value_width: str = "5.6rem") -> str:
    """Simple horizontal bars. rows = (label, fraction 0..1 of the longest bar, colour, value text)."""
    out = "".join(f"<div class='k-hbr'><span>{html.escape(label)}</span><div class='k-bar'><i style='width:{100 * f:.1f}%; "
                  f"background:{c}; --d:{60 * i}ms'></i></div><span class='v'>{v}</span></div>"
                  for i, (label, f, c, v) in enumerate(rows))
    return f"<div class='k-hb' style='--lab:{label_width}; --val:{value_width}'>{out}</div>"


def say_it(sentence: str, why: str) -> None:
    st.markdown(f"<div class='k-sayit k-anim'>{icon('record_voice_over')}<span class='k-kicker'>Say it in one breath</span>"
                f"<p class='q'>“{sentence}”</p><p class='w'><b>Why it matters:</b> {why}</p></div>", unsafe_allow_html=True)


def tree_html(node: dict, values: dict | None = None) -> str:
    """The decision tree as nested yes/no questions. With values, the path for that place is highlighted."""
    def walk(n: dict, on: bool) -> str:
        if "leaf" in n:
            hit = " hit" if values is not None and on else ""
            return (f"<span class='k-leaf wet{hit}'>{icon('water_drop')} Water likely</span>" if n["leaf"] == 1
                    else f"<span class='k-leaf dry{hit}'>{icon('wb_sunny')} Probably dry</span>")
        yes = None if values is None else values[n["feat"]] <= n["val"]

        def side(cls: str, label: str, child: dict, taken: bool) -> str:
            off = " off" if values is not None and not (on and taken) else ""
            return (f"<div class='{cls}{off}'><span class='lab'>{label}</span>"
                    f"{walk(child, on and taken if values is not None else True)}</div>")
        q_on = " on" if values is not None and on else ""
        return (f"<div class='q{q_on}'>{icon('help')} {plain.tree_question(n['feat'], n['val'])}</div><div class='br'>"
                + side("yes", "Yes", n["yes"], yes is True) + side("no", "No", n["no"], yes is False) + "</div>")
    return f"<div class='k-tree'>{walk(node, True)}</div>"


def step_header(n: int, title: str, technical: str) -> None:
    st.markdown(f"<div class='k-stephead k-anim'><span class='n'>{n}</span><div><div class='k-story-title'>{title}</div>"
                f"<span class='k-tech'>{icon('school')} Data-mining name: {technical}</span></div></div>", unsafe_allow_html=True)


def explain(question: str, plain_words: str) -> None:
    """Two cards: the question a step answers, and how it works in everyday terms."""
    feature_cards([("help", "The question", question, "#0f766e"), ("lightbulb", "In plain words", plain_words, "#d97706")])


def found_list(title: str, items: list[str], accent: str = "#0f766e", ic: str = "task_alt") -> None:
    lis = "".join(f"<li>{x}</li>" for x in items if x)
    st.markdown(f"<div class='k-story k-anim' style='--accent:{accent}; --d:120ms'><span class='k-kicker'>{icon(ic)} {title}</span>"
                f"<ul class='k-found'>{lis}</ul></div>", unsafe_allow_html=True)


def groups_html(rows: list[tuple[str, str, int, float]]) -> str:
    """rows: (colour, name, number of areas, share). One line per group with a share bar."""
    out = "".join(f"<div class='k-group'><div class='top'><i class='k-sw' style='background:{c}'></i><span>{html.escape(n)}</span></div>"
                  f"<div class='bot'><div class='k-bar' title='{k:,} areas'><i style='width:{100 * s:.0f}%; background:{c}; "
                  f"--d:{120 * i}ms'></i></div><span class='n'>{s:.0%}</span></div></div>" for i, (c, n, k, s) in enumerate(rows))
    return f"<div class='k-groups'>{out}</div>"


def map_button(layer_id: str, key: str) -> None:
    """Button that opens the map on a given layer."""
    from map_layers import BY_ID
    layer = BY_ID[layer_id]
    if st.button(layer.title, key=key, icon=":material/map:"):
        st.session_state.map_theme = layer.theme
        st.session_state.setdefault("map_layers", {})[layer.theme] = layer_id
        for k in ("w_theme", f"w_layer_{layer.theme}"):
            st.session_state.pop(k, None)
        st.switch_page("views/map_explorer.py")


def map_buttons(layer_ids: list[str], key: str, label: str = "See it on the map") -> None:
    st.markdown(f"<div style='font-size:.85rem;color:#64748b;margin:.2rem 0 .1rem 0'>{icon('travel_explore')} {label}</div>",
                unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        for lid in layer_ids:
            map_button(lid, f"{key}_{lid}")


def pct_text(x: float) -> str:
    return f"{100 * x:.0f}\N{NO-BREAK SPACE}%"   # keeps "22 %" on one line


# ------------------------------------------------------------------------------------------------- legend
def _fmt(v: float, decimals: int) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:,.{decimals}f}"


def legend_html(layer, legend: dict) -> str:
    if legend["type"] == "ramp":
        grad = ", ".join(legend["colors"])
        ticks = "".join(f"<span>{_fmt(t, legend['decimals'])}</span>" for t in legend["ticks"])
        ends = (f"<div class='k-ends'><span>{icon('west')} {layer.low}</span><span>{layer.high} {icon('east')}</span></div>"
                if layer.low or layer.high else "")
        body = (f"<div><span class='t'>{html.escape(layer.title)}</span> <span style='color:#64748b'>· {html.escape(layer.unit)}</span></div>"
                f"<div class='k-ramp' style='background:linear-gradient(90deg,{grad})'></div><div class='k-ticks'>{ticks}</div>{ends}")
    else:
        items = "".join(f"<span><i class='k-sw' style='background:{c or '#e5e7eb'}'></i>{html.escape(str(lab))}</span>"
                        for lab, c in legend["items"])
        body = f"<div class='t'>{html.escape(layer.title)}</div><div class='k-cats'>{items}</div>"
    note = (f"<div class='k-note'>{icon('info')} {html.escape(layer.note)}"
            + (f" <span style='opacity:.75'>· Source: {html.escape(layer.source)}</span>" if layer.source else "") + "</div>")
    return f"<div class='k-legend k-fadein'>{body}{note}</div>"


# ------------------------------------------------------------------------------------------------ location report
# (column, label, unit, decimals, multiply)
FACTS = [
    ("lst_2024", "Ground temperature, summer 2024", "°C", 1, 1),
    ("ndvi", "Greenness (0 = bare, 1 = lush)", "", 2, 1),
    ("built_share", "Covered by buildings", "%", 0, 100),
    ("bare_share", "Bare ground", "%", 0, 100),
    ("elevation_m", "Height above sea level", "m", 0, 1),
    ("rain_monsoon_normal_mm", "Monsoon rain in a normal year", "mm", 0, 1),
    ("water_occurrence_pct", "Satellite images showing water", "%", 1, 1),
    ("pop_2025", "People living here (2025)", "", 0, 1),
    ("pop_density_2025", "People per km²", "", 0, 1),
    ("road_density", "Roads", "km per km²", 1, 1),
    ("building_density", "Mapped buildings", "per km²", 0, 1),
    ("dist_coast_m", "Distance to the sea", "km", 1, 0.001),
]


def _ring(rank: float, colour: str) -> str:
    """Animated ring: how many of 100 Karachi areas are less stressed than this one."""
    c = 2 * math.pi * 50
    off = c * (1 - rank / 100)
    return (f"<svg class='k-ring' viewBox='0 0 120 120' width='112' height='112'>"
            f"<circle class='bg' cx='60' cy='60' r='50'/>"
            f"<circle class='fg' cx='60' cy='60' r='50' style='stroke:{colour}; stroke-dasharray:{c:.1f}; "
            f"stroke-dashoffset:{off:.1f}; --k-c:{c:.1f}'/>"
            f"<text x='60' y='62' class='big'>{rank:.0f}</text><text x='60' y='80' class='small'>out of 100</text></svg>")


def _dim_colour(v: float) -> str:
    return ["#1a8a5a", "#8cc66e", "#e3c13b", "#f39a4e", "#c7262b"][min(4, int(v * 5))]


def _row(ic: str, accent: str, title: str, lines: list[str]) -> str:
    text = "".join(f"<span>{x}</span>" for x in lines if x)
    return f"<div class='k-row' style='--accent:{accent}'>{icon(ic)}<div><b>{title}</b>{text}</div></div>"


def _hotspot_text(v, inside: str, alone: str) -> str:
    if not is_num(v):
        return ""
    v = int(v)
    return inside.format(n=v + 1) if v >= 0 else (alone if v == -1 else "")


def report_html(gid: str, row: pd.Series, pct: pd.Series, names: dict) -> str:
    town = row.town if isinstance(row.town, str) else "Outside the town boundaries"
    cover = plain.COVER_WORDS.get(str(row.dominant_cover), str(row.dominant_cover))
    chips = "".join(f"<div class='k-chip'>{icon('auto_awesome')} {x}</div>" for x in plain.stand_out(pct))
    head = (f"<div class='k-card k-slide'><div class='k-town'>{icon('location_on')}{html.escape(town)}</div>"
            f"<div class='k-sub'>Area {gid} · 500 m × 500 m · mostly {cover}</div>"
            + (f"<div class='k-chips'>{chips}</div>" if chips else "") + "</div>")

    # overall stress
    if is_num(row.get("uvi")):
        cls, rank = row.uvi_class, float(row.uvi_rank)
        colour = CLASS_COLOURS.get(cls, "#888")
        lo, hi = float(row.rank_p05), float(row.rank_p95)
        if lo >= 60:
            sure = "This is solid: the area stays near the top however you weigh the four kinds of stress."
        elif hi - lo > 40:
            sure = (f"This depends on what you care about most: weighing the four stresses differently puts it anywhere "
                    f"between {lo:.0f} and {hi:.0f} out of 100.")
        else:
            sure = f"Fairly certain: with other weightings it stays between {lo:.0f} and {hi:.0f} out of 100."
        dims = ""
        for i, (d, label) in enumerate(DIM_NAMES.items()):
            v = row.get(f"dim_{d}")
            if is_num(v):
                dims += (f"<div class='k-dim'><span>{label}</span><div class='k-bar'><i style='width:{100 * v:.0f}%;"
                         f"background:{_dim_colour(v)}; --d:{150 + 90 * i}ms'></i></div><span class='w'>{plain.level_word(v)}</span></div>")
            else:
                dims += f"<div class='k-dim'><span>{label}</span><div></div><span class='w'>no data</span></div>"
        regime = plain.group_label(names, "stress regimes", row.get("stress_regime"))
        spot = _hotspot_text(row.get("stress_hotspot"), "Part of stress hot spot #{n}: a large patch of the most stressed areas.",
                             "Among the 10 % most stressed areas, but not part of a larger patch.")
        stress = (f"<div class='k-card k-slide' style='--d:70ms'><h4>{icon('crisis_alert')} Overall stress</h4>"
                  f"<div class='k-score'>{_ring(rank, colour)}<div><span class='k-badge' style='background:{colour}'>{cls} stress</span>"
                  f"<p class='k-say'>More stressed than <b>{min(rank, 99):.0f} %</b> of Karachi.</p></div></div>"
                  f"<p class='k-say' style='font-size:.83rem;color:#64748b'>{icon('balance')} {sure}</p>"
                  f"<div class='k-dims'>{dims}</div>"
                  f"<div class='k-row' style='--accent:#7c3aed; margin-top:.4rem'>{icon('category')}<div><b>Type of stress</b>"
                  f"<span>{html.escape(regime)}</span>" + (f"<span>{spot}</span>" if spot else "") + "</div></div></div>")
    else:
        stress = (f"<div class='k-card k-slide'><h4>{icon('crisis_alert')} Overall stress</h4>"
                  "<p class='k-say'>Not scored: too many measurements are missing here.</p></div>")

    # what the analysis found
    rel, lst = row.get("lst_rel_2024"), row.get("lst_2024")
    heat_lines = [f"The ground is <b>{abs(rel):.1f} °C {'hotter' if rel > 0 else 'cooler'}</b> than a typical spot in Karachi "
                  f"on summer mornings ({lst:.0f} °C in 2024)." if is_num(rel) and is_num(lst) else "No temperature measurement.",
                  f"Kind of area: {html.escape(plain.group_label(names, 'heat profiles', row.get('heat_cluster')))}",
                  _hotspot_text(row.get("heat_hotspot"), "Part of heat hot spot #{n}: a large patch of the hottest ground.",
                                "One of the hottest 10 % of areas, on its own."),
                  {"warmer than context": "Unusually hot for its kind of land and its neighbours.",
                   "cooler than context": "Unusually cool for its kind of land and its neighbours."}.get(row.get("heat_anomaly"), "")]
    prob = row.get("flood_probability")
    if is_num(prob):
        likely = row.get("predicted") == 1
        water_lines = [f"The prediction model says water is <b>{'likely' if likely else 'unlikely'}</b> to collect here "
                       f"(score {prob:.2f} out of 1).",
                       "Satellites have seen water come and go here in the past." if row.get("water_observed") == 1
                       else "Satellites have not seen water collect here.",
                       {1: "Radar saw flood water here after the 2020 or 2022 storms.",
                        0: "Radar did not see flood water here in 2020 or 2022 (it can miss water between buildings)."}
                       .get(row.get("radar_flooded"), "No radar pictures of this spot after the storms.")]
    else:
        water_lines = ["Not predicted: permanent water, or some measurements are missing."]
    change_lines = [html.escape(plain.group_label(names, "urban change", row.get("urban_cluster"))),
                    {"unusual vegetation loss": "Lost greenery unusually fast for an area like this.",
                     "unusual vegetation gain": "Became greener unusually fast for an area like this."}.get(row.get("change_anomaly"), "")]
    found = (f"<div class='k-card k-slide' style='--d:140ms'><h4>{icon('insights')} What the analysis found here</h4>"
             + _row("local_fire_department", "#dc2626", "Heat", heat_lines)
             + _row("water_drop", "#2563eb", "Water and flooding", water_lines)
             + _row("trending_up", "#7c3aed", "How it changed since 2001", change_lines)
             + _row("route", "#475569", "Roads and buildings",
                    [html.escape(plain.group_label(names, "infrastructure", row.get("infra_cluster")))])
             + "</div>")

    # key facts
    rows = []
    for col, label, unit, dec, mult in FACTS:
        v = row.get(col)
        if not is_num(v):
            val, bar = "no data", ""
        else:
            val = f"{_fmt(v * mult, dec)} {unit}".strip()
            p = pct.get(col)
            bar = (f"<div class='k-bar' title='Higher than {p:.0f} % of Karachi'><i style='width:{p:.0f}%'></i></div>"
                   if is_num(p) else "")
        rows.append(f"<div class='k-fact'><div class='l'><span>{label}</span><b>{val}</b></div>{bar}</div>")
    facts = (f"<div class='k-card k-slide' style='--d:210ms'><h4>{icon('fact_check')} Key facts</h4>"
             f"<div class='k-facts'>{''.join(rows)}</div>"
             "<div class='k-note'>Bars compare this area with the rest of Karachi: a full bar means higher than every other area.</div></div>")
    return head + stress + found + facts


def empty_report_html() -> str:
    tips = [("ads_click", "<b>Click</b> any square to see its full story here."),
            ("mouse", "<b>Hover</b> to see the value under your pointer."),
            ("layers", "Pick a <b>topic</b> above, then a <b>map</b> from the list."),
            ("zoom_in", "Use <b>Zoom to</b> to fly to a town.")]
    tip_html = "".join(f"<div>{icon(ic)}<span>{t}</span></div>" for ic, t in tips)
    return (f"<div class='k-card k-slide k-empty'>{icon('touch_app', 'big k-bob')}<b>Pick a place on the map</b>"
            f"<p>Every square is an area of 500 m × 500 m — about 35 football pitches.</p>"
            f"<div class='k-tips'>{tip_html}</div></div>")


# ------------------------------------------------------------------------------------------------- charts
# Charts are written as small Vega-Lite specs (plain dicts) for st.vega_lite_chart. This takes ~10 ms per chart;
# st.line_chart / st.bar_chart / Altair build and validate a spec on every rerun and take several hundred ms.
ACCENT = "#0f766e"


def _chart(data: pd.DataFrame, spec: dict, height: int) -> None:
    st.vega_lite_chart(data, {**spec, "height": height}, width="stretch")


def _domain(values: pd.Series, include_zero: bool = False, pad: float = 0.0) -> list[float]:
    """Axis range given explicitly, so Vega does not have to compute it (and warn) before the data arrives."""
    lo, hi = float(values.min()), float(values.max())
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    margin = pad * (hi - lo)
    return [lo - margin, hi + margin]


def line_chart(data, x: str, y: str, color: str | None = None, x_title: str | None = None, y_title: str | None = None,
               height: int = 250) -> None:
    """Lines with points; x is an integer quantity (K, year)."""
    enc = {"x": {"field": x, "type": "quantitative", "title": x_title or x, "axis": {"format": "d", "tickMinStep": 1},
                 "scale": {"domain": _domain(data[x])}},
           "y": {"field": y, "type": "quantitative", "title": y_title or y,
                 "scale": {"domain": _domain(data[y], pad=0.05), "nice": True}},
           "tooltip": [{"field": x}, {"field": y, "format": ",.3f"}] + ([{"field": color}] if color else [])}
    if color:
        enc["color"] = {"field": color, "type": "nominal", "title": None, "legend": {"orient": "bottom"}}
    else:
        enc["color"] = {"value": ACCENT}
    _chart(data, {"mark": {"type": "line", "point": True, "strokeWidth": 2}, "encoding": enc}, height)


def bar_chart(data, category: str, value: str, horizontal: bool = False, order: str | None = "-value",
              value_title: str | None = None, category_title: str | None = None, height: int = 250,
              value_format: str = ",.2f", colour: dict | str = ACCENT, category_axis: dict | None = None) -> None:
    """Bars. order: "-value" (largest first), "value" (smallest first) or None (keep the data's order)."""
    sort = {"-value": "-x" if horizontal else "-y", "value": "x" if horizontal else "y", None: None}[order]
    cat = {"field": category, "type": "nominal", "title": category_title if category_title is not None else category,
           "sort": sort, "axis": {"labelLimit": 220, **({} if horizontal else {"labelAngle": 0}), **(category_axis or {})}}
    val = {"field": value, "type": "quantitative", "title": value_title or value,
           "scale": {"domain": _domain(data[value], include_zero=True), "nice": True}}
    enc = {"x": val, "y": cat} if horizontal else {"x": cat, "y": val}
    enc["color"] = colour if isinstance(colour, dict) else {"value": colour}
    enc["tooltip"] = [{"field": category}, {"field": value, "format": value_format}]
    _chart(data, {"mark": {"type": "bar", "cornerRadiusEnd": 3}, "encoding": enc}, height)


COVER_COLOURS = {"built-up": "#6b7280", "bare": "#c2410c", "vegetated": "#15803d"}


def heat_by_cover_chart(heat, height: int = 250, plain_words: bool = False) -> None:
    """Relative ground temperature of built-up / bare / green areas per Landsat year (years on a true time axis)."""
    long = heat.melt(id_vars="epoch", value_vars=[f"rel_lst_{k}" for k in COVER_COLOURS],
                     var_name="land cover", value_name="rel_lst")
    long["land cover"] = long["land cover"].str.replace("rel_lst_", "", regex=False)
    names = {"built-up": "Built-up areas", "bare": "Bare ground", "vegetated": "Green areas"} if plain_words else \
        {k: k for k in COVER_COLOURS}
    long["land cover"] = long["land cover"].map(names)
    epochs = sorted(int(e) for e in heat.epoch.unique())
    lo, hi = _domain(long.rel_lst, include_zero=True, pad=0.05)
    y_title = "°C vs a typical spot" if plain_words else "°C vs city median"
    spec = {"layer": [
        {"mark": {"type": "rule", "color": "#9ca3af", "strokeDash": [4, 3]}, "encoding": {"y": {"datum": 0}}},
        {"mark": {"type": "line", "point": {"filled": True, "size": 60}, "strokeWidth": 3}, "encoding": {
            "x": {"field": "epoch", "type": "quantitative", "title": "Year" if plain_words else "Landsat epoch",
                  "axis": {"format": "d", "values": epochs}, "scale": {"domain": [epochs[0], epochs[-1]]}},
            "y": {"field": "rel_lst", "type": "quantitative", "title": y_title, "scale": {"domain": [lo, hi], "nice": True}},
            "color": {"field": "land cover", "type": "nominal", "title": None, "legend": {"orient": "bottom"},
                      "scale": {"domain": [names[k] for k in COVER_COLOURS], "range": list(COVER_COLOURS.values())}},
            "tooltip": [{"field": "epoch", "title": "year"}, {"field": "land cover"},
                        {"field": "rel_lst", "format": "+.1f", "title": "°C vs typical"}]}},
    ]}
    _chart(long, spec, height)
