#!/usr/bin/env python3
"""Build a zero-dependency offline HTML viewer for full-res ACR vs WRCG comparisons.

Scans `work/autocam/` for all 19 main countries (Set A / Wave 1 / Wave 2 / Wave 3 = 190 pairs)
and Set B (5 core countries = 50 pairs), validates every relative path and PNG dimension,
checks camera lock deltas across manifests, and emits `work/autocam/compare_viewer.html`.

Usage:
    python tools/build-compare-viewer.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import sys
from typing import Any


LOGICAL_WIDTH = 2560
LOGICAL_HEIGHT = 1440
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
IGNORED_PREFIXES = ("overview", "compare_")
IGNORED_SUFFIXES = ("_compare",)


@dataclass(frozen=True)
class CandidateSource:
    rel_dir: str
    build_label: str
    build_key: str
    build_group: str


@dataclass(frozen=True)
class StageSpec:
    slug: str
    code: str
    country: str
    stage_title: str
    set_id: str  # "main" or "set_b"
    wrcg_rel_dir: str
    shotlist_rel_path: str
    acr_candidates: tuple[CandidateSource, ...]
    legacy_rel_dir: str | None = None
    note: str | None = None


MAIN_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        slug="se_ss3",
        code="SE",
        country="Sweden",
        stage_title="Sweden — SS3",
        set_id="set_a",
        wrcg_rel_dir="wrcg_set_a_trial1/se_ss3",
        shotlist_rel_path="set_a/se_ss3.json",
        legacy_rel_dir="set_a_before/se_ss3",
        acr_candidates=(
            CandidateSource("iter41b_verify/se_ss3", "v0.1 (Iter 41b)", "iter41b", "v0.1 Final"),
            CandidateSource("iter32_verify/se_ss3", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/se_ss3", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/se_ss3", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/se_ss3", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/se_ss3", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/se_ss3", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter15_verify/se_ss3", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/se_ss3", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/se_ss3", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/se_ss3", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/se_ss3", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/se_ss3", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/se_ss3", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/se_ss3", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("set_a_after_v6/se_ss3", "Iter 6", "iter6", "Iter 6 (Set A)"),
        ),
    ),
    StageSpec(
        slug="mx_mexico",
        code="MX",
        country="Mexico",
        stage_title="Mexico — Media Luna",
        set_id="set_a",
        wrcg_rel_dir="wrcg_set_a_trial1/mx_mexico",
        shotlist_rel_path="set_a/mx_mexico.json",
        legacy_rel_dir="set_a_before/mx_mexico",
        acr_candidates=(
            CandidateSource("iter42_verify/mx_mexico", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/mx_mexico", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter21_verify/mx_mexico", "Iter 21", "iter21", "Iter 21 (Fresh)"),
            CandidateSource("iter20_verify/mx_mexico", "Iter 20", "iter20", "Iter 20 (Fresh)"),
            CandidateSource("iter19_verify/mx_mexico", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/mx_mexico", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/mx_mexico", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter15_verify/mx_mexico", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/mx_mexico", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/mx_mexico", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/mx_mexico", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/mx_mexico", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/mx_mexico", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/mx_mexico", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/mx_mexico", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("set_a_after_v6/mx_mexico", "Iter 6", "iter6", "Iter 6 (Set A)"),
        ),
    ),
    StageSpec(
        slug="ke_kenya",
        code="KE",
        country="Kenya",
        stage_title="Kenya — Ngema",
        set_id="set_a",
        wrcg_rel_dir="wrcg_set_a_trial1/ke_kenya",
        shotlist_rel_path="set_a/ke_kenya.json",
        legacy_rel_dir="set_a_before/ke_kenya",
        acr_candidates=(
            CandidateSource("iter42_verify/ke_kenya", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/ke_kenya", "Iter 34", "iter34", "Iter 34 (Final)"),
            CandidateSource("iter32_verify/ke_kenya", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter24_verify/ke_kenya", "Iter 24", "iter24", "Iter 24 (Fresh)"),
            CandidateSource("iter19_verify/ke_kenya", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/ke_kenya", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/ke_kenya", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/ke_kenya", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/ke_kenya", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter12_verify/ke_kenya", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/ke_kenya", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/ke_kenya", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/ke_kenya", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/ke_kenya", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("set_a_after_v6/ke_kenya", "Iter 6", "iter6", "Iter 6 (Set A)"),
        ),
    ),
    StageSpec(
        slug="fr_ss1",
        code="FR",
        country="France",
        stage_title="France — SS1 (Corse)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w1_trial1/fr_ss1",
        shotlist_rel_path="iter38_verify/new_maps_w1/fr_ss1.json",
        acr_candidates=(
            CandidateSource("iter42_verify/fr_ss1", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/fr_ss1", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/fr_ss1", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/fr_ss1", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/fr_ss1", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/fr_ss1", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/fr_ss1", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter15_verify/fr_ss1", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/fr_ss1", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/fr_ss1", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/fr_ss1", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/fr_ss1", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/fr_ss1", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/fr_ss1", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/fr_ss1", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w1_v3/fr_ss1", "W1-v3", "w1v3", "W1-v3 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="ee_ss2",
        code="EE",
        country="Estonia",
        stage_title="Estonia — SS2 (Otepää)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w2_trial1/ee_ss2",
        shotlist_rel_path="new_maps_w2/ee_ss2/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/ee_ss2", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/ee_ss2", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter24_verify/ee_ss2", "Iter 24", "iter24", "Iter 24 (Fresh)"),
            CandidateSource("iter23_verify/ee_ss2", "Iter 23", "iter23", "Iter 23 (Fresh)"),
            CandidateSource("iter22_verify/ee_ss2", "Iter 22", "iter22", "Iter 22 (Fresh)"),
            CandidateSource("iter21_verify/ee_ss2", "Iter 21", "iter21", "Iter 21 (Fresh)"),
            CandidateSource("iter20_verify/ee_ss2", "Iter 20", "iter20", "Iter 20 (Fresh)"),
            CandidateSource("iter19_verify/ee_ss2", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/ee_ss2", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/ee_ss2", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/ee_ss2", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/ee_ss2", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter12_verify/ee_ss2", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/ee_ss2", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/ee_ss2", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/ee_ss2", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/ee_ss2", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w2/ee_ss2", "W2", "w2", "W2 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="de_panzerplatte",
        code="DE",
        country="Germany",
        stage_title="Germany — Panzerplatte",
        set_id="set_a",
        wrcg_rel_dir="wrcg_set_a_trial1/de_panzerplatte",
        shotlist_rel_path="set_a/de_panzerplatte.json",
        legacy_rel_dir="set_a_before/de_panzerplatte",
        acr_candidates=(
            CandidateSource("iter42_verify/de_panzerplatte", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/de_panzerplatte", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter24_verify/de_panzerplatte", "Iter 24", "iter24", "Iter 24 (Fresh)"),
            CandidateSource("iter19_verify/de_panzerplatte", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/de_panzerplatte", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/de_panzerplatte", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter15_verify/de_panzerplatte", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/de_panzerplatte", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/de_panzerplatte", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/de_panzerplatte", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter8_verify/de_panzerplatte", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("set_a_after_v6/de_panzerplatte", "Iter 6", "iter6", "Iter 6 (Set A)"),
        ),
    ),
    StageSpec(
        slug="jp_japan",
        code="JP",
        country="Japan",
        stage_title="Japan — Okazaki",
        set_id="set_a",
        wrcg_rel_dir="wrcg_jp_trial1",
        shotlist_rel_path="set_a/jp_japan.json",
        legacy_rel_dir="set_a_before/jp_japan",
        acr_candidates=(
            CandidateSource("iter42_verify/jp_japan", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/jp_japan", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/jp_japan", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/jp_japan", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/jp_japan", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter12_verify/jp_japan", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/jp_japan", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter8_verify/jp_japan", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("set_a_after_v6/jp_japan", "Iter 6", "iter6", "Iter 6 (Set A)"),
        ),
        note="Using set_a_after_v6/jp_japan across all 10 shots (iter7_user_bugs/jp_japan_v3 also has bug-fix captures for jp_03/jp_08); WRCG trial1 is 2560×1414.",
    ),
    StageSpec(
        slug="gr_ss3",
        code="GR",
        country="Greece",
        stage_title="Greece — SS3 (Acropolis)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w1_trial1/gr_ss3",
        shotlist_rel_path="iter38_verify/new_maps_w1/gr_ss3.json",
        acr_candidates=(
            CandidateSource("iter42_verify/gr_ss3", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/gr_ss3", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/gr_ss3", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/gr_ss3", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/gr_ss3", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter15_verify/gr_ss3", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/gr_ss3", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/gr_ss3", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/gr_ss3", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter8_verify/gr_ss3", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w1_v3/gr_ss3", "W1-v3", "w1v3", "W1-v3 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="it_ss1",
        code="IT",
        country="Italy",
        stage_title="Italy — SS1 (Sanremo)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w1_trial1/it_ss1",
        shotlist_rel_path="iter38_verify/new_maps_w1/it_ss1.json",
        acr_candidates=(
            CandidateSource("iter42_verify/it_ss1", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/it_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
            CandidateSource("iter32_verify/it_ss1", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/it_ss1", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/it_ss1", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/it_ss1", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter13_verify/it_ss1", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/it_ss1", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter8_verify/it_ss1", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w1_v3/it_ss1", "W1-v3", "w1v3", "W1-v3 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="pt_ss4",
        code="PT",
        country="Portugal",
        stage_title="Portugal — SS4",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w1_trial1/pt_ss4",
        shotlist_rel_path="iter38_verify/new_maps_w1/pt_ss4.json",
        acr_candidates=(
            CandidateSource("iter42_verify/pt_ss4", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter33_verify/pt_ss4", "Iter 33", "iter33", "Iter 33 (Final)"),
            CandidateSource("iter32_verify/pt_ss4", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter23_verify/pt_ss4", "Iter 23", "iter23", "Iter 23 (Fresh)"),
            CandidateSource("iter22_verify/pt_ss4", "Iter 22", "iter22", "Iter 22 (Fresh)"),
            CandidateSource("iter21_verify/pt_ss4", "Iter 21", "iter21", "Iter 21 (Fresh)"),
            CandidateSource("iter20_verify/pt_ss4", "Iter 20", "iter20", "Iter 20 (Fresh)"),
            CandidateSource("iter19_verify/pt_ss4", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/pt_ss4", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/pt_ss4", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/pt_ss4", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/pt_ss4", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter15_verify/pt_ss4", "Iter 15", "iter15", "Iter 15 (Fresh)"),
            CandidateSource("iter14_verify/pt_ss4", "Iter 14", "iter14", "Iter 14 (Fresh)"),
            CandidateSource("iter13_verify/pt_ss4", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/pt_ss4", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/pt_ss4", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/pt_ss4", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/pt_ss4", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/pt_ss4", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w1_v3/pt_ss4", "W1-v3", "w1v3", "W1-v3 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="ar_ss2",
        code="AR",
        country="Argentina",
        stage_title="Argentina — SS2",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w2_trial1/ar_ss2",
        shotlist_rel_path="new_maps_w2/ar_ss2/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/ar_ss2", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/ar_ss2", "Iter 34", "iter34", "Iter 34 (Final)"),
            CandidateSource("iter32_verify/ar_ss2", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter19_verify/ar_ss2", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/ar_ss2", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/ar_ss2", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter13_verify/ar_ss2", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/ar_ss2", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/ar_ss2", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/ar_ss2", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/ar_ss2", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/ar_ss2", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w2/ar_ss2", "W2", "w2", "W2 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="es_ss1",
        code="ES",
        country="Spain",
        stage_title="Spain — SS1",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w2_trial1/es_ss1",
        shotlist_rel_path="new_maps_w2/es_ss1/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/es_ss1", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/es_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
            CandidateSource("iter32_verify/es_ss1", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter20_verify/es_ss1", "Iter 20", "iter20", "Iter 20 (Fresh)"),
            CandidateSource("iter19_verify/es_ss1", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/es_ss1", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/es_ss1", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter17_verify/es_ss1", "Iter 17", "iter17", "Iter 17 (Fresh)"),
            CandidateSource("iter16_verify/es_ss1", "Iter 16", "iter16", "Iter 16 (Fresh)"),
            CandidateSource("iter13_verify/es_ss1", "Iter 13", "iter13", "Iter 13 (Fresh)"),
            CandidateSource("iter12_verify/es_ss1", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter8_verify/es_ss1", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w2/es_ss1", "W2", "w2", "W2 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="mc_ss3",
        code="MC",
        country="Monte Carlo",
        stage_title="Monte Carlo — SS3",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w2_trial1/mc_ss3",
        shotlist_rel_path="new_maps_w2/mc_ss3/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/mc_ss3", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter32_verify/mc_ss3", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter20_verify/mc_ss3", "Iter 20", "iter20", "Iter 20 (Fresh)"),
            CandidateSource("iter19_verify/mc_ss3", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/mc_ss3", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter12_verify/mc_ss3", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter8_verify/mc_ss3", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w2/mc_ss3", "W2", "w2", "W2 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="nz_ss2",
        code="NZ",
        country="New Zealand",
        stage_title="New Zealand — SS2",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w2_trial1/nz_ss2",
        shotlist_rel_path="new_maps_w2/nz_ss2/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/nz_ss2", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter33_verify/nz_ss2", "Iter 33", "iter33", "Iter 33 (Final)"),
            CandidateSource("iter32_verify/nz_ss2", "Iter 32", "iter32", "Iter 32 (Final)"),
            CandidateSource("iter24_verify/nz_ss2", "Iter 24", "iter24", "Iter 24 (Fresh)"),
            CandidateSource("iter19_verify/nz_ss2", "Iter 19", "iter19", "Iter 19 (Fresh)"),
            CandidateSource("iter18_verify/nz_ss2", "Iter 18", "iter18", "Iter 18 (Fresh)"),
            CandidateSource("iter17b_verify/nz_ss2", "Iter 17b/d", "iter17b", "Iter 17b/d (Fresh)"),
            CandidateSource("iter12_verify/nz_ss2", "Iter 12", "iter12", "Iter 12 (Fresh)"),
            CandidateSource("iter11_verify/nz_ss2", "Iter 11", "iter11", "Iter 11 (Fresh)"),
            CandidateSource("iter10_verify/nz_ss2", "Iter 10", "iter10", "Iter 10 (Fresh)"),
            CandidateSource("iter9_verify/nz_ss2", "Iter 9", "iter9", "Iter 9 (Fresh)"),
            CandidateSource("iter8_verify/nz_ss2", "Iter 8", "iter8", "Iter 8 (Fresh)"),
            CandidateSource("new_maps_w2/nz_ss2", "W2", "w2", "W2 (Pre-Iter 8)"),
        ),
    ),
    StageSpec(
        slug="tk_ss1",
        code="TK",
        country="Turkey",
        stage_title="Turkey — SS1 (Datça)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w3_trial1/tk_ss1",
        shotlist_rel_path="new_maps_w3/tk_ss1/shotlist.json",
        acr_candidates=(
            CandidateSource("iter41b_verify/tk_ss1", "v0.1 (Iter 41b)", "iter41b", "v0.1 Final"),
            CandidateSource("iter34_verify/tk_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
        ),
    ),
    StageSpec(
        slug="yp_ss1",
        code="BE",
        country="Belgium",
        stage_title="Belgium — SS1 (Dikkebus)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w3_trial1/yp_ss1",
        shotlist_rel_path="new_maps_w3/yp_ss1/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/yp_ss1", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/yp_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
        ),
    ),
    StageSpec(
        slug="cr_ss1",
        code="HR",
        country="Croatia",
        stage_title="Croatia — SS1 (Grdanjci)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w3_trial1/cr_ss1",
        shotlist_rel_path="new_maps_w3/cr_ss1/shotlist.json",
        acr_candidates=(
            CandidateSource("iter41b_verify/cr_ss1", "v0.1 (Iter 41b)", "iter41b", "v0.1 Final"),
            CandidateSource("iter34_verify/cr_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
        ),
    ),
    StageSpec(
        slug="fi_ss3",
        code="FI",
        country="Finland",
        stage_title="Finland — SS3 (Arvaja)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w3_trial1/fi_ss3",
        shotlist_rel_path="new_maps_w3/fi_ss3/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/fi_ss3", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/fi_ss3", "Iter 34", "iter34", "Iter 34 (Final)"),
        ),
    ),
    StageSpec(
        slug="gb_ss1",
        code="GB",
        country="Wales",
        stage_title="Wales — SS1 (Hafren)",
        set_id="set_a",
        wrcg_rel_dir="wrcg_new_maps_w3_trial1/gb_ss1",
        shotlist_rel_path="new_maps_w3/gb_ss1/shotlist.json",
        acr_candidates=(
            CandidateSource("iter42_verify/gb_ss1", "v0.1 (Iter 43)", "iter43", "v0.1 Final"),
            CandidateSource("iter34_verify/gb_ss1", "Iter 34", "iter34", "Iter 34 (Final)"),
        ),
    ),
)

SET_B_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        slug="mx_mexico",
        code="MX",
        country="Mexico",
        stage_title="Mexico · Set B",
        set_id="set_b",
        wrcg_rel_dir="wrcg_set_b_trial1/mx_mexico",
        shotlist_rel_path="set_b/mx_mexico.json",
        acr_candidates=(
            CandidateSource("set_b_iter8/mx_mexico", "B-Iter 8", "iter8", "Set B"),
            CandidateSource("set_b_iter6/mx_mexico", "B-Iter 6", "setb6", "Set B"),
            CandidateSource("set_b_iter5/mx_mexico", "B-Iter 5", "setb5", "Set B"),
            CandidateSource("set_b_iter4/mx_mexico", "B-Iter 4", "setb4", "Set B"),
        ),
    ),
    StageSpec(
        slug="jp_japan",
        code="JP",
        country="Japan",
        stage_title="Japan · Set B",
        set_id="set_b",
        wrcg_rel_dir="wrcg_set_b_trial1/jp_japan",
        shotlist_rel_path="set_b/jp_japan.json",
        acr_candidates=(
            CandidateSource("set_b_iter8/jp_japan", "B-Iter 8", "iter8", "Set B"),
            CandidateSource("set_b_iter6/jp_japan", "B-Iter 6", "setb6", "Set B"),
            CandidateSource("set_b_iter5/jp_japan", "B-Iter 5", "setb5", "Set B"),
            CandidateSource("set_b_iter4/jp_japan", "B-Iter 4", "setb4", "Set B"),
        ),
    ),
    StageSpec(
        slug="ke_kenya",
        code="KE",
        country="Kenya",
        stage_title="Kenya · Set B",
        set_id="set_b",
        wrcg_rel_dir="wrcg_set_b_trial1/ke_kenya",
        shotlist_rel_path="set_b/ke_kenya.json",
        acr_candidates=(
            CandidateSource("set_b_iter8/ke_kenya", "B-Iter 8", "iter8", "Set B"),
            CandidateSource("set_b_iter6/ke_kenya", "B-Iter 6", "setb6", "Set B"),
            CandidateSource("set_b_iter5/ke_kenya", "B-Iter 5", "setb5", "Set B"),
            CandidateSource("set_b_iter4/ke_kenya", "B-Iter 4", "setb4", "Set B"),
        ),
    ),
    StageSpec(
        slug="de_panzerplatte",
        code="DE",
        country="Germany",
        stage_title="Germany · Set B",
        set_id="set_b",
        wrcg_rel_dir="wrcg_set_b_trial1/de_panzerplatte",
        shotlist_rel_path="set_b/de_panzerplatte.json",
        acr_candidates=(
            CandidateSource("set_b_iter8/de_panzerplatte", "B-Iter 8", "iter8", "Set B"),
            CandidateSource("set_b_iter6/de_panzerplatte", "B-Iter 6", "setb6", "Set B"),
            CandidateSource("set_b_iter5/de_panzerplatte", "B-Iter 5", "setb5", "Set B"),
            CandidateSource("set_b_iter4/de_panzerplatte", "B-Iter 4", "setb4", "Set B"),
        ),
    ),
    StageSpec(
        slug="se_ss3",
        code="SE",
        country="Sweden",
        stage_title="Sweden · Set B",
        set_id="set_b",
        wrcg_rel_dir="wrcg_set_b_trial1/se_ss3",
        shotlist_rel_path="set_b/se_ss3.json",
        acr_candidates=(
            CandidateSource("set_b_iter8/se_ss3", "B-Iter 8", "iter8", "Set B"),
            CandidateSource("set_b_iter6/se_ss3", "B-Iter 6", "setb6", "Set B"),
            CandidateSource("set_b_iter5/se_ss3", "B-Iter 5", "setb5", "Set B"),
            CandidateSource("set_b_iter4/se_ss3", "B-Iter 4", "setb4", "Set B"),
        ),
    ),
)

ALL_STAGES: tuple[StageSpec, ...] = MAIN_STAGES + SET_B_STAGES


def read_png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def discover_shot_pngs(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for png in sorted(folder.glob("*.png")):
        stem_lower = png.stem.lower()
        if stem_lower.startswith(IGNORED_PREFIXES) or stem_lower.endswith(IGNORED_SUFFIXES):
            continue
        found[png.stem] = png
    return found


def load_json_dict(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def short_shot_label(shot_id: str) -> str:
    parts = shot_id.split("_")
    # Drop country prefix and two-digit index (e.g. se_01_start_arch -> Start Arch)
    body = parts[2:] if len(parts) > 2 and parts[1].isdigit() else parts
    text = " ".join(body).title()
    return (
        text.replace("Water Bridge Ambulance", "Bridge / Water")
        .replace("Retaining Wall Cliff", "Wall / Cliff")
        .replace("Trees Bushes Flowers", "Foliage / Trees")
        .replace("Tight Corner Embankment", "Tight Corner")
        .replace("Tunnel Finish Approach", "Tunnel / Finish")
        .replace("Fast Straight Sweep", "Fast Straight")
        .replace("Road Edge Curb", "Road Edge / Curb")
        .replace("Junction Hairpin", "Junction / Hairpin")
        .replace("Valley Overlook", "Valley Overlook")
        .replace("Start Arch", "Start Arch")
    )


def select_acr_candidate(root: Path, spec: StageSpec) -> CandidateSource:
    for candidate in spec.acr_candidates:
        cand_dir = root / candidate.rel_dir
        if cand_dir.is_dir() and discover_shot_pngs(cand_dir):
            return candidate
    tried = ", ".join(c.rel_dir for c in spec.acr_candidates)
    raise FileNotFoundError(f"No ACR captures found for {spec.set_id}/{spec.slug} (checked: {tried})")


def verify_single_frame(
    path: Path,
    size: tuple[int, int],
    *,
    allowed: tuple[tuple[int, int], ...],
) -> None:
    w, h = size
    if size not in allowed:
        exp = " or ".join(f"{aw}x{ah}" for aw, ah in allowed)
        raise ValueError(f"Unexpected resolution for {path}: got {w}x{h}, expected {exp}")
    ratio = w / h if h else 0.0
    if not (1.70 <= ratio <= 1.85):
        raise ValueError(f"Aspect ratio out of single-frame bounds (possible composite): {path} ({w}x{h})")


def build_stage_payload(root: Path, spec: StageSpec) -> dict[str, Any]:
    acr_src = select_acr_candidate(root, spec)
    acr_dir = root / acr_src.rel_dir
    wrcg_dir = root / spec.wrcg_rel_dir
    shotlist_path = root / spec.shotlist_rel_path
    legacy_dir = (root / spec.legacy_rel_dir) if spec.legacy_rel_dir else None

    if not wrcg_dir.is_dir():
        raise FileNotFoundError(f"Missing WRCG directory: {wrcg_dir}")
    if not shotlist_path.is_file():
        raise FileNotFoundError(f"Missing shotlist JSON: {shotlist_path}")
    if legacy_dir is not None and not legacy_dir.is_dir():
        raise FileNotFoundError(f"Missing Legacy Sando directory: {legacy_dir}")

    acr_pngs = discover_shot_pngs(acr_dir)
    wrcg_pngs = discover_shot_pngs(wrcg_dir)
    legacy_pngs = discover_shot_pngs(legacy_dir) if legacy_dir is not None else {}

    acr_manifest_path = acr_dir / "capture_manifest.json"
    wrcg_manifest_path = wrcg_dir / "capture_manifest.json"
    acr_manifest = load_json_dict(acr_manifest_path) if acr_manifest_path.is_file() else {}
    wrcg_manifest = load_json_dict(wrcg_manifest_path) if wrcg_manifest_path.is_file() else {}
    legacy_manifest = (
        load_json_dict(legacy_dir / "capture_manifest.json")
        if legacy_dir is not None and (legacy_dir / "capture_manifest.json").is_file()
        else {}
    )
    shotlist = load_json_dict(shotlist_path)

    acr_by_id = {str(s["id"]): s for s in acr_manifest.get("shots", [])}
    wrcg_by_id = {str(s["id"]): s for s in wrcg_manifest.get("shots", [])}
    legacy_by_id = {str(s["id"]): s for s in legacy_manifest.get("shots", [])}
    sl_by_id = {str(s["id"]): s for s in shotlist.get("shots", [])}

    shot_order = [str(s["id"]) for s in shotlist.get("shots", [])]
    if set(shot_order) != set(acr_pngs) or set(shot_order) != set(wrcg_pngs):
        raise ValueError(
            f"Shot ID mismatch for {spec.set_id}/{spec.slug}: "
            f"shotlist={len(shot_order)}, acr={len(acr_pngs)}, wrcg={len(wrcg_pngs)}"
        )
    if legacy_dir is not None and set(shot_order) != set(legacy_pngs):
        raise ValueError(
            f"Legacy shot ID mismatch for {spec.set_id}/{spec.slug}: "
            f"shotlist={len(shot_order)}, legacy={len(legacy_pngs)}"
        )

    shots: list[dict[str, Any]] = []
    max_pos_diff = 0.0
    max_fov_diff = 0.0

    for idx, sid in enumerate(shot_order, start=1):
        acr_path = acr_pngs[sid]
        wrcg_path = wrcg_pngs[sid]
        acr_size = read_png_size(acr_path)
        wrcg_size = read_png_size(wrcg_path)
        verify_single_frame(acr_path, acr_size, allowed=((2560, 1440),))
        verify_single_frame(wrcg_path, wrcg_size, allowed=((1920, 1080), (2560, 1414)))

        sl_meta = sl_by_id.get(sid, {})
        am = acr_by_id.get(sid, {})
        wm = wrcg_by_id.get(sid, {})

        if "wrcg_pos_m" in am and "wrcg_pos_m" in wm:
            diff = max(abs(float(a) - float(b)) for a, b in zip(am["wrcg_pos_m"], wm["wrcg_pos_m"]))
            max_pos_diff = max(max_pos_diff, diff)
        acr_fov = am.get("actual_cam_fov_deg") or am.get("requested_ue5", {}).get("hfov_deg")
        wrcg_fov = wm.get("hfov_deg")
        if acr_fov is not None and wrcg_fov is not None:
            max_fov_diff = max(max_fov_diff, abs(float(acr_fov) - float(wrcg_fov)))

        legacy_rel: str | None = None
        legacy_res: list[int] | None = None
        if legacy_dir is not None:
            lp = legacy_pngs[sid]
            lsz = read_png_size(lp)
            verify_single_frame(lp, lsz, allowed=((2560, 1440),))
            legacy_rel = lp.relative_to(root).as_posix()
            legacy_res = [lsz[0], lsz[1]]
            lm = legacy_by_id.get(sid, {})
            if "wrcg_pos_m" in lm and "wrcg_pos_m" in wm:
                ldiff = max(abs(float(a) - float(b)) for a, b in zip(lm["wrcg_pos_m"], wm["wrcg_pos_m"]))
                max_pos_diff = max(max_pos_diff, ldiff)

        shots.append(
            {
                "index": idx,
                "id": sid,
                "label": short_shot_label(sid),
                "category": str(sl_meta.get("category", "")),
                "description": str(wm.get("description") or am.get("description") or sl_meta.get("description") or sid),
                "route_s_m": sl_meta.get("route_s_m"),
                "agl_m": sl_meta.get("agl_m"),
                "hfov_deg": wrcg_fov if wrcg_fov is not None else sl_meta.get("hfov_deg"),
                "acr": acr_path.relative_to(root).as_posix(),
                "acr_res": [acr_size[0], acr_size[1]],
                "wrcg": wrcg_path.relative_to(root).as_posix(),
                "wrcg_res": [wrcg_size[0], wrcg_size[1]],
                "legacy": legacy_rel,
                "legacy_res": legacy_res,
            }
        )

    if max_pos_diff > 0.05 or max_fov_diff > 0.05:
        raise ValueError(
            f"Camera lock violation for {spec.set_id}/{spec.slug}: "
            f"max_pos_diff={max_pos_diff:.4f}m, max_fov_diff={max_fov_diff:.4f}deg"
        )

    note = spec.note
    if spec.slug == "jp_japan" and spec.set_id == "set_a" and acr_src.build_key in ("iter43", "iter41b", "iter34", "iter33", "iter32", "iter19", "iter18", "iter17b", "iter12", "iter11", "iter8"):
        note = "WRCG trial1 capture is 2560×1414 (aspect preserved via letterbox)."

    return {
        "slug": spec.slug,
        "code": spec.code,
        "country": spec.country,
        "title": spec.stage_title,
        "set_id": spec.set_id,
        "build_label": acr_src.build_label,
        "build_key": acr_src.build_key,
        "build_group": acr_src.build_group,
        "acr_source_dir": acr_src.rel_dir,
        "wrcg_source_dir": spec.wrcg_rel_dir,
        "legacy_source_dir": spec.legacy_rel_dir,
        "has_legacy": legacy_dir is not None,
        "acr_variant": wrcg_manifest.get("acr_stage_variant"),
        "expected_level": wrcg_manifest.get("expected_level"),
        "weather": wrcg_manifest.get("weather"),
        "max_pos_diff_m": round(max_pos_diff, 5),
        "max_fov_diff_deg": round(max_fov_diff, 5),
        "note": note,
        "shots": shots,
    }


def validate_output_paths(root: Path, stages: list[dict[str, Any]]) -> tuple[int, int]:
    total_refs = 0
    missing = 0
    for stage in stages:
        for shot in stage["shots"]:
            for key in ("acr", "wrcg", "legacy"):
                rel = shot.get(key)
                if rel is None:
                    continue
                total_refs += 1
                if not (root / rel).is_file():
                    print(f"MISSING: {rel}", file=sys.stderr)
                    missing += 1
    return total_refs, missing


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage Studio · Compare Viewer</title>
<style>
  :root {
    --bg: #080b10;
    --panel: #11161f;
    --panel-2: #171e2b;
    --panel-3: #20293a;
    --border: #263144;
    --border-bright: #3a4a66;
    --text: #e8edf5;
    --muted: #92a1b8;
    --dim: #607089;
    --accent: #3b82f6;
    --accent-soft: rgba(59, 130, 246, 0.22);
    --ok: #10b981;
    --ok-soft: rgba(16, 185, 129, 0.2);
    --minor: #f59e0b;
    --minor-soft: rgba(245, 158, 11, 0.2);
    --bug: #f43f5e;
    --bug-soft: rgba(244, 63, 94, 0.22);
    --note-blue: #60a5fa;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100vw;
    height: 100vh;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 12px;
    line-height: 1.35;
  }

  button, textarea { font: inherit; color: inherit; }
  button { cursor: pointer; }

  .app {
    display: flex;
    flex-direction: column;
    width: 100%;
    height: 100%;
    overflow: hidden;
  }

  /* ── Single Top Bar (46px) ─────────────────────────────────────────── */
  .topbar {
    flex: 0 0 46px;
    height: 46px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 0 10px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    user-select: none;
    overflow-x: auto;
    overflow-y: hidden;
    scrollbar-width: none;
  }
  .topbar::-webkit-scrollbar { display: none; }

  .top-left, .top-center, .top-right {
    display: flex;
    align-items: center;
    gap: 7px;
    flex: 0 0 auto;
    min-width: 0;
  }
  .top-left { flex: 1 1 0; max-width: 440px; }
  .top-right { flex: 1 1 0; justify-content: flex-end; }

  .stage-heading {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    overflow: hidden;
    padding-left: 2px;
  }
  .stage-title {
    font-size: 13px;
    font-weight: 700;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .btn {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 9px;
    border-radius: 6px;
    white-space: nowrap;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
  }
  .btn:hover:not(:disabled) { background: var(--panel-3); border-color: var(--border-bright); }
  .btn.active { background: var(--accent-soft); border-color: var(--accent); color: #fff; }
  .btn:disabled { opacity: 0.35; cursor: not-allowed; }
  .btn-primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .btn-primary:hover:not(:disabled) { background: #2563eb; border-color: #2563eb; }
  .btn-ghost-danger {
    color: #fda4af;
    border-color: rgba(244, 63, 94, 0.3);
    background: transparent;
  }
  .btn-ghost-danger:hover:not(:disabled) {
    background: var(--bug-soft);
    border-color: var(--bug);
    color: #fff;
  }

  .seg {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px;
    gap: 1px;
    flex: 0 0 auto;
  }
  .seg-btn {
    border: 0;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 4px;
    white-space: nowrap;
    transition: background 0.12s, color 0.12s;
  }
  .seg-btn:hover:not(:disabled) { color: var(--text); background: var(--panel-2); }
  .seg-btn.active { background: var(--accent); color: #fff; }
  .seg-btn:disabled { opacity: 0.32; cursor: not-allowed; }

  .shot-stepper {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 2px;
  }
  .nav-btn {
    border: 0;
    background: transparent;
    color: var(--text);
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
    white-space: nowrap;
  }
  .nav-btn:hover { background: var(--panel-3); }

  .shot-pills {
    display: inline-flex;
    align-items: center;
    gap: 2px;
  }
  .shot-pill {
    position: relative;
    width: 24px;
    height: 26px;
    border: 1px solid transparent;
    border-radius: 5px;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    transition: background 0.1s, color 0.1s, border-color 0.1s;
  }
  .shot-pill:hover { color: var(--text); background: var(--panel-2); }
  .shot-pill.active {
    background: var(--accent);
    color: #fff;
    border-color: rgba(255, 255, 255, 0.22);
  }
  .shot-dot {
    position: absolute;
    bottom: 2px;
    left: 50%;
    transform: translateX(-50%);
    width: 5px;
    height: 5px;
    border-radius: 50%;
    pointer-events: none;
  }
  .shot-pill.active .shot-dot { box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.55); }
  .dot-ok { background: var(--ok); }
  .dot-minor { background: var(--minor); }
  .dot-bug { background: var(--bug); }
  .dot-note { background: var(--note-blue); }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
    flex: 0 0 auto;
    border: 1px solid transparent;
  }
  .b-iter34 {
    background: rgba(16, 185, 129, 0.48);
    color: #ffffff;
    border-color: rgba(209, 250, 229, 0.99);
  }
  .b-iter33 {
    background: rgba(16, 185, 129, 0.42);
    color: #ecfdf5;
    border-color: rgba(167, 243, 208, 0.98);
  }
  .b-iter32 {
    background: rgba(5, 150, 105, 0.38);
    color: #ecfdf5;
    border-color: rgba(110, 231, 183, 0.96);
  }
  .b-iter24 {
    background: rgba(16, 185, 129, 0.34);
    color: #ecfdf5;
    border-color: rgba(110, 231, 183, 0.95);
  }
  .b-iter23 {
    background: rgba(20, 184, 166, 0.32);
    color: #f0fdfa;
    border-color: rgba(94, 234, 212, 0.92);
  }
  .b-iter22 {
    background: rgba(6, 182, 212, 0.30);
    color: #ecfeff;
    border-color: rgba(103, 232, 249, 0.90);
  }
  .b-iter21 {
    background: rgba(14, 165, 233, 0.28);
    color: #f0f9ff;
    border-color: rgba(125, 211, 252, 0.88);
  }
  .b-iter20 {
    background: rgba(16, 185, 129, 0.28);
    color: #ecfdf5;
    border-color: rgba(16, 185, 129, 0.88);
  }
  .b-iter19 {
    background: rgba(52, 211, 153, 0.24);
    color: #d1fae5;
    border-color: rgba(52, 211, 153, 0.82);
  }
  .b-iter18 {
    background: rgba(56, 189, 248, 0.24);
    color: #e0f2fe;
    border-color: rgba(56, 189, 248, 0.78);
  }
  .b-iter17b {
    background: rgba(129, 140, 248, 0.24);
    color: #e0e7ff;
    border-color: rgba(129, 140, 248, 0.78);
  }
  .b-iter17 {
    background: rgba(250, 204, 21, 0.24);
    color: #fef08a;
    border-color: rgba(250, 204, 21, 0.75);
  }
  .b-iter16 {
    background: rgba(232, 121, 249, 0.24);
    color: #f5d0fe;
    border-color: rgba(232, 121, 249, 0.72);
  }
  .b-iter15 {
    background: rgba(163, 230, 53, 0.24);
    color: #ecfccb;
    border-color: rgba(163, 230, 53, 0.72);
  }
  .b-iter14 {
    background: rgba(56, 189, 248, 0.24);
    color: #bae6fd;
    border-color: rgba(56, 189, 248, 0.72);
  }
  .b-iter13 {
    background: rgba(249, 115, 22, 0.24);
    color: #fed7aa;
    border-color: rgba(251, 146, 60, 0.68);
  }
  .b-iter12 {
    background: rgba(20, 184, 166, 0.24);
    color: #fde68a;
    border-color: rgba(251, 191, 36, 0.65);
  }
  .b-iter11 {
    background: rgba(16, 185, 129, 0.24);
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.60);
  }
  .b-iter10 {
    background: rgba(139, 92, 246, 0.22);
    color: #c4b5fd;
    border-color: rgba(139, 92, 246, 0.55);
  }
  .b-iter9 {
    background: rgba(6, 182, 212, 0.20);
    color: #67e8f9;
    border-color: rgba(6, 182, 212, 0.50);
  }
  .b-iter8 {
    background: rgba(16, 185, 129, 0.18);
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.45);
  }
  .b-muted {
    background: rgba(148, 163, 184, 0.14);
    color: #b4c0d0;
    border-color: rgba(148, 163, 184, 0.28);
  }
  .b-3w {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #f472b6;
    display: inline-block;
    flex: 0 0 auto;
    opacity: 0.85;
  }

  .count-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 18px;
    height: 16px;
    padding: 0 5px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    background: var(--panel-3);
    color: var(--muted);
  }
  .count-pill.has-notes { background: rgba(59, 130, 246, 0.28); color: #bfdbfe; }
  .count-pill.has-ok { background: var(--ok-soft); color: #6ee7b7; }
  .count-pill.has-minor { background: var(--minor-soft); color: #fcd34d; }
  .count-pill.has-bug { background: var(--bug-soft); color: #fda4af; }

  /* ── 3-Pane Workspace ──────────────────────────────────────────────── */
  .workspace {
    flex: 1 1 auto;
    display: flex;
    min-height: 0;
    min-width: 0;
    overflow: hidden;
  }

  /* Left Stages Sidebar */
  .sidebar {
    flex: 0 0 210px;
    width: 210px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--panel);
    border-right: 1px solid var(--border);
    user-select: none;
  }
  .sidebar.collapsed { display: none; }

  .pane-header {
    flex: 0 0 auto;
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }

  .stage-list {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    scrollbar-width: thin;
    scrollbar-color: var(--border-bright) transparent;
  }
  .stage-row {
    width: 100%;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text);
    border-radius: 6px;
    padding: 7px 8px;
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 4px;
    transition: background 0.1s, border-color 0.1s;
  }
  .stage-row:hover { background: var(--panel-2); }
  .stage-row.active {
    background: var(--accent-soft);
    border-color: rgba(59, 130, 246, 0.55);
  }
  .stage-row-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .stage-row-name {
    font-size: 12px;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .stage-row-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .stage-row-tags {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .stage-3w-label {
    font-size: 9.5px;
    font-weight: 700;
    color: #f9a8d4;
    display: inline-flex;
    align-items: center;
    gap: 3px;
  }

  /* Center Canvas */
  .canvas-host {
    flex: 1 1 auto;
    min-width: 0;
    min-height: 0;
    position: relative;
    overflow: hidden;
    background: #06080c;
    user-select: none;
    touch-action: none;
  }
  .panes-grid {
    display: flex;
    width: 100%;
    height: 100%;
    gap: 2px;
    background: #1b2433;
  }
  .pane {
    position: relative;
    flex: 1 1 0;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    background: #06080c;
    cursor: grab;
  }
  .pane.grabbing { cursor: grabbing; }
  .pane.blink-mode { cursor: pointer; }
  .pane.blink-mode.grabbing { cursor: grabbing; }

  .zoom-layer {
    position: absolute;
    top: 0;
    left: 0;
    transform-origin: 0 0;
    will-change: transform;
    pointer-events: none;
  }
  .frame-img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
    user-select: none;
  }

  .slider-clip {
    position: absolute;
    inset: 0;
    overflow: hidden;
    pointer-events: none;
  }
  .slider-handle {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 28px;
    margin-left: -14px;
    cursor: ew-resize;
    z-index: 6;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .slider-line {
    width: 2px;
    height: 100%;
    background: rgba(255, 255, 255, 0.92);
    box-shadow: 0 0 8px rgba(0, 0, 0, 0.85);
    pointer-events: none;
  }
  .slider-knob {
    position: absolute;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: rgba(15, 20, 30, 0.9);
    border: 2px solid #fff;
    color: #fff;
    font-size: 13px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.7);
    pointer-events: none;
  }

  .pane-label {
    position: absolute;
    top: 10px;
    left: 10px;
    z-index: 5;
    padding: 4px 8px;
    border-radius: 5px;
    background: rgba(9, 13, 20, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(6px);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: #f1f5f9;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    pointer-events: none;
  }
  .pane-label.right { left: auto; right: 10px; }
  .label-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
  }
  .label-dot.iter34 { background: #a7f3d0; box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.99); }
  .label-dot.iter33 { background: #6ee7b7; box-shadow: 0 0 0 1px rgba(236, 253, 245, 0.98); }
  .label-dot.iter32 { background: #10b981; box-shadow: 0 0 0 1px rgba(209, 250, 229, 0.96); }
  .label-dot.iter24 { background: #34d399; box-shadow: 0 0 0 1px rgba(236, 253, 245, 0.95); }
  .label-dot.iter23 { background: #2dd4bf; box-shadow: 0 0 0 1px rgba(240, 253, 250, 0.92); }
  .label-dot.iter22 { background: #22d3ee; box-shadow: 0 0 0 1px rgba(236, 254, 255, 0.90); }
  .label-dot.iter21 { background: #38bdf8; box-shadow: 0 0 0 1px rgba(240, 249, 255, 0.88); }
  .label-dot.iter20 { background: #10b981; box-shadow: 0 0 0 1px rgba(236, 253, 245, 0.88); }
  .label-dot.iter19 { background: #34d399; box-shadow: 0 0 0 1px rgba(209, 250, 229, 0.82); }
  .label-dot.iter18 { background: #38bdf8; box-shadow: 0 0 0 1px rgba(224, 242, 254, 0.78); }
  .label-dot.iter17b { background: #818cf8; box-shadow: 0 0 0 1px rgba(224, 231, 255, 0.78); }
  .label-dot.iter17 { background: #facc15; box-shadow: 0 0 0 1px rgba(254, 240, 138, 0.78); }
  .label-dot.iter16 { background: #e879f9; box-shadow: 0 0 0 1px rgba(245, 208, 254, 0.75); }
  .label-dot.iter15 { background: #a3e635; box-shadow: 0 0 0 1px rgba(236, 252, 203, 0.75); }
  .label-dot.iter14 { background: #38bdf8; box-shadow: 0 0 0 1px rgba(186, 230, 253, 0.75); }
  .label-dot.iter13 { background: #fb923c; box-shadow: 0 0 0 1px rgba(254, 215, 170, 0.72); }
  .label-dot.iter12 { background: #14b8a6; box-shadow: 0 0 0 1px rgba(251, 191, 36, 0.65); }
  .label-dot.iter11 { background: #10b981; }
  .label-dot.iter10 { background: #a78bfa; }
  .label-dot.iter9 { background: #22d3ee; }
  .label-dot.iter8 { background: var(--ok); }
  .label-dot.wrcg { background: #cbd5e1; }
  .label-dot.legacy { background: #f472b6; }

  .shot-caption {
    position: absolute;
    left: 10px;
    bottom: 10px;
    z-index: 7;
    max-width: calc(100% - 140px);
    padding: 4px 9px;
    border-radius: 5px;
    background: rgba(9, 13, 20, 0.76);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(6px);
    color: #d6e0ee;
    font-size: 11px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    pointer-events: none;
  }
  .zoom-pill {
    position: absolute;
    right: 10px;
    bottom: 10px;
    z-index: 7;
    padding: 4px 8px;
    border-radius: 5px;
    background: rgba(9, 13, 20, 0.76);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #cbd5e1;
    font-family: ui-monospace, Consolas, monospace;
    font-size: 10.5px;
    pointer-events: none;
  }
  .zoom-pill.hidden { display: none; }

  .toast {
    position: absolute;
    bottom: 18px;
    left: 50%;
    transform: translateX(-50%) translateY(10px);
    z-index: 20;
    padding: 7px 14px;
    border-radius: 8px;
    background: rgba(16, 185, 129, 0.94);
    color: #052e16;
    font-size: 12px;
    font-weight: 700;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s, transform 0.18s;
  }
  .toast.error { background: rgba(244, 63, 94, 0.94); color: #fff; }
  .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

  /* Right Notes Drawer */
  .notes-panel {
    flex: 0 0 310px;
    width: 310px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--panel);
    border-left: 1px solid var(--border);
  }
  .notes-panel.collapsed { display: none; }

  .note-editor {
    flex: 0 0 auto;
    padding: 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .editor-eyebrow {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .save-status { font-weight: 600; text-transform: none; letter-spacing: 0; color: #6ee7b7; }
  .save-status.warn { color: #fcd34d; }

  .editor-shot-id {
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    font-weight: 700;
    color: #fff;
    word-break: break-all;
    line-height: 1.25;
  }
  .editor-shot-sub {
    font-size: 11px;
    color: var(--muted);
    margin-top: -5px;
  }

  .tag-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }
  .tag-btn {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 700;
    padding: 6px 8px;
    border-radius: 6px;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
  }
  .tag-btn:hover { border-color: var(--border-bright); color: var(--text); }
  .tag-btn[data-tag="ok"].active {
    background: var(--ok-soft);
    border-color: var(--ok);
    color: #6ee7b7;
  }
  .tag-btn[data-tag="minor"].active {
    background: var(--minor-soft);
    border-color: var(--minor);
    color: #fcd34d;
  }
  .tag-btn[data-tag="bug"].active {
    background: var(--bug-soft);
    border-color: var(--bug);
    color: #fda4af;
  }

  .note-input {
    width: 100%;
    min-height: 98px;
    resize: vertical;
    padding: 9px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12.5px;
    line-height: 1.45;
    outline: none;
    transition: border-color 0.12s, box-shadow 0.12s;
  }
  .note-input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.22);
  }
  .note-input::placeholder { color: var(--dim); }

  .editor-nav {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }

  .notes-list-wrap {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }
  .notes-list {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    scrollbar-width: thin;
    scrollbar-color: var(--border-bright) transparent;
  }
  .notes-empty {
    padding: 18px 12px;
    text-align: center;
    color: var(--dim);
    font-size: 11.5px;
    line-height: 1.5;
  }
  .note-card {
    border: 1px solid var(--border);
    border-left: 3px solid var(--note-blue);
    border-radius: 6px;
    background: var(--panel-2);
    padding: 8px 9px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
    transition: background 0.1s, border-color 0.1s;
  }
  .note-card:hover { background: var(--panel-3); }
  .note-card.active {
    background: var(--accent-soft);
    border-color: rgba(59, 130, 246, 0.6);
    border-left-color: var(--accent);
  }
  .note-card.tag-ok { border-left-color: var(--ok); }
  .note-card.tag-minor { border-left-color: var(--minor); }
  .note-card.tag-bug { border-left-color: var(--bug); }
  .note-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .note-card-title {
    font-size: 11px;
    font-weight: 700;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
    flex: 1 1 auto;
  }
  .note-card-actions {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    flex: 0 0 auto;
  }
  .tag-chip {
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .tag-chip.ok { background: var(--ok-soft); color: #6ee7b7; }
  .tag-chip.minor { background: var(--minor-soft); color: #fcd34d; }
  .tag-chip.bug { background: var(--bug-soft); color: #fda4af; }
  .note-del {
    border: 0;
    background: transparent;
    color: var(--dim);
    width: 18px;
    height: 18px;
    border-radius: 4px;
    font-size: 14px;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
  }
  .note-del:hover { background: var(--bug-soft); color: #fda4af; }
  .note-card-text {
    font-size: 11px;
    color: var(--muted);
    line-height: 1.38;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    word-break: break-word;
  }

  .notes-footer {
    flex: 0 0 auto;
    padding: 10px 12px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    background: var(--panel);
  }
  .footer-sub {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 6px;
  }

  @media (max-width: 1280px) {
    .topbar { gap: 6px; padding: 0 8px; }
    .btn { padding: 4px 7px; font-size: 11px; }
    .seg-btn { padding: 4px 6px; font-size: 10.5px; }
    .shot-pill { width: 22px; }
    .stage-title { font-size: 12px; }
  }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="top-left">
      <button id="stagesToggleBtn" class="btn active" type="button" title="Toggle Stages sidebar">Stages</button>
      <div class="seg" role="group" aria-label="Capture set">
        <button id="setMainBtn" class="seg-btn active" type="button">Main</button>
        <button id="setBBtn" class="seg-btn" type="button">Set B</button>
      </div>
      <div class="stage-heading">
        <span id="topStageTitle" class="stage-title"></span>
        <span id="topBuildBadge" class="badge b-iter34"></span>
      </div>
    </div>

    <div class="top-center">
      <div class="shot-stepper">
        <button id="topPrevBtn" class="nav-btn" type="button" title="Previous shot (← / A)">&#8249; Prev</button>
        <div id="shotPills" class="shot-pills"></div>
        <button id="topNextBtn" class="nav-btn" type="button" title="Next shot (→ / D)">Next &#8250;</button>
      </div>
    </div>

    <div class="top-right">
      <div class="seg" role="group" aria-label="Compare mode">
        <button class="seg-btn mode-btn active" data-mode="side" type="button" title="Side-by-Side (1)">Side-by-Side</button>
        <button class="seg-btn mode-btn" data-mode="slider" type="button" title="Wipe Slider (2)">Slider</button>
        <button class="seg-btn mode-btn" data-mode="blink" type="button" title="Blink A/B (3, Space to flip)">Blink</button>
        <button id="modeThreeBtn" class="seg-btn mode-btn" data-mode="three" type="button" title="3-Way with Legacy Sando (4)">3-Way</button>
      </div>
      <div class="seg" role="group" aria-label="Zoom">
        <button id="zoomFitBtn" class="seg-btn active" type="button" title="Fit to screen (R / Z)">Fit</button>
        <button id="zoom100Btn" class="seg-btn" type="button" title="Native 1:1 pixels (Z)">1:1</button>
      </div>
      <button id="notesToggleBtn" class="btn active" type="button" title="Toggle Notes panel (C to type)">Notes <span id="notesCountBadge" class="count-pill">0</span></button>
    </div>
  </header>

  <main class="workspace">
    <aside id="stagesSidebar" class="sidebar">
      <div class="pane-header">
        <span>Stages</span>
        <span id="stagesCountLabel">0</span>
      </div>
      <div id="stageList" class="stage-list"></div>
    </aside>

    <section id="canvasHost" class="canvas-host" aria-label="Comparison canvas">
      <div id="panesGrid" class="panes-grid"></div>
      <div id="shotCaption" class="shot-caption"></div>
      <div id="zoomPill" class="zoom-pill hidden"></div>
      <div id="toast" class="toast" role="status" aria-live="polite"></div>
    </section>

    <aside id="notesPanel" class="notes-panel">
      <section class="note-editor">
        <div class="editor-eyebrow">
          <span>Current Shot Note</span>
          <span id="saveStatus" class="save-status">Saved</span>
        </div>
        <div id="editorShotId" class="editor-shot-id"></div>
        <div id="editorShotSub" class="editor-shot-sub"></div>
        <div class="tag-row">
          <button class="tag-btn" data-tag="ok" type="button">OK</button>
          <button class="tag-btn" data-tag="minor" type="button">Minor</button>
          <button class="tag-btn" data-tag="bug" type="button">Bug</button>
        </div>
        <textarea id="noteInput" class="note-input" rows="5" placeholder="Type note for this shot… (Ctrl+Enter saves &amp; goes to next shot)"></textarea>
        <div class="editor-nav">
          <button id="panelPrevBtn" class="btn" type="button">&#8249; Prev Shot</button>
          <button id="panelNextBtn" class="btn" type="button">Next Shot &#8250;</button>
        </div>
      </section>

      <section class="notes-list-wrap">
        <div class="pane-header">
          <span>All Saved Notes</span>
          <span id="allNotesCount" class="count-pill">0</span>
        </div>
        <div id="notesList" class="notes-list"></div>
      </section>

      <footer class="notes-footer">
        <button id="copyJsonBtn" class="btn btn-primary" type="button">Copy JSON</button>
        <div class="footer-sub">
          <button id="downloadJsonBtn" class="btn" type="button">Download JSON</button>
          <button id="clearNotesBtn" class="btn btn-ghost-danger" type="button">Clear</button>
        </div>
      </footer>
    </aside>
  </main>
</div>

<script>
const DATA = __VIEWER_DATA_JSON__;

(() => {
  "use strict";

  const STORAGE_KEY = "stage_studio_compare_comments_v1";
  const LOGICAL_W = DATA.logical_width || 2560;
  const LOGICAL_H = DATA.logical_height || 1440;
  const VALID_TAGS = new Set(["ok", "minor", "bug"]);
  const TAG_LABELS = { ok: "OK", minor: "Minor", bug: "Bug" };

  const state = {
    setId: "set_a",
    stageSlug: "",
    shotIndex: 0,
    mode: "side",      // "side" | "slider" | "blink" | "three"
    blinkSide: "acr",  // "acr" | "wrcg"
    sliderPct: 50,
    stagesOpen: window.innerWidth >= 1120,
    notesOpen: window.innerWidth >= 900,
  };

  // Single source of truth for the active note target. Updated ONLY inside goTo().
  let currentNoteKey = "";
  let commentsMap = {};
  let toastTimer = null;

  // Normalized image-space camera state so resizing / mode switches preserve focal point.
  const view = {
    isFit: true,
    scale: 1,
    cx: LOGICAL_W / 2,
    cy: LOGICAL_H / 2,
  };

  let renderedMode = "";
  let activeDrag = null;
  let canvasRefs = { panes: [], layers: [], imgs: {}, sliderClip: null, sliderHandle: null, blinkLabel: null };

  const els = {
    stagesToggleBtn: document.getElementById("stagesToggleBtn"),
    setMainBtn: document.getElementById("setMainBtn"),
    setBBtn: document.getElementById("setBBtn"),
    topStageTitle: document.getElementById("topStageTitle"),
    topBuildBadge: document.getElementById("topBuildBadge"),
    topPrevBtn: document.getElementById("topPrevBtn"),
    topNextBtn: document.getElementById("topNextBtn"),
    shotPills: document.getElementById("shotPills"),
    modeBtns: Array.from(document.querySelectorAll(".mode-btn[data-mode]")),
    modeThreeBtn: document.getElementById("modeThreeBtn"),
    zoomFitBtn: document.getElementById("zoomFitBtn"),
    zoom100Btn: document.getElementById("zoom100Btn"),
    notesToggleBtn: document.getElementById("notesToggleBtn"),
    notesCountBadge: document.getElementById("notesCountBadge"),
    stagesSidebar: document.getElementById("stagesSidebar"),
    stagesCountLabel: document.getElementById("stagesCountLabel"),
    stageList: document.getElementById("stageList"),
    canvasHost: document.getElementById("canvasHost"),
    panesGrid: document.getElementById("panesGrid"),
    shotCaption: document.getElementById("shotCaption"),
    zoomPill: document.getElementById("zoomPill"),
    toast: document.getElementById("toast"),
    notesPanel: document.getElementById("notesPanel"),
    saveStatus: document.getElementById("saveStatus"),
    editorShotId: document.getElementById("editorShotId"),
    editorShotSub: document.getElementById("editorShotSub"),
    tagBtns: Array.from(document.querySelectorAll(".tag-btn[data-tag]")),
    noteInput: document.getElementById("noteInput"),
    panelPrevBtn: document.getElementById("panelPrevBtn"),
    panelNextBtn: document.getElementById("panelNextBtn"),
    allNotesCount: document.getElementById("allNotesCount"),
    notesList: document.getElementById("notesList"),
    copyJsonBtn: document.getElementById("copyJsonBtn"),
    downloadJsonBtn: document.getElementById("downloadJsonBtn"),
    clearNotesBtn: document.getElementById("clearNotesBtn"),
  };

  // ── Helpers ────────────────────────────────────────────────────────────
  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function makeNoteKey(setId, slug, shotId) {
    return `${setId}/${slug}/${shotId}`;
  }

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function normalizeTag(raw) {
    if (raw === "good") return "ok";
    return VALID_TAGS.has(raw) ? raw : "none";
  }

  function hasNote(entry) {
    return Boolean(entry && (entry.tag !== "none" || (entry.comment || "").trim().length > 0));
  }

  function stagesInSet(setId) {
    return DATA.stages.filter((s) => s.set_id === setId);
  }

  function findStage(setId, slug) {
    return DATA.stages.find((s) => s.set_id === setId && s.slug === slug) || null;
  }

  function currentStage() {
    return findStage(state.setId, state.stageSlug) || stagesInSet(state.setId)[0] || DATA.stages[0];
  }

  function currentShot() {
    const st = currentStage();
    return st.shots[Math.max(0, Math.min(st.shots.length - 1, state.shotIndex))];
  }

  function rawShotName(shotId) {
    const parts = shotId.split("_");
    const body = parts.length > 2 && /^\d+$/.test(parts[1]) ? parts.slice(2) : parts;
    return body.join(" ");
  }

  function blurActiveInput() {
    const ae = document.activeElement;
    if (ae && (ae.tagName === "TEXTAREA" || ae.tagName === "INPUT" || ae.tagName === "SELECT")) {
      ae.blur();
    }
  }

  function showToast(msg, isError = false) {
    clearTimeout(toastTimer);
    els.toast.textContent = msg;
    els.toast.classList.toggle("error", isError);
    els.toast.classList.add("show");
    toastTimer = setTimeout(() => els.toast.classList.remove("show"), 2000);
  }

  // ── Persistence & Notes ────────────────────────────────────────────────
  function setStorageStatus(ok) {
    els.saveStatus.textContent = ok ? "Saved" : "Mem only";
    els.saveStatus.classList.toggle("warn", !ok);
    els.saveStatus.title = ok
      ? "Saved automatically to localStorage"
      : "localStorage blocked; use Copy JSON / Download JSON to save";
  }

  function loadComments() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const clean = {};
        for (const [k, v] of Object.entries(parsed)) {
          if (!v || typeof v !== "object") continue;
          const entry = {
            tag: normalizeTag(v.tag),
            comment: typeof v.comment === "string" ? v.comment : "",
            updated_at: typeof v.updated_at === "string" ? v.updated_at : "",
          };
          if (hasNote(entry)) clean[k] = entry;
        }
        commentsMap = clean;
      }
      setStorageStatus(true);
    } catch (_) {
      setStorageStatus(false);
    }
  }

  function persistComments() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(commentsMap));
      setStorageStatus(true);
    } catch (_) {
      setStorageStatus(false);
    }
  }

  function saveNoteForKey(key, patch) {
    const prev = commentsMap[key] || { tag: "none", comment: "" };
    const next = {
      tag: patch.tag !== undefined ? normalizeTag(patch.tag) : prev.tag,
      comment: patch.comment !== undefined ? String(patch.comment) : prev.comment,
      updated_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
    };
    if (hasNote(next)) {
      commentsMap[key] = next;
    } else {
      delete commentsMap[key];
    }
    persistComments();
    refreshNoteChrome();
  }

  function deleteNoteByKey(key) {
    if (!commentsMap[key]) return;
    delete commentsMap[key];
    persistComments();
    if (key === currentNoteKey) {
      els.noteInput.value = "";
      updateTagButtons("none");
    }
    refreshNoteChrome();
  }

  function allSavedNotes() {
    const items = [];
    for (const st of DATA.stages) {
      for (let i = 0; i < st.shots.length; i++) {
        const sh = st.shots[i];
        const key = makeNoteKey(st.set_id, st.slug, sh.id);
        const entry = commentsMap[key];
        if (hasNote(entry)) {
          items.push({ key, stage: st, shot: sh, shotIndex: i, entry });
        }
      }
    }
    return items;
  }

  function stageNoteSummary(st) {
    let count = 0;
    let severity = "";
    const rank = { "": 0, note: 1, ok: 2, minor: 3, bug: 4 };
    for (const sh of st.shots) {
      const entry = commentsMap[makeNoteKey(st.set_id, st.slug, sh.id)];
      if (!hasNote(entry)) continue;
      count += 1;
      const s = entry.tag !== "none" ? entry.tag : "note";
      if (rank[s] > rank[severity]) severity = s;
    }
    return { count, severity };
  }

  function buildExportPayload() {
    const items = allSavedNotes();
    return {
      exported_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      total_comments: items.length,
      comments: items.map(({ stage, shot, entry }) => ({
        set: stage.set_id,
        stage: stage.slug,
        stage_label: stage.title,
        build: stage.build_label,
        shot_id: shot.id,
        tag: entry.tag,
        comment: (entry.comment || "").trim(),
        acr_image: shot.acr,
        wrcg_image: shot.wrcg,
      })),
    };
  }

  function fallbackCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  }

  async function copyNotesJson() {
    blurActiveInput();
    const payload = buildExportPayload();
    const jsonText = JSON.stringify(payload, null, 2);
    let ok = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(jsonText);
        ok = true;
      } catch (_) {
        ok = fallbackCopyText(jsonText);
      }
    } else {
      ok = fallbackCopyText(jsonText);
    }
    const n = payload.total_comments;
    if (ok) {
      showToast(`Copied ${n} note${n === 1 ? "" : "s"}!`);
    } else {
      showToast("Copy failed — use Download JSON", true);
    }
  }

  function downloadNotesJson() {
    blurActiveInput();
    const payload = buildExportPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `stage_compare_notes_${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    const n = payload.total_comments;
    showToast(`Downloaded ${n} note${n === 1 ? "" : "s"}`);
  }

  // ── Hash State ─────────────────────────────────────────────────────────
  function saveHashState() {
    try {
      const h = `#${encodeURIComponent(state.setId)}/${encodeURIComponent(state.stageSlug)}/${state.shotIndex + 1}`;
      if (window.location.hash !== h) {
        window.history.replaceState(null, "", h);
      }
    } catch (_) {}
  }

  function readInitialHash() {
    const raw = (window.location.hash || "").replace(/^#/, "");
    const parts = raw.split("/").map((p) => {
      try { return decodeURIComponent(p); } catch (_) { return p; }
    });
    if (parts.length >= 2) {
      const st = findStage(parts[0], parts[1]);
      if (st) {
        const n = parseInt(parts[2] || "1", 10);
        const idx = Number.isFinite(n) ? Math.max(0, Math.min(st.shots.length - 1, n - 1)) : 0;
        return { setId: st.set_id, slug: st.slug, shotIndex: idx };
      }
    }
    const first = stagesInSet("set_a")[0] || DATA.stages[0];
    return { setId: first.set_id, slug: first.slug, shotIndex: 0 };
  }

  // ── Core Navigation (Single Source of Truth) ───────────────────────────
  function goTo(setId, stageSlug, shotIndex) {
    blurActiveInput();

    const list = stagesInSet(setId);
    const stage = findStage(setId, stageSlug) || list[0] || DATA.stages[0];
    const idx = Math.max(0, Math.min(stage.shots.length - 1, shotIndex));
    const shot = stage.shots[idx];

    state.setId = stage.set_id;
    state.stageSlug = stage.slug;
    state.shotIndex = idx;
    if (state.mode === "three" && !stage.has_legacy) {
      state.mode = "side";
    }

    // Update key FIRST, then unconditionally sync textarea + tags to this shot.
    currentNoteKey = makeNoteKey(stage.set_id, stage.slug, shot.id);
    const entry = commentsMap[currentNoteKey] || { tag: "none", comment: "" };
    els.noteInput.value = entry.comment || "";
    updateTagButtons(entry.tag);

    renderAll();
    preloadNeighbors();
    saveHashState();
  }

  function adjacentShotTarget(delta) {
    const list = stagesInSet(state.setId);
    const stIdx = list.findIndex((s) => s.slug === state.stageSlug);
    if (stIdx < 0) return null;
    const st = list[stIdx];
    const nextIdx = state.shotIndex + delta;
    if (nextIdx >= 0 && nextIdx < st.shots.length) {
      return { setId: st.set_id, slug: st.slug, shotIndex: nextIdx };
    }
    const nextStIdx = (stIdx + (delta > 0 ? 1 : -1) + list.length) % list.length;
    const nextSt = list[nextStIdx];
    return {
      setId: nextSt.set_id,
      slug: nextSt.slug,
      shotIndex: delta > 0 ? 0 : nextSt.shots.length - 1,
    };
  }

  function nextShot() {
    const t = adjacentShotTarget(1);
    if (t) goTo(t.setId, t.slug, t.shotIndex);
  }

  function prevShot() {
    const t = adjacentShotTarget(-1);
    if (t) goTo(t.setId, t.slug, t.shotIndex);
  }

  function stepStage(delta) {
    const list = stagesInSet(state.setId);
    const stIdx = list.findIndex((s) => s.slug === state.stageSlug);
    if (stIdx < 0) return;
    const nextSt = list[(stIdx + delta + list.length) % list.length];
    goTo(nextSt.set_id, nextSt.slug, 0);
  }

  function preloadNeighbors() {
    for (const d of [-1, 1]) {
      const t = adjacentShotTarget(d);
      if (!t) continue;
      const st = findStage(t.setId, t.slug);
      const sh = st && st.shots[t.shotIndex];
      if (!sh) continue;
      for (const src of [sh.acr, sh.wrcg, sh.legacy]) {
        if (!src) continue;
        const img = new Image();
        img.src = src;
      }
    }
  }

  // ── Rendering ──────────────────────────────────────────────────────────
  function updateTagButtons(activeTag) {
    for (const btn of els.tagBtns) {
      btn.classList.toggle("active", btn.dataset.tag === activeTag);
    }
  }

  function renderPanelVisibility() {
    els.stagesSidebar.classList.toggle("collapsed", !state.stagesOpen);
    els.stagesToggleBtn.classList.toggle("active", state.stagesOpen);
    els.notesPanel.classList.toggle("collapsed", !state.notesOpen);
    els.notesToggleBtn.classList.toggle("active", state.notesOpen);
  }

  function buildBadgeClass(key) {
    if (key === "iter34") return "b-iter34";
    if (key === "iter33") return "b-iter33";
    if (key === "iter32") return "b-iter32";
    if (key === "iter24") return "b-iter24";
    if (key === "iter23") return "b-iter23";
    if (key === "iter22") return "b-iter22";
    if (key === "iter21") return "b-iter21";
    if (key === "iter20") return "b-iter20";
    if (key === "iter19") return "b-iter19";
    if (key === "iter18") return "b-iter18";
    if (key === "iter17b") return "b-iter17b";
    if (key === "iter17") return "b-iter17";
    if (key === "iter16") return "b-iter16";
    if (key === "iter15") return "b-iter15";
    if (key === "iter14") return "b-iter14";
    if (key === "iter13") return "b-iter13";
    if (key === "iter12") return "b-iter12";
    if (key === "iter11") return "b-iter11";
    if (key === "iter10") return "b-iter10";
    if (key === "iter9") return "b-iter9";
    if (key === "iter8") return "b-iter8";
    return "b-muted";
  }

  function buildDotClass(key) {
    if (key === "iter34") return "iter34";
    if (key === "iter33") return "iter33";
    if (key === "iter32") return "iter32";
    if (key === "iter24") return "iter24";
    if (key === "iter23") return "iter23";
    if (key === "iter22") return "iter22";
    if (key === "iter21") return "iter21";
    if (key === "iter20") return "iter20";
    if (key === "iter19") return "iter19";
    if (key === "iter18") return "iter18";
    if (key === "iter17b") return "iter17b";
    if (key === "iter17") return "iter17";
    if (key === "iter16") return "iter16";
    if (key === "iter15") return "iter15";
    if (key === "iter14") return "iter14";
    if (key === "iter13") return "iter13";
    if (key === "iter12") return "iter12";
    if (key === "iter11") return "iter11";
    if (key === "iter10") return "iter10";
    if (key === "iter9") return "iter9";
    if (key === "iter8") return "iter8";
    return "";
  }

  function renderTopBar() {
    const st = currentStage();
    els.setMainBtn.classList.toggle("active", state.setId === "set_a");
    els.setBBtn.classList.toggle("active", state.setId === "set_b");
    els.topStageTitle.textContent = st.title;
    els.topBuildBadge.textContent = st.build_label;
    els.topBuildBadge.className = `badge ${buildBadgeClass(st.build_key)}`;

    els.modeThreeBtn.disabled = !st.has_legacy;
    els.modeThreeBtn.title = st.has_legacy
      ? "3-Way with Legacy Sando (4)"
      : "No Legacy Sando capture for this stage";
    for (const btn of els.modeBtns) {
      btn.classList.toggle("active", btn.dataset.mode === state.mode);
    }
  }

  function renderStageList() {
    const list = stagesInSet(state.setId);
    els.stagesCountLabel.textContent = String(list.length);
    els.stageList.innerHTML = list
      .map((st) => {
        const active = st.slug === state.stageSlug;
        const summary = stageNoteSummary(st);
        const badgeCls = buildBadgeClass(st.build_key);
        const countHtml = summary.count > 0
          ? `<span class="count-pill ${summary.severity === "bug" ? "has-bug" : summary.severity === "minor" ? "has-minor" : summary.severity === "ok" ? "has-ok" : "has-notes"}">${summary.count}</span>`
          : "";
        const legacyHtml = st.has_legacy
          ? `<span class="stage-3w-label" title="Has Legacy Sando 3-Way"><span class="b-3w"></span>3W</span>`
          : "";
        return `
          <button type="button" class="stage-row${active ? " active" : ""}" data-slug="${escapeHtml(st.slug)}">
            <div class="stage-row-top">
              <span class="stage-row-name" title="${escapeHtml(st.title)}">${escapeHtml(st.title)}</span>
              ${countHtml}
            </div>
            <div class="stage-row-meta">
              <span class="badge ${badgeCls}">${escapeHtml(st.build_label)}</span>
              <span class="stage-row-tags">${legacyHtml}</span>
            </div>
          </button>`;
      })
      .join("");
    const activeRow = els.stageList.querySelector(".stage-row.active");
    if (activeRow) activeRow.scrollIntoView({ block: "nearest" });
  }

  function renderShotPills() {
    const st = currentStage();
    els.shotPills.innerHTML = st.shots
      .map((sh, i) => {
        const entry = commentsMap[makeNoteKey(st.set_id, st.slug, sh.id)];
        let dotHtml = "";
        if (hasNote(entry)) {
          const dotCls = entry.tag === "bug" ? "dot-bug"
            : entry.tag === "minor" ? "dot-minor"
            : entry.tag === "ok" ? "dot-ok"
            : "dot-note";
          dotHtml = `<span class="shot-dot ${dotCls}"></span>`;
        }
        return `<button type="button" class="shot-pill${i === state.shotIndex ? " active" : ""}" data-shot-index="${i}" title="${escapeHtml(sh.id)}">${i + 1}${dotHtml}</button>`;
      })
      .join("");
  }

  function renderEditorHeader() {
    const st = currentStage();
    const sh = currentShot();
    els.editorShotId.textContent = sh.id;
    els.editorShotSub.textContent = `${st.title} · ${pad2(state.shotIndex + 1)}/${pad2(st.shots.length)} · ${st.build_label}`;
  }

  function renderNotesList() {
    const items = allSavedNotes();
    const total = items.length;
    els.notesCountBadge.textContent = String(total);
    els.notesCountBadge.classList.toggle("has-notes", total > 0);
    els.allNotesCount.textContent = String(total);
    els.allNotesCount.classList.toggle("has-notes", total > 0);
    els.clearNotesBtn.disabled = total === 0;

    if (total === 0) {
      els.notesList.innerHTML = `<div class="notes-empty">No notes yet.<br>Pick OK / Minor / Bug or type above.</div>`;
      return;
    }
    els.notesList.innerHTML = items
      .map(({ key, stage, shot, shotIndex, entry }) => {
        const isCurrent = key === currentNoteKey;
        const tagCls = entry.tag !== "none" ? `tag-${entry.tag}` : "";
        const chipHtml = entry.tag !== "none"
          ? `<span class="tag-chip ${entry.tag}">${TAG_LABELS[entry.tag]}</span>`
          : "";
        const preview = (entry.comment || "").trim();
        const textHtml = preview ? `<div class="note-card-text">${escapeHtml(preview)}</div>` : "";
        const setPrefix = stage.set_id === "set_b" ? "[B] " : "";
        return `
          <div class="note-card ${tagCls}${isCurrent ? " active" : ""}" data-key="${escapeHtml(key)}" data-set="${escapeHtml(stage.set_id)}" data-slug="${escapeHtml(stage.slug)}" data-shot-index="${shotIndex}">
            <div class="note-card-top">
              <span class="note-card-title" title="${escapeHtml(stage.title + ' · ' + shot.id)}">${escapeHtml(setPrefix + stage.country)} · ${escapeHtml(shot.id)}</span>
              <span class="note-card-actions">
                ${chipHtml}
                <button type="button" class="note-del" data-del-key="${escapeHtml(key)}" title="Delete note">&times;</button>
              </span>
            </div>
            ${textHtml}
          </div>`;
      })
      .join("");
  }

  function refreshNoteChrome() {
    renderShotPills();
    renderStageList();
    renderNotesList();
  }

  function renderCaption() {
    const st = currentStage();
    const sh = currentShot();
    const route = sh.route_s_m != null ? ` · s=${Math.round(sh.route_s_m)}m` : "";
    const note = st.note ? ` · ${st.note}` : "";
    els.shotCaption.textContent = `${pad2(state.shotIndex + 1)}/${pad2(st.shots.length)} · ${rawShotName(sh.id)}${route}${note}`;
    els.shotCaption.title = sh.description || sh.id;
  }

  function makeLayerHtml(role) {
    return `<div class="zoom-layer" data-layer="${role}" style="width:${LOGICAL_W}px;height:${LOGICAL_H}px;"><img class="frame-img" data-img="${role}" draggable="false" alt=""></div>`;
  }

  function buildCanvasDOM() {
    if (renderedMode === state.mode) return;
    renderedMode = state.mode;

    if (state.mode === "side") {
      els.panesGrid.innerHTML = `
        <div class="pane" data-pane="acr">
          ${makeLayerHtml("acr")}
          <span class="pane-label"><span class="label-dot" data-dot="acr"></span><span data-label="acr"></span></span>
        </div>
        <div class="pane" data-pane="wrcg">
          ${makeLayerHtml("wrcg")}
          <span class="pane-label"><span class="label-dot wrcg"></span>WRCG Original</span>
        </div>`;
    } else if (state.mode === "three") {
      els.panesGrid.innerHTML = `
        <div class="pane" data-pane="legacy">
          ${makeLayerHtml("legacy")}
          <span class="pane-label"><span class="label-dot legacy"></span>Legacy Sando</span>
        </div>
        <div class="pane" data-pane="acr">
          ${makeLayerHtml("acr")}
          <span class="pane-label"><span class="label-dot" data-dot="acr"></span><span data-label="acr"></span></span>
        </div>
        <div class="pane" data-pane="wrcg">
          ${makeLayerHtml("wrcg")}
          <span class="pane-label"><span class="label-dot wrcg"></span>WRCG Original</span>
        </div>`;
    } else if (state.mode === "slider") {
      els.panesGrid.innerHTML = `
        <div class="pane" data-pane="slider">
          ${makeLayerHtml("wrcg")}
          <div class="slider-clip" data-role="slider-clip">${makeLayerHtml("acr")}</div>
          <div class="slider-handle" data-role="slider-handle" title="Drag to compare">
            <div class="slider-line"></div>
            <div class="slider-knob">&#8596;</div>
          </div>
          <span class="pane-label"><span class="label-dot" data-dot="acr"></span><span data-label="acr"></span></span>
          <span class="pane-label right"><span class="label-dot wrcg"></span>WRCG Original</span>
        </div>`;
    } else {
      els.panesGrid.innerHTML = `
        <div class="pane blink-mode" data-pane="blink">
          ${makeLayerHtml("wrcg")}
          ${makeLayerHtml("acr")}
          <span class="pane-label"><span class="label-dot" data-dot="blink"></span><span data-label="blink"></span></span>
        </div>`;
    }

    canvasRefs = {
      panes: Array.from(els.panesGrid.querySelectorAll(".pane")),
      layers: Array.from(els.panesGrid.querySelectorAll(".zoom-layer")),
      imgs: {
        acr: els.panesGrid.querySelector('[data-img="acr"]'),
        wrcg: els.panesGrid.querySelector('[data-img="wrcg"]'),
        legacy: els.panesGrid.querySelector('[data-img="legacy"]'),
      },
      acrLabel: els.panesGrid.querySelector('[data-label="acr"]'),
      acrDot: els.panesGrid.querySelector('[data-dot="acr"]'),
      blinkLabel: els.panesGrid.querySelector('[data-label="blink"]'),
      blinkDot: els.panesGrid.querySelector('[data-dot="blink"]'),
      sliderClip: els.panesGrid.querySelector('[data-role="slider-clip"]'),
      sliderHandle: els.panesGrid.querySelector('[data-role="slider-handle"]'),
    };
    updateSliderPosition();
  }

  function updateBlinkVisuals() {
    if (state.mode !== "blink") return;
    const st = currentStage();
    const showAcr = state.blinkSide === "acr";
    if (canvasRefs.imgs.acr) canvasRefs.imgs.acr.parentElement.style.opacity = showAcr ? "1" : "0";
    if (canvasRefs.imgs.wrcg) canvasRefs.imgs.wrcg.parentElement.style.opacity = showAcr ? "0" : "1";
    if (canvasRefs.blinkLabel) {
      canvasRefs.blinkLabel.textContent = showAcr
        ? `ACR · ${st.build_label}  (Space / click)`
        : "WRCG Original  (Space / click)";
    }
    if (canvasRefs.blinkDot) {
      canvasRefs.blinkDot.className = `label-dot ${showAcr ? buildDotClass(st.build_key) : "wrcg"}`;
    }
  }

  function updateSliderPosition() {
    if (state.mode !== "slider") return;
    const pct = Math.max(0, Math.min(100, state.sliderPct));
    state.sliderPct = pct;
    if (canvasRefs.sliderClip) {
      canvasRefs.sliderClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    }
    if (canvasRefs.sliderHandle) {
      canvasRefs.sliderHandle.style.left = `${pct}%`;
    }
  }

  function renderCanvas() {
    buildCanvasDOM();
    const st = currentStage();
    const sh = currentShot();
    if (canvasRefs.imgs.acr) canvasRefs.imgs.acr.src = sh.acr;
    if (canvasRefs.imgs.wrcg) canvasRefs.imgs.wrcg.src = sh.wrcg;
    if (canvasRefs.imgs.legacy && sh.legacy) canvasRefs.imgs.legacy.src = sh.legacy;
    if (canvasRefs.acrLabel) canvasRefs.acrLabel.textContent = `ACR · ${st.build_label}`;
    const acrDot = buildDotClass(st.build_key);
    if (canvasRefs.acrDot) canvasRefs.acrDot.className = `label-dot${acrDot ? " " + acrDot : ""}`;
    updateBlinkVisuals();
    updateSliderPosition();
    applyTransform();
  }

  function renderAll() {
    renderPanelVisibility();
    renderTopBar();
    renderStageList();
    renderShotPills();
    renderEditorHeader();
    renderNotesList();
    renderCaption();
    renderCanvas();
  }

  // ── Zoom & Pan (Synced Image-Space Camera) ─────────────────────────────
  function referencePaneSize() {
    const pane = canvasRefs.panes[0];
    if (!pane) return { w: 800, h: 600 };
    return { w: Math.max(1, pane.clientWidth), h: Math.max(1, pane.clientHeight) };
  }

  function fitScaleForPane(w, h) {
    return Math.min(w / LOGICAL_W, h / LOGICAL_H);
  }

  function applyTransform() {
    const ref = referencePaneSize();
    const fit = fitScaleForPane(ref.w, ref.h);
    if (view.isFit) {
      view.scale = fit;
      view.cx = LOGICAL_W / 2;
      view.cy = LOGICAL_H / 2;
    } else {
      view.scale = Math.max(fit * 0.5, Math.min(8, view.scale));
      view.cx = Math.max(0, Math.min(LOGICAL_W, view.cx));
      view.cy = Math.max(0, Math.min(LOGICAL_H, view.cy));
    }

    for (const layer of canvasRefs.layers) {
      const hostPane = layer.closest(".pane");
      if (!hostPane) continue;
      const pw = Math.max(1, hostPane.clientWidth);
      const ph = Math.max(1, hostPane.clientHeight);
      const tx = pw / 2 - view.cx * view.scale;
      const ty = ph / 2 - view.cy * view.scale;
      layer.style.transform = `translate(${tx}px, ${ty}px) scale(${view.scale})`;
    }

    const isNear100 = !view.isFit && Math.abs(view.scale - 1) < 0.015;
    els.zoomFitBtn.classList.toggle("active", view.isFit);
    els.zoom100Btn.classList.toggle("active", isNear100);
    const pct = Math.round(view.scale * 100);
    if (view.isFit) {
      els.zoomPill.classList.add("hidden");
    } else {
      els.zoomPill.textContent = `${pct}% · dblclick Fit`;
      els.zoomPill.classList.remove("hidden");
    }
  }

  function setFit() {
    view.isFit = true;
    applyTransform();
  }

  function setNative100(anchorPane = null, mx = null, my = null) {
    if (anchorPane && mx != null && my != null) {
      zoomToScaleAt(anchorPane, mx, my, 1);
      return;
    }
    view.isFit = false;
    view.scale = 1;
    applyTransform();
  }

  function toggleFit100(anchorPane = null, mx = null, my = null) {
    if (view.isFit) setNative100(anchorPane, mx, my);
    else setFit();
  }

  function zoomToScaleAt(pane, mx, my, targetScale) {
    const pw = Math.max(1, pane.clientWidth);
    const ph = Math.max(1, pane.clientHeight);
    const fit = fitScaleForPane(pw, ph);
    const oldScale = view.isFit ? fit : view.scale;
    const nextScale = Math.max(fit * 0.5, Math.min(8, targetScale));
    const imgX = (mx - (pw / 2 - view.cx * oldScale)) / oldScale;
    const imgY = (my - (ph / 2 - view.cy * oldScale)) / oldScale;

    if (nextScale <= fit * 1.01 && targetScale < oldScale) {
      setFit();
      return;
    }
    view.isFit = false;
    view.scale = nextScale;
    view.cx = imgX - (mx - pw / 2) / nextScale;
    view.cy = imgY - (my - ph / 2) / nextScale;
    applyTransform();
  }

  // ── Pointer & Wheel Events (CRITICAL FOCUS RULE) ───────────────────────
  els.canvasHost.addEventListener(
    "pointerdown",
    (e) => {
      // Blur textarea FIRST before any preventDefault() so clicking images never traps focus!
      blurActiveInput();

      const handle = e.target.closest('[data-role="slider-handle"]');
      if (handle && state.mode === "slider" && e.button === 0) {
        e.preventDefault();
        const pane = handle.closest(".pane");
        if (!pane) return;
        const rect = pane.getBoundingClientRect();
        activeDrag = { kind: "slider", rect };
        return;
      }

      const pane = e.target.closest(".pane");
      if (!pane || e.button !== 0) return;
      e.preventDefault();
      activeDrag = {
        kind: "pan",
        pane,
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastY: e.clientY,
        moved: false,
      };
      pane.classList.add("grabbing");
    },
    true
  );

  window.addEventListener("pointermove", (e) => {
    if (!activeDrag) return;
    if (activeDrag.kind === "slider") {
      const pct = ((e.clientX - activeDrag.rect.left) / Math.max(1, activeDrag.rect.width)) * 100;
      state.sliderPct = pct;
      updateSliderPosition();
      return;
    }
    const dx = e.clientX - activeDrag.lastX;
    const dy = e.clientY - activeDrag.lastY;
    activeDrag.lastX = e.clientX;
    activeDrag.lastY = e.clientY;
    if (Math.hypot(e.clientX - activeDrag.startX, e.clientY - activeDrag.startY) >= 5) {
      activeDrag.moved = true;
    }
    if (!activeDrag.moved || view.isFit) return;
    view.cx -= dx / view.scale;
    view.cy -= dy / view.scale;
    applyTransform();
  });

  function finishDrag() {
    if (!activeDrag) return;
    if (activeDrag.kind === "pan") {
      activeDrag.pane.classList.remove("grabbing");
      if (!activeDrag.moved && state.mode === "blink") {
        state.blinkSide = state.blinkSide === "acr" ? "wrcg" : "acr";
        updateBlinkVisuals();
      }
    }
    activeDrag = null;
  }

  window.addEventListener("pointerup", finishDrag);
  window.addEventListener("pointercancel", finishDrag);

  els.canvasHost.addEventListener(
    "wheel",
    (e) => {
      const pane = e.target.closest(".pane");
      if (!pane) return;
      e.preventDefault();
      blurActiveInput();
      const rect = pane.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const ref = referencePaneSize();
      const curScale = view.isFit ? fitScaleForPane(ref.w, ref.h) : view.scale;
      const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      zoomToScaleAt(pane, mx, my, curScale * factor);
    },
    { passive: false }
  );

  els.canvasHost.addEventListener("dblclick", (e) => {
    const pane = e.target.closest(".pane");
    if (!pane || e.target.closest('[data-role="slider-handle"]')) return;
    blurActiveInput();
    const rect = pane.getBoundingClientRect();
    toggleFit100(pane, e.clientX - rect.left, e.clientY - rect.top);
  });

  // ── UI Control Bindings ────────────────────────────────────────────────
  els.stagesToggleBtn.addEventListener("click", () => {
    blurActiveInput();
    state.stagesOpen = !state.stagesOpen;
    renderPanelVisibility();
    applyTransform();
  });

  els.notesToggleBtn.addEventListener("click", () => {
    blurActiveInput();
    state.notesOpen = !state.notesOpen;
    renderPanelVisibility();
    applyTransform();
  });

  els.setMainBtn.addEventListener("click", () => {
    if (state.setId === "set_a") { blurActiveInput(); return; }
    const first = stagesInSet("set_a")[0];
    if (first) goTo(first.set_id, first.slug, 0);
  });

  els.setBBtn.addEventListener("click", () => {
    if (state.setId === "set_b") { blurActiveInput(); return; }
    const first = stagesInSet("set_b")[0];
    if (first) goTo(first.set_id, first.slug, 0);
  });

  els.stageList.addEventListener("click", (e) => {
    const row = e.target.closest(".stage-row[data-slug]");
    if (!row) return;
    goTo(state.setId, row.dataset.slug, 0);
  });

  els.shotPills.addEventListener("click", (e) => {
    const pill = e.target.closest(".shot-pill[data-shot-index]");
    if (!pill) return;
    goTo(state.setId, state.stageSlug, Number(pill.dataset.shotIndex));
  });

  els.topPrevBtn.addEventListener("click", prevShot);
  els.topNextBtn.addEventListener("click", nextShot);
  els.panelPrevBtn.addEventListener("click", prevShot);
  els.panelNextBtn.addEventListener("click", nextShot);

  for (const btn of els.modeBtns) {
    btn.addEventListener("click", () => {
      blurActiveInput();
      const m = btn.dataset.mode;
      if (m === "three" && !currentStage().has_legacy) return;
      state.mode = m;
      renderTopBar();
      renderCanvas();
    });
  }

  els.zoomFitBtn.addEventListener("click", () => { blurActiveInput(); setFit(); });
  els.zoom100Btn.addEventListener("click", () => { blurActiveInput(); setNative100(); });

  for (const btn of els.tagBtns) {
    btn.addEventListener("click", () => {
      blurActiveInput();
      if (!currentNoteKey) return;
      const cur = commentsMap[currentNoteKey]?.tag || "none";
      const nextTag = cur === btn.dataset.tag ? "none" : btn.dataset.tag;
      updateTagButtons(nextTag);
      saveNoteForKey(currentNoteKey, { tag: nextTag });
    });
  }

  els.noteInput.addEventListener("input", () => {
    if (!currentNoteKey) return;
    saveNoteForKey(currentNoteKey, { comment: els.noteInput.value });
  });

  els.notesList.addEventListener("click", (e) => {
    const delBtn = e.target.closest(".note-del[data-del-key]");
    if (delBtn) {
      e.stopPropagation();
      blurActiveInput();
      deleteNoteByKey(delBtn.dataset.delKey);
      return;
    }
    const card = e.target.closest(".note-card[data-slug]");
    if (!card) return;
    goTo(card.dataset.set, card.dataset.slug, Number(card.dataset.shotIndex));
  });

  els.copyJsonBtn.addEventListener("click", copyNotesJson);
  els.downloadJsonBtn.addEventListener("click", downloadNotesJson);
  els.clearNotesBtn.addEventListener("click", () => {
    blurActiveInput();
    const count = allSavedNotes().length;
    if (count === 0) return;
    if (!window.confirm(`Delete all ${count} saved note${count === 1 ? "" : "s"}?`)) return;
    commentsMap = {};
    persistComments();
    els.noteInput.value = "";
    updateTagButtons("none");
    refreshNoteChrome();
    showToast("Cleared all notes");
  });

  // ── Keyboard Shortcuts ─────────────────────────────────────────────────
  window.addEventListener("keydown", (e) => {
    if (document.activeElement === els.noteInput) {
      if (e.key === "Escape") {
        e.preventDefault();
        els.noteInput.blur();
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        saveNoteForKey(currentNoteKey, { comment: els.noteInput.value });
        nextShot();
      }
      return;
    }

    if (e.ctrlKey || e.metaKey || e.altKey) return;

    switch (e.key) {
      case "ArrowLeft":
      case "a":
      case "A":
        e.preventDefault();
        prevShot();
        break;
      case "ArrowRight":
      case "d":
      case "D":
        e.preventDefault();
        nextShot();
        break;
      case "ArrowUp":
        e.preventDefault();
        stepStage(-1);
        break;
      case "ArrowDown":
        e.preventDefault();
        stepStage(1);
        break;
      case " ":
        if (state.mode === "blink") {
          e.preventDefault();
          state.blinkSide = state.blinkSide === "acr" ? "wrcg" : "acr";
          updateBlinkVisuals();
        }
        break;
      case "1":
        state.mode = "side";
        renderTopBar();
        renderCanvas();
        break;
      case "2":
        state.mode = "slider";
        renderTopBar();
        renderCanvas();
        break;
      case "3":
        state.mode = "blink";
        renderTopBar();
        renderCanvas();
        break;
      case "4":
        if (currentStage().has_legacy) {
          state.mode = "three";
          renderTopBar();
          renderCanvas();
        }
        break;
      case "c":
      case "C":
        e.preventDefault();
        if (!state.notesOpen) {
          state.notesOpen = true;
          renderPanelVisibility();
          applyTransform();
        }
        els.noteInput.focus();
        break;
      case "z":
      case "Z":
        toggleFit100();
        break;
      case "r":
      case "R":
        setFit();
        break;
      case "Escape":
        blurActiveInput();
        break;
      default:
        break;
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => applyTransform()).observe(els.canvasHost);
  } else {
    window.addEventListener("resize", () => applyTransform());
  }

  // ── Init ───────────────────────────────────────────────────────────────
  loadComments();
  els.setMainBtn.textContent = `Main (${DATA.main_stage_count})`;
  els.setBBtn.textContent = `Set B (${DATA.set_b_stage_count})`;
  const initial = readInitialHash();
  goTo(initial.setId, initial.slug, initial.shotIndex);
  requestAnimationFrame(() => applyTransform());
})();
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--autocam-root",
        type=Path,
        default=Path("work/autocam"),
        help="Root directory containing autocam captures (default: work/autocam)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("work/autocam/compare_viewer.html"),
        help="Output HTML file path (default: work/autocam/compare_viewer.html)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.autocam_root.resolve()
    out_path = args.out.resolve()

    if not root.is_dir():
        print(f"ERROR: autocam root does not exist: {root}", file=sys.stderr)
        return 1

    stages = [build_stage_payload(root, spec) for spec in ALL_STAGES]
    total_refs, missing = validate_output_paths(root, stages)
    if missing:
        print(f"ERROR: {missing} referenced image file(s) missing!", file=sys.stderr)
        return 1

    main_stages = [s for s in stages if s["set_id"] == "set_a"]
    set_b_stages = [s for s in stages if s["set_id"] == "set_b"]
    iter34_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter34"]
    iter33_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter33"]
    iter32_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter32"]
    iter24_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter24"]
    iter23_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter23"]
    iter22_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter22"]
    iter21_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter21"]
    iter20_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter20"]
    iter19_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter19"]
    iter18_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter18"]
    iter17b_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter17b"]
    iter17_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter17"]
    iter16_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter16"]
    iter15_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter15"]
    iter14_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter14"]
    iter13_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter13"]
    iter12_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter12"]
    iter11_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter11"]
    iter10_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter10"]
    iter9_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter9"]
    iter8_stages = [s["slug"] for s in main_stages if s["build_key"] == "iter8"]
    earlier_stages = [
        (s["slug"], s["build_label"])
        for s in main_stages
        if s["build_key"] not in ("iter34", "iter33", "iter32", "iter24", "iter23", "iter22", "iter21", "iter20", "iter19", "iter18", "iter17b", "iter17", "iter16", "iter15", "iter14", "iter13", "iter12", "iter11", "iter10", "iter9", "iter8")
    ]
    legacy_stages = [s["slug"] for s in main_stages if s["has_legacy"]]

    main_pairs = sum(len(s["shots"]) for s in main_stages)
    set_b_pairs = sum(len(s["shots"]) for s in set_b_stages)
    total_pairs = main_pairs + set_b_pairs

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "logical_width": LOGICAL_WIDTH,
        "logical_height": LOGICAL_HEIGHT,
        "main_stage_count": len(main_stages),
        "set_b_stage_count": len(set_b_stages),
        "main_pairs": main_pairs,
        "set_b_pairs": set_b_pairs,
        "total_pairs": total_pairs,
        "stages": stages,
    }

    embedded_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__VIEWER_DATA_JSON__", embedded_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    print(f"Wrote {out_path} ({len(html):,} bytes)")
    print(f"Main stages : {len(main_stages)} ({main_pairs} pairs)")
    print(f"Set B stages: {len(set_b_stages)} ({set_b_pairs} pairs)")
    print(f"Total pairs : {total_pairs} | Verified file refs: {total_refs} | missing: {missing}")
    print(f"Iter 34 ({len(iter34_stages)}): {', '.join(iter34_stages)}")
    print(f"Iter 33 ({len(iter33_stages)}): {', '.join(iter33_stages)}")
    print(f"Iter 32 ({len(iter32_stages)}): {', '.join(iter32_stages)}")
    print(f"Iter 24 ({len(iter24_stages)}): {', '.join(iter24_stages)}")
    print(f"Iter 23 ({len(iter23_stages)}): {', '.join(iter23_stages)}")
    print(f"Iter 22 ({len(iter22_stages)}): {', '.join(iter22_stages)}")
    print(f"Iter 21 ({len(iter21_stages)}): {', '.join(iter21_stages)}")
    print(f"Iter 20 ({len(iter20_stages)}): {', '.join(iter20_stages)}")
    print(f"Iter 19 ({len(iter19_stages)}): {', '.join(iter19_stages)}")
    print(f"Iter 18 ({len(iter18_stages)}): {', '.join(iter18_stages)}")
    print(f"Iter 17b ({len(iter17b_stages)}): {', '.join(iter17b_stages)}")
    print(f"Iter 17 ({len(iter17_stages)}): {', '.join(iter17_stages)}")
    print(f"Iter 16 ({len(iter16_stages)}): {', '.join(iter16_stages)}")
    print(f"Iter 15 ({len(iter15_stages)}): {', '.join(iter15_stages)}")
    print(f"Iter 14 ({len(iter14_stages)}): {', '.join(iter14_stages)}")
    print(f"Iter 13 ({len(iter13_stages)}): {', '.join(iter13_stages)}")
    print(f"Iter 12 ({len(iter12_stages)}): {', '.join(iter12_stages)}")
    print(f"Iter 11 ({len(iter11_stages)}): {', '.join(iter11_stages)}")
    print(f"Iter 10 ({len(iter10_stages)}): {', '.join(iter10_stages)}")
    print(f"Iter 9 ({len(iter9_stages)}): {', '.join(iter9_stages)}")
    print(f"Iter 8 ({len(iter8_stages)}): {', '.join(iter8_stages)}")
    print(
        f"Earlier ({len(earlier_stages)}): "
        + ", ".join(f"{slug}[{label}]" for slug, label in earlier_stages)
    )
    print(f"3-Way Legacy Sando ({len(legacy_stages)}): {', '.join(legacy_stages)}")
    print("Set B builds: " + ", ".join(f"{s['slug']}[{s['build_label']}]" for s in set_b_stages))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
