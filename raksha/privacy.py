"""Privacy layer: risk-adaptive k-anonymity, rare-clinical QI guard, and age/location generalization."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .linkage import Cluster


@dataclass(frozen=True)
class ClusterPrivacyPlan:
    age_band_width: int
    elderly_cap: int
    keep_district: bool
    is_high_risk: bool


def format_age_band(age: int, width: int = 5, elderly_cap: int = 80) -> str:
    """Return a truthful age band containing `age`."""
    if age >= elderly_cap:
        return f"{elderly_cap}+"
    lo = (age // width) * width
    hi = min(lo + width - 1, elderly_cap - 1)
    return f"{lo}-{hi}"


def build_privacy_plans(
    clusters: dict[int, Cluster],
    base_age_width: int = 5,
    rare_age_width: int = 20,
    elderly_cap: int = 80,
    min_group_size: int = 5,
    rare_clinical_threshold: int = 3,
    default_keep_district: bool = False,
) -> dict[int, ClusterPrivacyPlan]:
    """Compute per-cluster generalization policy balancing A2-A5 attack resistance and utility."""
    # 1. Measure clinical tag prevalence across distinct patients
    tag_patient_counts: Counter[str] = Counter()
    for c in clusters.values():
        for tag in c.clinical_tags:
            tag_patient_counts[tag] += 1

    # 2. Measure demographic equivalence class sizes (age_band, gender, district)
    eq_counts: Counter[tuple[str, str, str]] = Counter()
    cluster_demogs: dict[int, tuple[int | None, str, str]] = {}
    for cid, c in clusters.items():
        rep_age = max(c.ages) if c.ages else (2026 - min(c.birth_years) if c.birth_years else None)
        rep_gender = sorted(c.genders)[0] if len(c.genders) == 1 else "?"
        rep_dist = sorted(c.districts)[0] if c.districts else "?"
        cluster_demogs[cid] = (rep_age, rep_gender, rep_dist)
        band = format_age_band(rep_age, base_age_width, elderly_cap) if rep_age is not None else "?"
        eq_counts[(band, rep_gender, rep_dist)] += 1

    plans: dict[int, ClusterPrivacyPlan] = {}
    for cid, c in clusters.items():
        rep_age, rep_gender, rep_dist = cluster_demogs[cid]
        band = format_age_band(rep_age, base_age_width, elderly_cap) if rep_age is not None else "?"
        has_rare_clinical = any(tag_patient_counts[t] <= rare_clinical_threshold for t in c.clinical_tags)
        is_extreme_age = rep_age is not None and (rep_age >= elderly_cap or rep_age < 2)
        small_eq_class = eq_counts[(band, rep_gender, rep_dist)] < min_group_size

        high_risk = has_rare_clinical or is_extreme_age or small_eq_class
        if high_risk:
            plans[cid] = ClusterPrivacyPlan(
                age_band_width=rare_age_width,
                elderly_cap=elderly_cap,
                keep_district=False,
                is_high_risk=True,
            )
        else:
            plans[cid] = ClusterPrivacyPlan(
                age_band_width=base_age_width,
                elderly_cap=elderly_cap,
                keep_district=default_keep_district,
                is_high_risk=False,
            )
    return plans
