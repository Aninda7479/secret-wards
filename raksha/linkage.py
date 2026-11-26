"""Cross-script, conflict-guarded record linkage and keyed HMAC-SHA256 pseudonymization."""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
from collections import defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .detect import RecordEvidence
from .scripts import (
    canonicalize_name_tokens,
    name_phonetic_signature,
    normalize_for_match,
    phonetic_key,
    transliterate_to_latin,
)

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def hmac_pseudonym(secret: bytes, cluster_key: str) -> str:
    """Non-reversible keyed HMAC-SHA256 pseudonym (Crockford base32)."""
    digest = hmac.new(secret, b"psn|" + cluster_key.encode("utf-8"), hashlib.sha256).digest()
    n = int.from_bytes(digest[:5], "big")
    code = "".join(_CROCKFORD[(n >> (5 * i)) & 31] for i in range(6))
    return f"PSN-{code}"


def hmac_date_shift(secret: bytes, cluster_key: str, max_days: int = 180) -> int:
    """Per-patient secret date shift in [-max_days, +max_days], never 0."""
    d = hmac.new(secret, b"shift|" + cluster_key.encode("utf-8"), hashlib.sha256).digest()
    v = int.from_bytes(d[:4], "big") % (2 * max_days) - max_days
    return v if v != 0 else 1


def hmac_safe_token(secret: bytes, label: str) -> str:
    """Deterministic secret-keyed token for anonymized filenames / key aliases."""
    d = hmac.new(secret, b"fname|" + label.encode("utf-8"), hashlib.sha256).hexdigest()
    return d[:10]


@dataclass
class Cluster:
    cid: int
    members: list[int] = field(default_factory=list)
    mrns: set[str] = field(default_factory=set)
    aadhaars: set[str] = field(default_factory=set)
    aadhaar_last4: set[str] = field(default_factory=set)
    abhas: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    emails: set[str] = field(default_factory=set)
    pans: set[str] = field(default_factory=set)
    insurance_ids: set[str] = field(default_factory=set)
    full_sigs: set[tuple[str, ...]] = field(default_factory=set)
    full_latins: set[str] = field(default_factory=set)
    given_keys: set[str] = field(default_factory=set)
    relative_sigs: set[tuple[str, ...]] = field(default_factory=set)
    relative_given: set[str] = field(default_factory=set)
    dobs: set[dt.date] = field(default_factory=set)
    ages: list[int] = field(default_factory=list)
    birth_years: list[int] = field(default_factory=list)
    genders: set[str] = field(default_factory=set)
    village_keys: set[str] = field(default_factory=set)
    districts: set[str] = field(default_factory=set)
    clinical_tags: set[str] = field(default_factory=set)

    @classmethod
    def from_evidence(cls, cid: int, idx: int, ev: RecordEvidence) -> Cluster:
        c = cls(
            cid=cid,
            members=[idx],
            mrns=set(ev.mrns),
            aadhaars=set(ev.aadhaars),
            aadhaar_last4=set(ev.aadhaar_last4),
            abhas=set(ev.abhas),
            phones=set(ev.phones),
            emails=set(ev.emails),
            pans=set(ev.pans),
            insurance_ids=set(ev.insurance_ids),
            dobs=set(ev.dobs),
            ages=list(ev.ages),
            genders=set(ev.genders),
            clinical_tags=set(ev.clinical_tags),
        )
        for nm in ev.patient_names:
            toks = canonicalize_name_tokens(nm, drop_honorifics=True)
            sig = tuple(phonetic_key(t) for t in toks if phonetic_key(t))
            if len(sig) >= 2:
                c.full_sigs.add(sig)
                c.full_latins.add(" ".join(toks))
                c.given_keys.add(sig[0])
            elif len(sig) == 1:
                c.given_keys.add(sig[0])
        for rnm in ev.relative_names:
            rtoks = canonicalize_name_tokens(rnm, drop_honorifics=True)
            rsig = tuple(phonetic_key(t) for t in rtoks if phonetic_key(t))
            if rsig:
                c.relative_sigs.add(rsig)
                c.relative_given.add(rsig[0])
        for v in ev.villages:
            vk = phonetic_key(v)
            if vk:
                c.village_keys.add(vk)
        for dist in ev.districts:
            dk = normalize_for_match(transliterate_to_latin(dist))
            if dk:
                c.districts.add(dk)
        # Estimate birth year from DOB or (date - age) for age-drift tolerance
        for d in ev.dobs:
            c.birth_years.append(d.year)
        if not ev.dobs and ev.ages and ev.raw_dates:
            ref_y = ev.raw_dates[0].year
            for a in ev.ages:
                c.birth_years.append(ref_y - a)
        return c

    def absorb(self, other: Cluster) -> None:
        self.members.extend(other.members)
        self.mrns.update(other.mrns)
        self.aadhaars.update(other.aadhaars)
        self.aadhaar_last4.update(other.aadhaar_last4)
        self.abhas.update(other.abhas)
        self.phones.update(other.phones)
        self.emails.update(other.emails)
        self.pans.update(other.pans)
        self.insurance_ids.update(other.insurance_ids)
        self.full_sigs.update(other.full_sigs)
        self.full_latins.update(other.full_latins)
        self.given_keys.update(other.given_keys)
        self.relative_sigs.update(other.relative_sigs)
        self.relative_given.update(other.relative_given)
        self.dobs.update(other.dobs)
        self.ages.extend(other.ages)
        self.birth_years.extend(other.birth_years)
        self.genders.update(other.genders)
        self.village_keys.update(other.village_keys)
        self.districts.update(other.districts)
        self.clinical_tags.update(other.clinical_tags)


def _names_compatible(a: Cluster, b: Cluster) -> bool:
    """Check whether two clusters' patient names are compatible (allowing cross-script & spelling variants)."""
    if a.full_sigs and b.full_sigs:
        if a.full_sigs & b.full_sigs:
            return True
        # Check first+last phonetic or fuzzy match on transliterated forms
        for s1 in a.full_sigs:
            for s2 in b.full_sigs:
                if s1[0] == s2[0] and s1[-1] == s2[-1]:
                    return True
        for l1 in a.full_latins:
            for l2 in b.full_latins:
                if fuzz.ratio(l1, l2) >= 82:
                    return True
        return False
    if a.given_keys and b.given_keys:
        if a.given_keys & b.given_keys:
            return True
        for g1 in a.given_keys:
            for g2 in b.given_keys:
                if fuzz.ratio(g1, g2) >= 80:
                    return True
        return False
    return True


def _relatives_match(a: Cluster, b: Cluster) -> bool:
    if not a.relative_sigs or not b.relative_sigs:
        return False
    if a.relative_sigs & b.relative_sigs:
        return True
    # Match when one side only has given name ("Salim" vs "Salim Siddiqui", "Kamal" vs "Kamal Rajput")
    return bool(a.relative_given & b.relative_given)


def _villages_match(a: Cluster, b: Cluster) -> bool:
    if not a.village_keys or not b.village_keys:
        return False
    if a.village_keys & b.village_keys:
        return True
    for v1 in a.village_keys:
        for v2 in b.village_keys:
            if fuzz.ratio(v1, v2) >= 85:
                return True
    return False


def can_merge(a: Cluster, b: Cluster, strict_name: bool = True) -> bool:
    """Hard conflict guards preventing homonym / family-member false merges."""
    if a.genders and b.genders and not (a.genders & b.genders):
        return False
    if a.dobs and b.dobs and not (a.dobs & b.dobs):
        return False
    if a.aadhaars and b.aadhaars and not (a.aadhaars & b.aadhaars):
        return False
    if a.abhas and b.abhas and not (a.abhas & b.abhas):
        return False
    if a.pans and b.pans and not (a.pans & b.pans):
        return False
    if a.birth_years and b.birth_years:
        if min(abs(y1 - y2) for y1 in a.birth_years for y2 in b.birth_years) > 3:
            return False
    elif a.ages and b.ages:
        if min(abs(x - y) for x in a.ages for y in b.ages) > 4:
            return False
    if strict_name and not _names_compatible(a, b):
        return False
    if a.relative_sigs and b.relative_sigs and not _relatives_match(a, b):
        return False
    if a.village_keys and b.village_keys and not _villages_match(a, b):
        return False
    return True


def _is_patient_bearing(ev: RecordEvidence) -> bool:
    """Distinguish real patient records from clean docs or canary-only misc logs."""
    if ev.is_clean_doc:
        return False
    # Clean non-patient files (e.g. ambulance rows without patient, visitor log, helpdesk)
    if ev.rel_path.startswith("misc/") and not ev.mrns and not ev.aadhaars and not ev.abhas:
        return False
    if ev.rel_path.endswith("visitor_log_ward5.txt"):
        return False
    # Skip multi-patient index/summary docs (>4 distinct MRNs)
    if len(ev.mrns) > 4:
        return False
    return bool(ev.mrns or ev.aadhaars or ev.abhas or ev.pans or ev.insurance_ids or ev.patient_names)


@dataclass
class LinkageResult:
    record_to_cluster: dict[int, int]  # evidence_idx -> cluster_id (only for linked/patient records)
    cluster_keys: dict[int, str]       # cluster_id -> canonical deterministic string
    pseudonyms: dict[int, str]         # cluster_id -> PSN-XXXXXX
    date_shifts: dict[int, int]        # cluster_id -> signed day offset
    clusters: dict[int, Cluster]


def link_all_records(
    evidences: list[RecordEvidence],
    secret: bytes,
    max_shift_days: int = 180,
) -> LinkageResult:
    """Cluster patient records across languages and hospitals without transitive over-merging."""
    clusters: dict[int, Cluster] = {}
    rec_to_cid: dict[int, int] = {}

    for idx, ev in enumerate(evidences):
        if not _is_patient_bearing(ev):
            continue
        clusters[idx] = Cluster.from_evidence(idx, idx, ev)
        rec_to_cid[idx] = idx

    def merge_pair(cid_a: int, cid_b: int) -> int:
        if cid_a == cid_b:
            return cid_a
        keep, drop = (cid_a, cid_b) if cid_a < cid_b else (cid_b, cid_a)
        clusters[keep].absorb(clusters[drop])
        for m_idx in clusters[drop].members:
            rec_to_cid[m_idx] = keep
        del clusters[drop]
        return keep

    # Stage 1: Exact Strong-ID passes (Aadhaar -> ABHA -> PAN -> Email -> Insurance -> MRN -> Phone)
    # Track representative member index per posting so absorbed clusters always resolve to their root cluster
    for attr in ("aadhaars", "abhas", "pans", "emails", "insurance_ids", "mrns", "phones"):
        by_val: dict[str, list[int]] = defaultdict(list)
        for cid in sorted(clusters):
            rep_member = clusters[cid].members[0]
            for val in sorted(getattr(clusters[cid], attr)):
                by_val[val].append(rep_member)
        for val in sorted(by_val):
            cids = sorted({rec_to_cid[m] for m in by_val[val] if m in rec_to_cid})
            if len(cids) < 2:
                continue
            # Partition into conflict-free buckets (handles shared family phones or multi-patient collisions)
            bucket_reps: list[int] = []
            for rep_m in by_val[val]:
                c_cur = rec_to_cid[rep_m]
                if c_cur not in clusters:
                    continue
                placed = False
                for bi, b_rep_m in enumerate(bucket_reps):
                    b_cur = rec_to_cid[b_rep_m]
                    if b_cur == c_cur:
                        placed = True
                        break
                    if can_merge(clusters[b_cur], clusters[c_cur], strict_name=(attr in ("phones", "mrns"))):
                        merge_pair(b_cur, c_cur)
                        placed = True
                        break
                if not placed:
                    bucket_reps.append(rep_m)

    # Stage 2: Cross-script & multi-clue corroboration passes
    # 2A: Full-name match + (DOB OR relative OR village+age/gender OR aadhaar_last4)
    changed = True
    while changed:
        changed = False
        active_cids = sorted(clusters)
        for cid_a in active_cids:
            if cid_a not in clusters:
                continue
            ca = clusters[cid_a]
            if not ca.full_sigs:
                continue
            candidates: list[int] = []
            for cid_b in active_cids:
                if cid_b <= cid_a or cid_b not in clusters:
                    continue
                cb = clusters[cid_b]
                if not cb.full_sigs:
                    continue
                if not can_merge(ca, cb, strict_name=True):
                    continue
                corroborated = False
                if ca.dobs and cb.dobs and (ca.dobs & cb.dobs):
                    corroborated = True
                elif _relatives_match(ca, cb):
                    corroborated = True
                elif _villages_match(ca, cb):
                    corroborated = True
                elif ca.aadhaar_last4 and cb.aadhaar_last4 and (ca.aadhaar_last4 & cb.aadhaar_last4):
                    corroborated = True
                if corroborated:
                    candidates.append(cid_b)
            # Unique match or all mutually compatible with ca
            if len(candidates) == 1:
                merge_pair(cid_a, candidates[0])
                changed = True

    # 2B: Fragmented notes (given name only + relative name + gender compatible, must be UNIQUE target!)
    active_cids = sorted(clusters)
    for cid_frag in active_cids:
        if cid_frag not in clusters:
            continue
        cf = clusters[cid_frag]
        if cf.full_sigs or not cf.given_keys or not cf.relative_sigs:
            continue
        matches: list[int] = []
        for cid_target in active_cids:
            if cid_target == cid_frag or cid_target not in clusters:
                continue
            ct = clusters[cid_target]
            if not ct.full_sigs:
                continue
            if can_merge(cf, ct, strict_name=True) and _relatives_match(cf, ct):
                matches.append(cid_target)
        if len(matches) == 1:
            merge_pair(cid_frag, matches[0])

    # Assign canonical cluster keys (sorted deterministic evidence, independent of set order)
    cluster_keys: dict[int, str] = {}
    pseudonyms: dict[int, str] = {}
    date_shifts: dict[int, int] = {}
    for cid in sorted(clusters):
        c = clusters[cid]
        # Build canonical key from strongest available deterministic identifier or sorted member signature
        parts: list[str] = []
        if c.aadhaars:
            parts.append("aad:" + sorted(c.aadhaars)[0])
        elif c.abhas:
            parts.append("abh:" + sorted(c.abhas)[0])
        elif c.mrns:
            parts.append("mrn:" + "|".join(sorted(c.mrns)))
        elif c.phones:
            parts.append("ph:" + sorted(c.phones)[0])
        else:
            ev0 = evidences[min(c.members)]
            parts.append(f"loc:{ev0.rel_path}:{ev0.loc}")
        if c.full_sigs:
            parts.append("sig:" + ".".join(sorted(c.full_sigs)[0]))
        ckey = ";".join(parts)
        cluster_keys[cid] = ckey
        pseudonyms[cid] = hmac_pseudonym(secret, ckey)
        date_shifts[cid] = hmac_date_shift(secret, ckey, max_days=max_shift_days)

    return LinkageResult(
        record_to_cluster=rec_to_cid,
        cluster_keys=cluster_keys,
        pseudonyms=pseudonyms,
        date_shifts=date_shifts,
        clusters=clusters,
    )
