"""
Parses raw OCR text lines into a {parameter_key: value} dict using the
alias table in utils.reference_ranges. Designed to be tolerant of the
messy spacing/punctuation OCR produces, not to be a general table parser.
"""
import re

from utils.reference_ranges import REFERENCE_RANGES

# First number on the line after the matched alias: handles "Hemoglobin : 14.2 g/dL",
# "Hemoglobin- 14.2", "Hemoglobin 14.2g/dL" etc. Excludes a leading '-' so we don't
# accidentally swallow part of a "13.0-17.0" reference range as a negative number.
_NUMBER_RE = re.compile(r"(\d+\.?\d*)")

# Lines mentioning these sub-types must not be credited to the generic "Cholesterol"
# alias, since "Total Cholesterol" / "HDL Cholesterol" / "LDL Cholesterol" all contain
# the word "cholesterol".
_LIPID_SUBTYPES = ("hdl", "ldl", "triglyceride")


def _alias_regex(alias: str):
    # \b word-boundary matching, not a plain substring search: OCR frequently
    # misreads "/" as "l" (e.g. "mg/dL" -> "mgldL"), and a naive `in` check on
    # short aliases like "ldl" then false-matches inside "mgldl". Boundaries
    # only match between a word/non-word character, so they don't fire there.
    return re.compile(r"\b" + re.escape(alias) + r"\b")


def _find_alias_match(line_lower: str, key: str, aliases: list):
    if key == "Cholesterol" and any(_alias_regex(sub).search(line_lower) for sub in _LIPID_SUBTYPES):
        return None
    best = None
    for alias in aliases:
        match = _alias_regex(alias).search(line_lower)
        if match and (best is None or len(alias) > len(best[1])):
            best = (match.start(), alias)
    return best


def extract_parameters(lines: list) -> dict:
    """
    Returns {parameter_key: float_value} for every biomarker recognized in
    the OCR'd text. Parameters not found are simply absent from the dict;
    utils.preprocess fills those in with reference-range defaults.
    """
    extracted = {}

    for raw_line in lines:
        line_lower = raw_line.lower()

        candidates = []
        for key, info in REFERENCE_RANGES.items():
            if key in extracted:
                continue
            match = _find_alias_match(line_lower, key, info["aliases"])
            if match:
                candidates.append((key, match[0], match[1]))

        if not candidates:
            continue

        # A reconstructed OCR row can contain more than one parameter/value
        # pair (e.g. two adjacent table columns merged onto one line). Each
        # candidate's value lives between its own alias and the next
        # candidate's alias (or end of line).
        candidates.sort(key=lambda c: c[1])

        for i, (key, start_idx, alias) in enumerate(candidates):
            window_end = candidates[i + 1][1] if i + 1 < len(candidates) else len(raw_line)
            remainder = raw_line[start_idx + len(alias):window_end]

            number_match = _NUMBER_RE.search(remainder)
            if not number_match:
                continue

            try:
                extracted[key] = float(number_match.group(1))
            except ValueError:
                continue

    return extracted
