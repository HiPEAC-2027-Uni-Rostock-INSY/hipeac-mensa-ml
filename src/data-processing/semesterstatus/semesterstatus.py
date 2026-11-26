# for retrieving the semesterstatus of a given day,
# use the get_semester_status("YYYY-MM-DD") function.
#
# schemas/docs/semesterstatus.md
#
# version: v1
#
# v1 changelog (2026-10-31, semester-phase/holiday iteration 4,
# decision 2): the pruefungszeit interval (20240129, 20240128) was empty
# (start > end) and is fixed to (20240129, 20240331). The end date is
# PATTERN-INFERRED, NOT officially verified: the neighbouring entries all run
# from the Monday after lecture end to March 31 (2023: 20230130-20230331;
# 2025: 20250203-20250331; 2026: 20260202-20260327), and the original value
# was clearly a copy/paste defect. Note that Easter 2024 fell on 2024-03-31,
# so the true exam end may be a few days earlier; the interval is documented
# as unconfirmed. No other interval was changed -- in particular the known
# overlapping lehramtsfrei entries (20250224, 20250321) and (20250302,
# 20250327) are left as-is (harmless: consumers resolve overlaps by priority,
# and changing them without official verification would be guesswork).

einfuehrungsw = [
    (20231009, 20231013),
    (20241007, 20241011),
    (20251006, 20251010),
    (20261005, 20261009),
]

vorlesungszeit = [
    (20230102, 20230127),
    (20230403, 20230714),
    (20231016, 20240126),
    (20240408, 20240719),
    (20241014, 20250131),
    (20250403, 20250718),
    (20251013, 20260130),
    (20260407, 20260717),
    (20261012, 20270129),

]

ferien = [
    (20231224, 20240101),
    (20241223, 20250103),
    (20240530, 20240530),  # einzelner Brückentag zu Himmelfahrt
    (20251222, 20260102),
]

projektwoche = [  # inkl. pfingsmontag
    (20230529, 20230602),
    (20240520, 20240524),
    (20250609, 20250613),
    (20260525, 20260529),
]

pruefungszeit = [
    (20230130, 20230331),
    (20230717, 20230929),
    (20240129, 20240331),  # v1 pattern-inferred fix (was empty (20240129,20240128)); end unverified
    (20240722, 20240930),
    (20250203, 20250331),
    (20250721, 20250930),
    (20260202, 20260327),
    (20260720, 20260930),
    (20270201, 20270325),
]

lehramtsfrei = [
    (20230220, 20230317),
    (20230828, 20230922),
    (20240226, 20240315),
    (20240902, 20240930),
    (20250224, 20250321),
    (20250908, 20250930),
    (20250302, 20250327),
    (20260824, 20260830),
    (20270222, 20270325),
]


def in_zeit(dateInt, zeitraum):
    return any([interv[0] <= dateInt <= interv[1] for interv in zeitraum])


def get_semester_status(dateStr):
    try:
        dateInt = int(dateStr.replace("-", ""))
    except ValueError:
        raise RuntimeError(
            "Incompatible Date Format! Please make sure you use the ISO-8601 Standard Format: YYYY-MM-DD"
        )
    if in_zeit(dateInt, ferien):
        return 3
    if in_zeit(dateInt, projektwoche):
        return 4
    if in_zeit(dateInt, vorlesungszeit):
        return 0
    if in_zeit(dateInt, lehramtsfrei):
        return 2
    if in_zeit(dateInt, pruefungszeit):
        return 1
    if in_zeit(dateInt, einfuehrungsw):
        return 6
    return 5  # kein prüfungszeitraum oder vorlesungszeitraum
