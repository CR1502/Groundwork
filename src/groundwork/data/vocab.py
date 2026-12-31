"""Synthetic symptom concepts, vital signs and wording vocabulary for the v2 dataset.

Concepts are grouped into three disjoint pools. Pool A is familiar (training, validation and the
familiar sealed cells), pool C is the unfamiliar development pool and pool B is sealed. Each concept
lists its surface forms. The first form is the canonical name. Every form maps back to one concept,
so synonyms are compared by concept ID, never by text.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Concept:
    id: str
    forms: tuple[str, ...]
    lateral: bool = False


def _pool(*items) -> tuple[Concept, ...]:
    return tuple(Concept(id, tuple(forms), lateral) for id, forms, lateral in items)


POOLS = {
    "A": _pool(
        ("headache", ["headache", "head pain"], False),
        ("cough", ["cough", "coughing"], False),
        ("nausea", ["nausea", "queasiness"], False),
        ("fatigue", ["fatigue", "tiredness"], False),
        ("dizziness", ["dizziness", "lightheadedness"], False),
        ("sore_throat", ["sore throat", "throat pain"], False),
        ("dyspnea", ["shortness of breath", "SOB", "dyspnea"], False),
        ("chest_pain", ["chest pain", "CP"], False),
        ("vomiting", ["vomiting", "emesis"], False),
        ("abdominal_pain", ["abdominal pain", "abd pain", "belly pain"], False),
        ("back_pain", ["back pain", "backache"], False),
        ("palpitations", ["palpitations"], False),
        ("diarrhea", ["diarrhea", "loose stools"], False),
        ("wheezing", ["wheezing", "wheeze"], False),
        ("chills", ["chills", "rigors"], False),
        ("runny_nose", ["runny nose", "rhinorrhea"], False),
        ("knee_pain", ["knee pain"], True),
        ("ear_pain", ["ear pain", "otalgia"], True),
        ("leg_swelling", ["leg swelling", "leg edema"], True),
    ),
    # Reuses the old held-out symptoms. Only the development split draws from it.
    "C": _pool(
        ("joint_pain", ["joint pain", "arthralgia"], False),
        ("skin_rash", ["skin rash", "rash"], False),
        ("itching", ["itching", "pruritus"], False),
        ("dry_skin", ["dry skin", "xerosis"], False),
        ("muscle_aches", ["muscle aches", "myalgia"], False),
        ("neck_stiffness", ["neck stiffness", "stiff neck"], False),
        ("sneezing", ["sneezing"], False),
        ("tremor", ["tremor", "shakiness"], False),
        ("wrist_stiffness", ["wrist stiffness"], True),
        ("hip_pain", ["hip pain"], True),
        ("shoulder_pain", ["shoulder pain"], True),
        ("heel_pain", ["heel pain"], True),
    ),
    # Sealed. No token here appears in any earlier dataset or in pools A and C.
    "B": _pool(
        ("hoarseness", ["hoarseness", "hoarse voice"], False),
        ("blurred_vision", ["blurred vision", "blurry vision"], False),
        ("tinnitus", ["tinnitus"], False),
        ("heartburn", ["heartburn", "reflux"], False),
        ("constipation", ["constipation"], False),
        ("night_sweats", ["night sweats"], False),
        ("weight_loss", ["weight loss"], False),
        ("insomnia", ["insomnia", "poor sleep"], False),
        ("bloating", ["bloating"], False),
        ("urinary_frequency", ["urinary frequency", "frequent urination"], False),
        ("calf_cramps", ["calf cramps", "calf cramping"], True),
        ("eye_redness", ["eye redness", "red eye"], True),
        ("foot_numbness", ["foot numbness"], True),
        ("jaw_pain", ["jaw pain"], True),
    ),
}

# Generic tokens that may appear in more than one pool.
SHARED_TOKENS = ("pain", "of", "left", "right")

CONCEPTS = {concept.id: concept for pool in POOLS.values() for concept in pool}
POOL_OF = {concept.id: name for name, pool in POOLS.items() for concept in pool}


@dataclass(frozen=True)
class Vital:
    id: str
    name: str
    abbreviation: str
    units: tuple[str, ...]  # format strings for the value
    low: float
    high: float
    decimals: int
    change: tuple[float, float]  # smallest and largest contradicting change


VITALS = {
    v.id: v for v in (
        Vital("temperature", "temperature", "T", ("{} °C", "{}°C", "{} degrees Celsius"),
              36.5, 40.0, 1, (0.6, 1.8)),
        Vital("heart_rate", "heart rate", "HR", ("{} bpm", "{}/min", "{} beats per minute"),
              52, 130, 0, (10, 30)),
        Vital("oxygen_saturation", "oxygen saturation", "SpO2", ("{}%", "{} %", "{} percent"),
              86, 99, 0, (3, 8)),
        Vital("respiratory_rate", "respiratory rate", "RR", ("{} breaths/min", "{}/min"),
              12, 30, 0, (5, 10)),
    )
}

LATERALITY = ("left", "right")
TRENDS = {
    "improving": ("improving", "getting better"),
    "worsening": ("worsening", "getting worse"),
}
TREND_SHORT = {"improving": "better", "worsening": "worse"}
UNITS = {"day": ("day", "days", "d"), "week": ("week", "weeks", "wk")}

SOURCE_STYLES = {
    "train": ("narrative", "fields"), "unseen": ("qa",),
    "v3_train": ("narrative", "fields", "qa", "bullets"), "v3_dev": ("sections",),
    "v3_sealed": ("table", "numbered"),
    "v4_sealed": ("paren_list", "problem_list", "shorthand"),
}


def tokens(text: str) -> set[str]:
    """Lowercase word tokens used for the pool disjointness check."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def pool_tokens(pool: str) -> set[str]:
    return {token for concept in POOLS[pool] for form in concept.forms for token in tokens(form)}


def format_value(vital: Vital, value: float) -> str:
    return f"{value:.{vital.decimals}f}"
