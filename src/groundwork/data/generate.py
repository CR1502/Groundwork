"""Create unique synthetic histories without using patient records."""

from itertools import product
from random import Random

COMMON = ("headache", "cough", "nausea", "fatigue", "dizziness", "sore throat")
HELD_OUT = ("joint pain", "skin rash", "itching", "wrist stiffness", "dry skin")


def generate_patients(count: int, rng: Random, *, ood: bool = False):
    symptoms = HELD_OUT if ood else COMMON
    prefix = "ood" if ood else "patient"

    # Sampling without replacement keeps identical histories out of other splits.
    histories = list(product(range(18, 86), symptoms, range(1, 15)))
    for number, (age, symptom, days) in enumerate(rng.sample(histories, count), 1):
        others = [item for item in symptoms if item != symptom]
        second, third, unmentioned = rng.sample(others, 3)
        duration = "1 day" if days == 1 else f"{days} days"

        is_denied = rng.choice([True, False])
        if ood:
            finding = "Absent" if is_denied else "Present"
            source = (
                f"Age {age}. Presenting concern: {symptom}. Duration: {duration}. "
                f"Also present: {second}. {finding}: {third}."
            )
        else:
            verb = "deny" if is_denied else "report"
            source = (
                f"The {age}-year-old reports {symptom} for {duration}. "
                f"They also report {second}. They {verb} {third}."
            )

        yield {
            "patient_id": f"{prefix}-{number:04d}",
            "source": source,
            "symptom": symptom,
            "duration": duration,
            "second": second,
            "third": third,
            "is_denied": is_denied,
            "ood": ood,
            "unmentioned": unmentioned,
        }
