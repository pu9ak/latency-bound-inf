"""Print the fixed Orin experiment order to stdout. No hardware access."""
import csv
import hashlib
import sys

families = {
    "aloha": ["A1", "A2", "A4", "A8", "A12", "A16"],
    "video": ["V1", "V2", "V4", "V8", "V12", "V14", "V16"],
    "robot": ["R0", "R1", "R2", "R3", "R4", "O1"],
    "mixed": ["M1", "M2", "M4"],
}
arms = ["cpu", "gpu", "both", "cpu_math_gpu", "cpu_gpu_math"]


def order(items, key):
    return sorted(items, key=lambda item: hashlib.sha256(f"orin-v2/{key}/{item}".encode()).digest())


references = {"aloha": ["A4"], "video": ["V14"], "robot": ["R1", "R4"]}


def rows():
    for model, groups, conditions in [("pi05", families, arms), ("llama", references, arms[:3])]:
        for block in range(1, 6):
            key = f"{model}/{block}"
            for group in order(groups, key):
                for cell in order(groups[group], f"{key}/{group}"):
                    for arm in order(conditions, f"{key}/{cell}"):
                        yield model, block, group, cell, arm, 60


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "block", "family", "cell", "arm", "seconds"])
    writer.writerows(rows())
