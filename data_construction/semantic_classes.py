"""The 23 semantic classes: 3D-FRONT's raw category ids folded into one label set.

The raw taxonomy (BlenderProc's 3D_front_mapping.csv, ids 0-98) mixes furniture with
structural surfaces, construction mesh types and placeholder buckets; FOLD maps every raw id
to one of the 23 classes, and unlisted ids fold to `other`. conf/semantic_classes.json holds
the same fold as a 256-entry lookup table together with the class names, the ids ignored by
the semantic loss and the class colours used for visualisation.

  python -m data_construction.semantic_classes --check   # json lut == FOLD
"""
import argparse
import json
import os

import numpy as np

CLASSES_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "conf", "semantic_classes.json")

# raw 3D-FRONT category id -> class name
FOLD = {
    0: "void",
    # ---- structural surfaces ----
    51: "floor", 79: "floor",
    30: "ceiling", 1: "ceiling", 52: "ceiling", 37: "ceiling",
    31: "ceiling",
    40: "wall", 49: "wall", 93: "wall", 95: "wall", 75: "wall",
    85: "wall", 54: "wall", 97: "wall", 38: "wall", 21: "wall",
    98: "door", 58: "window", 44: "window",
    64: "stair",
    4: "structure", 5: "structure", 13: "structure", 24: "structure",
    27: "structure", 39: "structure", 60: "structure", 63: "structure",
    73: "structure", 82: "structure", 7: "structure",
    # ---- seating ----
    46: "sofa", 9: "sofa", 10: "sofa", 18: "sofa", 89: "sofa", 96: "sofa",
    50: "chair", 14: "chair", 16: "chair", 71: "chair", 78: "chair", 83: "chair",
    25: "stool", 35: "stool", 94: "stool",
    # ---- sleeping ----
    17: "bed", 20: "bed", 67: "bed", 70: "bed", 87: "bed", 88: "bed",
    # ---- surfaces you put things on ----
    36: "table", 3: "table", 12: "table", 68: "table", 72: "table", 80: "table",
    81: "desk",
    # ---- storage ----
    48: "cabinet", 2: "cabinet", 6: "cabinet", 22: "cabinet", 23: "cabinet",
    28: "cabinet", 47: "cabinet", 55: "cabinet", 56: "cabinet", 69: "cabinet",
    76: "cabinet",
    74: "shelf", 91: "shelf",
    84: "wardrobe",
    # ---- fixtures and objects ----
    19: "lamp", 8: "lamp", 32: "lamp", 33: "lamp",
    11: "appliance", 34: "appliance", 65: "appliance", 86: "appliance",
    41: "sanitary", 42: "sanitary",
    29: "decor", 59: "decor", 61: "decor", 92: "decor",
    45: "furniture_other", 66: "furniture_other", 90: "furniture_other",
    # ---- placeholder buckets in the source taxonomy ----
    15: "other", 26: "other", 43: "other", 53: "other", 57: "other",
    62: "other", 77: "other",
}
LABELS = ["void", "floor", "ceiling", "wall", "door", "window", "stair", "structure",
          "sofa", "chair", "stool", "bed", "table", "desk", "cabinet", "shelf",
          "wardrobe", "lamp", "appliance", "sanitary", "decor", "furniture_other", "other"]
L2I = {n: i for i, n in enumerate(LABELS)}


def build_lut():
    lut = np.zeros(256, dtype=np.uint8)
    for rid, name in FOLD.items():
        lut[rid] = L2I[name]
    lut[[i for i in range(99) if i not in FOLD]] = L2I["other"]
    return lut


def fold_array(raw):
    """raw 3D-FRONT category ids -> class ids (uint8)."""
    return build_lut()[np.asarray(raw, dtype=np.uint8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify that conf/semantic_classes.json matches FOLD")
    args = ap.parse_args()
    if args.check:
        with open(CLASSES_JSON) as f:
            meta = json.load(f)
        assert meta["labels"] == LABELS, "class names differ"
        assert np.array_equal(np.asarray(meta["lut"]), build_lut().astype(np.int64)), "lut differs"
        assert len(meta["colors"]) == len(LABELS), "one colour per class"
        print(f"ok: {len(LABELS)} classes over {len(FOLD)} raw ids, "
              f"ignored {[LABELS[i] for i in meta['ignore_class_ids']]}")


if __name__ == "__main__":
    main()
