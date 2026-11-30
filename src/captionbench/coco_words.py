"""Map caption words to the 80 COCO detector classes, in the manner of CHAIR.

CHAIR (Rohrbach et al., EMNLP 2018) counts an object word in a caption as
hallucinated when the image's annotations do not contain that object. It maps
words to the 80 COCO classes with a synonym list. This module holds our own
synonym list for Flickr8k captions. It is not a copy of the CHAIR file.

Rules:

* Two-word phrases are matched first ("hot dog", "teddy bear", "dirt bike"),
  and their words are then not matched again on their own.
* Only nouns that name the object without doubt are listed. Words with a
  common second meaning in Flickr8k captions stay out: "orange" (a color),
  "glass" (a window), "tie" (a verb), "mouse", "bat", "plant", "board", "bag",
  "glove" alone, "remote" alone, and "table" alone.
* Sport names stay out ("football", "baseball", "basketball"), because
  "football player" names a person and a game, not a ball. "ski" stays out for
  the same reason ("ski slope"). Some phrases map to no class ("jet ski").
* Plurals are listed in full. No stemmer runs, so the mapping is exact and
  can be read in one place.

``class_mentions(text)`` returns the set of COCO class names that a caption
names. Use the same function for captions and for the reference captions.
"""

import re

PHRASES = {
    "hot dog": "hot dog", "hot dogs": "hot dog", "teddy bear": "teddy bear", "teddy bears": "teddy bear",
    "fire hydrant": "fire hydrant", "fire hydrants": "fire hydrant", "stop sign": "stop sign",
    "parking meter": "parking meter", "traffic light": "traffic light", "traffic lights": "traffic light",
    "baseball bat": "baseball bat", "baseball glove": "baseball glove", "baseball mitt": "baseball glove",
    "tennis racket": "tennis racket", "tennis racquet": "tennis racket", "wine glass": "wine glass",
    "wine glasses": "wine glass", "cell phone": "cell phone", "cell phones": "cell phone",
    "mobile phone": "cell phone", "dining table": "dining table", "picnic table": "dining table",
    "potted plant": "potted plant", "hair dryer": "hair drier", "hair drier": "hair drier",
    "dirt bike": "motorcycle", "dirt bikes": "motorcycle", "motor bike": "motorcycle",
    "four wheeler": "motorcycle", "sports ball": "sports ball", "soccer ball": "sports ball",
    "tennis ball": "sports ball", "beach ball": "sports ball", "golf ball": "sports ball",
    "remote control": "remote", "computer mouse": "mouse", "ski pole": "skis", "ski poles": "skis",
    "pit bull": "dog", "pit bulls": "dog", "german shepherd": "dog", "german shepherds": "dog",
    "sheep dog": "dog", "sheep dogs": "dog",
    # Phrases that contain a listed word but name no COCO object. They are consumed and count as nothing.
    "jet ski": None, "jet skis": None, "ski slope": None, "ski slopes": None, "ski lift": None,
    "ski jacket": None, "bike path": None, "bike trail": None, "train tracks": None, "train track": None,
}

WORDS = {
    "person": ["person", "persons", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls",
               "child", "children", "kid", "kids", "baby", "babies", "toddler", "toddlers", "guy", "guys", "lady",
               "ladies", "player", "players", "skier", "skiers", "surfer", "surfers", "skateboarder",
               "skateboarders", "snowboarder", "snowboarders", "biker", "bikers", "cyclist", "cyclists", "rider",
               "riders", "climber", "climbers", "swimmer", "swimmers", "runner", "runners", "dancer", "dancers",
               "crowd", "teenager", "teenagers", "teen", "teens", "adult", "adults", "infant", "father", "mother",
               "dad", "mom", "son", "daughter", "brother", "sister", "gentleman", "youth", "worker", "workers",
               "spectators", "spectator", "athlete", "athletes", "hiker", "hikers", "wrestler", "wrestlers",
               "footballer", "footballers", "musician", "musicians", "performer", "performers", "cowboy", "cowboys"],
    "bicycle": ["bicycle", "bicycles", "bike", "bikes"],
    "car": ["car", "cars", "taxi", "taxis", "jeep", "jeeps", "suv"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes", "moped", "mopeds", "scooter", "scooters"],
    "airplane": ["airplane", "airplanes", "plane", "planes", "jet", "jets", "aircraft"],
    "bus": ["bus", "buses", "busses"],
    "train": ["train", "trains", "locomotive"],
    "truck": ["truck", "trucks"],
    "boat": ["boat", "boats", "ship", "ships", "canoe", "canoes", "kayak", "kayaks", "raft", "rafts", "sailboat",
             "sailboats", "yacht", "yachts"],
    "bench": ["bench", "benches"],
    "bird": ["bird", "birds", "duck", "ducks", "goose", "geese", "seagull", "seagulls", "pigeon", "pigeons",
             "parrot", "parrots", "chicken", "chickens", "swan", "swans", "hawk", "eagle", "pelican", "pelicans"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty"],
    "dog": ["dog", "dogs", "puppy", "puppies", "pup", "pups", "terrier", "terriers", "poodle", "poodles",
            "retriever", "retrievers", "collie", "collies", "dachshund", "beagle", "beagles", "greyhound",
            "greyhounds", "labrador", "labradors", "husky", "huskies", "pitbull", "pitbulls", "spaniel", "spaniels",
            "chihuahua", "sheepdog", "sheepdogs"],
    "horse": ["horse", "horses", "pony", "ponies", "foal"],
    "sheep": ["sheep", "lamb", "lambs"],
    "cow": ["cow", "cows", "cattle", "bull", "bulls", "calf", "calves", "ox", "oxen"],
    "elephant": ["elephant", "elephants"],
    "bear": ["bear", "bears"],
    "zebra": ["zebra", "zebras"],
    "giraffe": ["giraffe", "giraffes"],
    "backpack": ["backpack", "backpacks", "rucksack"],
    "umbrella": ["umbrella", "umbrellas", "parasol"],
    "handbag": ["handbag", "handbags", "purse", "purses"],
    "suitcase": ["suitcase", "suitcases", "luggage"],
    "frisbee": ["frisbee", "frisbees"],
    "skis": ["skis"],
    "snowboard": ["snowboard", "snowboards"],
    "sports ball": ["ball", "balls", "soccerball", "soccerballs"],
    "kite": ["kite", "kites"],
    "skateboard": ["skateboard", "skateboards"],
    "surfboard": ["surfboard", "surfboards"],
    "bottle": ["bottle", "bottles"],
    "cup": ["cup", "cups", "mug", "mugs"],
    "fork": ["fork", "forks"],
    "knife": ["knife", "knives"],
    "spoon": ["spoon", "spoons"],
    "bowl": ["bowl", "bowls"],
    "banana": ["banana", "bananas"],
    "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwiches"],
    "orange": ["oranges"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot", "carrots"],
    "pizza": ["pizza", "pizzas"],
    "donut": ["donut", "donuts", "doughnut", "doughnuts"],
    "cake": ["cake", "cakes", "cupcake", "cupcakes"],
    "chair": ["chair", "chairs", "stool", "stools"],
    "couch": ["couch", "couches", "sofa", "sofas"],
    "bed": ["bed", "beds"],
    "toilet": ["toilet", "toilets"],
    "tv": ["tv", "tvs", "television", "televisions"],
    "laptop": ["laptop", "laptops"],
    "keyboard": ["keyboard", "keyboards"],
    "cell phone": ["cellphone", "cellphones", "phone", "phones", "smartphone"],
    "microwave": ["microwave", "microwaves"],
    "oven": ["oven", "ovens", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink", "sinks"],
    "refrigerator": ["refrigerator", "refrigerators", "fridge", "fridges"],
    "book": ["book", "books"],
    "clock": ["clock", "clocks"],
    "vase": ["vase", "vases"],
    "scissors": ["scissors"],
    "toothbrush": ["toothbrush", "toothbrushes"],
}

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

WORD_TO_CLASS = {word: name for name, words in WORDS.items() for word in words}
_TOKEN = re.compile(r"[a-z]+")


def _check_tables():
    names = set(COCO_CLASSES)
    if len(names) != 80:
        raise AssertionError("COCO_CLASSES must hold the 80 detector classes")
    bad = ({name for name in WORDS if name not in names}
           | {name for name in PHRASES.values() if name is not None and name not in names})
    if bad:
        raise AssertionError(f"Unknown classes in the synonym tables: {sorted(bad)}")
    repeated = [word for word in WORD_TO_CLASS if sum(word in words for words in WORDS.values()) > 1]
    if repeated:
        raise AssertionError(f"Words mapped to more than one class: {repeated}")


_check_tables()


def class_mentions(text):
    """Return the set of COCO class names that ``text`` names."""
    tokens = _TOKEN.findall(text.lower())
    found, index = set(), 0
    while index < len(tokens):
        pair = " ".join(tokens[index:index + 2])
        if index + 1 < len(tokens) and pair in PHRASES:
            if PHRASES[pair] is not None:
                found.add(PHRASES[pair])
            index += 2
            continue
        if tokens[index] in WORD_TO_CLASS:
            found.add(WORD_TO_CLASS[tokens[index]])
        index += 1
    return found


__all__ = ["COCO_CLASSES", "PHRASES", "WORDS", "WORD_TO_CLASS", "class_mentions"]
