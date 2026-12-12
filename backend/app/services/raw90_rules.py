"""Production constants transcribed from the frozen 4C.2-v1 and 4D.1 manifests."""

from typing import Literal

HybridPolicy = Literal["raw_90", "legacy"]

LABEL_RULE_VERSION = "4C.2-v1"
LABEL_RULE_SHA256 = "a856cef8fe2b51b318340c0bb35db3f2d49d6711b2d4a2d02e082b7e2a4f8963"
POLICY_SHA256 = "59c8e1a07291d7de53901aa5f374c4c1910cddeb1b16d6c17c7366457d1c8893"
MIN_RAW_MSP = 0.90
ENERGY_THRESHOLD = 4.639540178681511


EXTRA_ALIASES = {'cig koftesi': 'cig_kofte',
 'fried anchovies': 'hamsi',
 'stuffed grape leaves': 'yaprak_sarma',
 'stuffed vine leaves': 'yaprak_sarma',
 'turk lokum': 'lokum',
 'turkish delight': 'lokum',
 'yaprak dolma': 'yaprak_sarma',
 'yaprak dolmasi': 'yaprak_sarma'}

AMBIGUOUS_TERMS = frozenset(('balik',
 'beans',
 'dolma',
 'dolmasi',
 'dumplings',
 'etli dolma',
 'etli sarma',
 'fasulye',
 'fried fish',
 'kofte',
 'meatballs',
 'pilaf',
 'pilav',
 'sarma',
 'sarmasi',
 'stuffed peppers',
 'yaprak',
 'zeytinyagli dolma',
 'zeytinyagli sarma'))

GENERIC_TERMS = frozenset(('cesitli turk tatlilari',
 'citir citir yemek',
 'corba',
 'dessert',
 'dish',
 'et',
 'et yemegi',
 'food',
 'fried potatoes',
 'hamur isi',
 'icecek',
 'kahvalti',
 'kahvaltilik',
 'kizartma',
 'meal',
 'meksika yemegi',
 'meze',
 'mixed food',
 'porsiyon',
 'salata',
 'sebze',
 'sebze yemegi',
 'serbetli tatli',
 'sote',
 'sutlu tatli',
 'tabak',
 'tatli',
 'turk yemegi',
 'turk yemekleri',
 'turkish dish',
 'turkish food',
 'vegetable dish',
 'yemek',
 'yiyecek',
 'zeytinyagli',
 'zeytinyagli yemek'))

OUTSIDE_TERMS = frozenset(('bagel',
 'caesar salad',
 'caesar salatasi',
 'french fries',
 'hamburger',
 'hot dog',
 'kabak dolmasi',
 'kopekbaligi',
 'lasagna',
 'lasagne',
 'lazanya',
 'patates kizartmasi',
 'pepperoni pizza',
 'pepperoni pizzasi',
 'pide',
 'pizza',
 'pretzel',
 'risotto',
 'sardinya',
 'sezar salatasi',
 'sosisli ekmek',
 'spaghetti alla carbonara',
 'spaghetti bolognese',
 'sushi',
 'sutlac',
 'taco',
 'tacos',
 'tortellini',
 'waffle',
 'waffles'))

ALTERNATIVES = frozenset(("or", "veya", "olabilir", "muhtemelen", "belki", "sanırım", "gibi", "gibidir", "benzeri"))
LIST_TOKENS = frozenset(("and", "ve"))
