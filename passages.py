# passages.py
# READING_TEXT : the English text the learner READS (with punctuation; copy it into the app's passages file).
# PASSAGES : the same words with NO punctuation, lowercase. The recognizer splits this on spaces and
#            looks each word up in the model's vocabulary, so punctuation here causes warnings.
# GLOSSES  : the signs the learner must SIGN, in ASL order. This is what gets scored.
#            Every gloss word MUST be one of the model's 232 signs (see the check at the bottom).
#            DRAFT: an ASL teacher / Deaf educator must confirm every gloss before the study.
# ALTERNATES: other model words that are also accepted for a gloss sign (see compare.py).
#            Only add an entry when an ASL teacher confirms the two signs are acceptable variants.
READING_TEXT = {
    1: "Morning. Boy wake. Bath. Shirt, jeans, shoe. Go outside.",
    2: "Yesterday girl look bird. Bird on tree. Girl listen bird. Girl happy.",
    3: "Night. Moon high. Many cloud. Rain. Mom say sleep. Boy go bed.",
    4: "Grandma have farm. Cow, pig, horse, duck, hen. Grandpa give milk. Child drink milk. Happy.",
    5: "Boy hungry. Look refrigerator. Find pizza, milk. Boy like pizza. Finish. Drink water.",
    6: "Girl sick. Head hot. Mom say stay home. Mom give water. Girl sleep. Tomorrow girl fine.",
    7: "Yesterday boy read story. Story have pig, wolf. Wolf mad. Pig hide. Wolf go. Pig happy.",
    8: "Morning snow. Child have jacket, hat, mitten. Go outside. Jump. Snow wet. Go home. Mom give chocolate.",
    9: "Where cat? Cat table. Why cat there? Cat hungry. Boy give food. Cat happy.",
    10: "Room dirty. Toy on bed. Garbage on table. Mom say clean. Boy clean room. Now room clean. Mom happy. Thankyou.",
}

import re
PASSAGES = {k: " ".join(re.findall(r"[a-z]+", v.lower())) for k, v in READING_TEXT.items()}

GLOSSES = {
    1: "MORNING BOY WAKE BATH SHIRT JEANS SHOE GO OUTSIDE".split(),
    2: "YESTERDAY GIRL LOOK BIRD TREE BIRD ON GIRL LISTEN BIRD GIRL HAPPY".split(),
    3: "NIGHT MOON HIGH CLOUD MANY RAIN MOM SAY SLEEP BOY GO BED".split(),
    4: "GRANDMA FARM HAVE COW PIG HORSE DUCK HEN GRANDPA GIVE MILK CHILD DRINK MILK HAPPY".split(),
    5: "BOY HUNGRY LOOK REFRIGERATOR FIND PIZZA MILK BOY LIKE PIZZA FINISH DRINK WATER".split(),
    6: "GIRL SICK HEAD HOT MOM SAY STAY HOME MOM GIVE WATER GIRL SLEEP TOMORROW GIRL FINE".split(),
    7: "YESTERDAY BOY READ STORY STORY HAVE PIG WOLF WOLF MAD PIG HIDE WOLF GO PIG HAPPY".split(),
    8: "MORNING SNOW CHILD HAVE JACKET HAT MITTEN GO OUTSIDE JUMP SNOW WET GO HOME MOM GIVE CHOCOLATE".split(),
    9: "CAT WHERE CAT TABLE CAT THERE WHY CAT HUNGRY BOY GIVE FOOD CAT HAPPY".split(),
    10: "ROOM DIRTY BED TOY ON TABLE GARBAGE ON MOM SAY CLEAN BOY CLEAN ROOM NOW ROOM CLEAN MOM HAPPY THANKYOU".split(),
}

# Example (leave empty until confirmed):  ALTERNATES = {"mom": ["mother"], "home": ["house"]}
ALTERNATES = {}