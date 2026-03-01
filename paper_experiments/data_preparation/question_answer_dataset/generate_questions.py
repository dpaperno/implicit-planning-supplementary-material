#!/usr/bin/env python3
"""
Generate question-answer dataset with diverse nouns and questions.
Similar structure to rhyme_families.json but for Q&A instead of rhyming.
"""

import json
import os

# Nouns starting with vowels (50 diverse, common nouns)
VOWEL_NOUNS = [
    "apple", "elephant", "ocean", "umbrella", "island",
    "engine", "artist", "eagle", "office", "ink",
    "envelope", "anchor", "oven", "iguana", "airport",
    "eye", "ear", "arm", "egg", "owl",
    "onion", "orange", "ant", "arrow", "idea",
    "answer", "energy", "emotion", "earth", "ice",
    "iron", "uncle", "author", "actor", "athlete",
    "engineer", "entrance", "exit", "elevator", "album",
    "error", "effort", "event", "evidence", "opinion",
    "oak", "otter", "octopus", "eel", "infant"
]

# Nouns starting with consonants (50 diverse, common nouns)
CONSONANT_NOUNS = [
    "car", "dog", "book", "tree", "house",
    "water", "mountain", "river", "star", "moon",
    "sun", "door", "window", "table", "chair",
    "phone", "computer", "pencil", "paper", "school",
    "hospital", "doctor", "teacher", "student", "child",
    "parent", "friend", "city", "country", "brain",
    "heart", "hand", "foot", "head", "nose",
    "mouth", "face", "road", "bridge", "garden",
    "forest", "desert", "beach", "lake", "cloud",
    "rain", "snow", "wind", "fire", "stone"
]

# Question templates for different types
QUESTION_TEMPLATES = {
    # Factual/Knowledge questions
    "factual": [
        "What is the {property} called?",
        "What do you call {description}?",
        "What {action} {subject}?",
        "What is {specific_description}?",
    ],
    # Definitional questions
    "definitional": [
        "What is {article} {description}?",
        "What word describes {description}?",
        "What is the term for {description}?",
    ],
    # Descriptive questions
    "descriptive": [
        "What has {property}?",
        "What can {action}?",
        "What is {location}?",
    ],
    # Contextual questions
    "contextual": [
        "What would you {action}?",
        "What might you find {location}?",
        "What is used for {purpose}?",
    ]
}

# Specific questions for each noun (10 diverse questions per noun)
NOUN_QUESTIONS = {
    # Vowel nouns
    "apple": [
        "What fruit keeps the doctor away?",
        "What red or green fruit grows on trees?",
        "What crunchy fruit is often used in pies?",
        "What fruit did Eve give to Adam?",
        "What is a common fruit with seeds in its core?",
        "What fruit is associated with Isaac Newton?",
        "What round fruit comes in varieties like Granny Smith and Fuji?",
        "What fruit is often given to teachers?",
        "What is the most popular fruit in the United States?",
        "What fruit is the main ingredient in cider?"
    ],
    "elephant": [
        "What is the largest land animal?",
        "What animal has a long trunk?",
        "What animal never forgets?",
        "What gray animal has large ears?",
        "What animal uses its trunk to spray water?",
        "What is the heaviest land mammal?",
        "What animal has tusks made of ivory?",
        "What animal is known for its excellent memory?",
        "What large mammal lives in Africa and Asia?",
        "What animal has the longest pregnancy of any mammal?"
    ],
    "ocean": [
        "What covers most of Earth's surface?",
        "What is a large body of salt water?",
        "What contains most of Earth's water?",
        "Where do whales live?",
        "What is larger than a sea?",
        "What is the Atlantic an example of?",
        "What body of water has waves and tides?",
        "Where would you find coral reefs?",
        "What contains about 97% of Earth's water?",
        "What is the Pacific an example of?"
    ],
    "umbrella": [
        "What protects you from rain?",
        "What can you open when it rains?",
        "What portable shelter keeps you dry?",
        "What has a canopy and a handle?",
        "What do you carry in the rain?",
        "What folds up when not in use?",
        "What is used for protection from rain and sun?",
        "What is Mary Poppins famous for flying with?",
        "What item is bad luck to open indoors?",
        "What has ribs and a curved handle?"
    ],
    "island": [
        "What is land surrounded by water?",
        "What is smaller than a continent?",
        "What is Hawaii an example of?",
        "What is completely surrounded by water?",
        "What geographical feature is isolated by water?",
        "What did Robinson Crusoe live on?",
        "What is a piece of land in the ocean?",
        "What is formed by volcanic activity in the ocean?",
        "What is Manhattan an example of?",
        "What is a body of land smaller than a continent?"
    ],
    "engine": [
        "What makes a car move?",
        "What converts fuel into motion?",
        "What is the motor of a vehicle?",
        "What powers a car?",
        "What burns fuel to create power?",
        "What is under the hood of a car?",
        "What mechanical device produces power?",
        "What drives machinery in vehicles?",
        "What is the heart of a car?",
        "What mechanism converts energy into mechanical work?"
    ],
    "artist": [
        "Who creates paintings?",
        "Who works with canvas and paint?",
        "Who creates visual art?",
        "What profession involves creating art?",
        "Who paints masterpieces?",
        "Who was Pablo Picasso?",
        "Who creates works of art?",
        "Who might work in a studio?",
        "Who expresses creativity through visual media?",
        "What do you call someone who paints or sculpts?"
    ],
    "eagle": [
        "What is America's national bird?",
        "What large bird of prey has excellent vision?",
        "What bird is known for its sharp eyesight?",
        "What bird appears on the US currency?",
        "What powerful bird hunts fish?",
        "What bird symbolizes freedom in America?",
        "What large raptor builds nests called aeries?",
        "What bird can see prey from miles away?",
        "What bird is featured on the US Great Seal?",
        "What predatory bird soars at high altitudes?"
    ],
    "office": [
        "Where do people work at desks?",
        "What is a workplace with computers and desks?",
        "Where do white-collar workers typically work?",
        "What room is used for professional work?",
        "Where might you find cubicles?",
        "What building space is used for administrative work?",
        "Where do managers have meetings?",
        "What workplace has conference rooms?",
        "Where do people do paperwork?",
        "What is a professional workspace called?"
    ],
    "ink": [
        "What liquid is used in pens?",
        "What substance is used for writing?",
        "What comes out of a pen?",
        "What is used in printing?",
        "What liquid do squids spray?",
        "What fills a pen cartridge?",
        "What is used to create printed text?",
        "What pigmented liquid is used for writing?",
        "What does a printer use to create images?",
        "What colored liquid is used in tattoos?"
    ],
    "envelope": [
        "What holds a letter?",
        "What do you put a stamp on?",
        "What paper container is used for mail?",
        "What do you seal before mailing?",
        "What protects a letter during delivery?",
        "What has a flap that you lick?",
        "What paper pocket contains correspondence?",
        "What do you address before mailing?",
        "What rectangular paper holder is used for letters?",
        "What do you put in a mailbox?"
    ],
    "anchor": [
        "What keeps a boat in place?",
        "What heavy object is dropped to the ocean floor?",
        "What prevents a ship from drifting?",
        "What nautical device secures a vessel?",
        "What is lowered from a ship to hold it steady?",
        "What metal weight keeps ships from moving?",
        "What hooks into the seafloor to stabilize a boat?",
        "What maritime equipment prevents drifting?",
        "What heavy tool is used to moor a ship?",
        "What ship equipment has a chain attached?"
    ],
    "oven": [
        "What kitchen appliance bakes food?",
        "Where do you bake a cake?",
        "What appliance heats food using enclosed heat?",
        "Where do you cook a turkey?",
        "What kitchen device is used for roasting?",
        "What appliance has a temperature dial?",
        "Where do you bake bread?",
        "What heated compartment is used for cooking?",
        "What appliance do you preheat?",
        "What kitchen appliance has racks inside?"
    ],
    "iguana": [
        "What is a large tropical lizard?",
        "What green reptile is often kept as a pet?",
        "What lizard has a dewlap under its chin?",
        "What scaly reptile lives in trees?",
        "What herbivorous lizard is native to Central America?",
        "What reptile has a row of spines along its back?",
        "What large lizard can be green or brown?",
        "What cold-blooded reptile basks in the sun?",
        "What arboreal lizard eats plants?",
        "What reptile can drop its tail to escape predators?"
    ],
    "airport": [
        "Where do planes take off and land?",
        "Where do you go to catch a flight?",
        "What has runways and terminals?",
        "Where do travelers check their luggage?",
        "What facility handles air traffic?",
        "Where do you go through security before flying?",
        "What transportation hub serves aircraft?",
        "Where are boarding gates located?",
        "What facility has control towers?",
        "Where do international flights depart from?"
    ],
    "eye": [
        "What organ is used for seeing?",
        "What has an iris and pupil?",
        "What body part lets you see?",
        "What sensory organ detects light?",
        "What organ is protected by eyelids?",
        "What comes in colors like blue, brown, and green?",
        "What organ focuses light on the retina?",
        "What do you blink?",
        "What organ allows vision?",
        "What has a lens and a cornea?"
    ],
    "ear": [
        "What organ is used for hearing?",
        "What body part detects sound?",
        "What has an eardrum?",
        "What sensory organ picks up sound waves?",
        "What do you use to listen?",
        "What organ contains the cochlea?",
        "What body part helps with balance?",
        "What has a lobe?",
        "What organ can be pierced for jewelry?",
        "What collects sound vibrations?"
    ],
    "arm": [
        "What connects your shoulder to your hand?",
        "What limb has an elbow?",
        "What do you use to carry things?",
        "What body part extends from the shoulder?",
        "What limb do you bend at the elbow?",
        "What has a bicep and tricep?",
        "What upper limb ends in a hand?",
        "What do you use to hug someone?",
        "What appendage connects to the shoulder socket?",
        "What limb do you flex to show muscles?"
    ],
    "egg": [
        "What comes from a chicken?",
        "What has a yolk and white?",
        "What oval food has a shell?",
        "What is laid by birds?",
        "What breakfast food can be scrambled?",
        "What hatches into a chick?",
        "What fragile food is protected by a shell?",
        "What do you crack to make an omelet?",
        "What is rich in protein and laid by hens?",
        "What Easter symbol is often decorated?"
    ],
    "owl": [
        "What bird is active at night?",
        "What nocturnal bird hoots?",
        "What bird is associated with wisdom?",
        "What bird can turn its head 270 degrees?",
        "What predatory bird hunts at night?",
        "What bird has large eyes for night vision?",
        "What silent flyer catches mice?",
        "What bird is a symbol of knowledge?",
        "What nocturnal raptor has a facial disk?",
        "What bird is Harry Potter's pet Hedwig?"
    ],
    "onion": [
        "What vegetable makes you cry when cutting?",
        "What layered vegetable has a strong smell?",
        "What bulb vegetable is used in cooking?",
        "What vegetable has layers like rings?",
        "What pungent vegetable is used in many dishes?",
        "What vegetable releases sulfur compounds when cut?",
        "What cooking ingredient comes in red, white, and yellow?",
        "What vegetable is a key ingredient in French onion soup?",
        "What bulbous vegetable has a papery skin?",
        "What aromatic vegetable is chopped for cooking?"
    ],
    "orange": [
        "What citrus fruit is the color of its name?",
        "What fruit is high in vitamin C?",
        "What round citrus fruit has segments?",
        "What fruit has a peel you remove?",
        "What is used to make juice at breakfast?",
        "What citrus fruit grows on trees in Florida?",
        "What fruit has a name that's also a color?",
        "What spherical fruit is sweet and tangy?",
        "What vitamin C-rich fruit prevents scurvy?",
        "What fruit has varieties like navel and blood?"
    ],
    "ant": [
        "What insect lives in colonies?",
        "What tiny insect works in organized groups?",
        "What bug can carry many times its weight?",
        "What small insect builds anthills?",
        "What six-legged insect is known for being hardworking?",
        "What insect has a queen and workers?",
        "What tiny creature lives underground in tunnels?",
        "What insect appears at picnics?",
        "What small bug is incredibly strong for its size?",
        "What social insect forms long trails?"
    ],
    "arrow": [
        "What is shot from a bow?",
        "What pointed projectile is used in archery?",
        "What has a shaft and a pointed tip?",
        "What weapon did Robin Hood use?",
        "What flies through the air toward a target?",
        "What has feathers on one end and a point on the other?",
        "What projectile is notched on a bowstring?",
        "What piercing weapon is used in archery?",
        "What symbol points in a direction?",
        "What is launched by an archer?"
    ],
    "idea": [
        "What is a thought or concept?",
        "What comes from thinking?",
        "What is sparked by creativity?",
        "What is represented by a light bulb?",
        "What do you have when you think of something new?",
        "What is a mental conception?",
        "What can be brilliant or terrible?",
        "What is the result of brainstorming?",
        "What innovation starts with?",
        "What is a plan or suggestion?"
    ],
    "answer": [
        "What is the solution to a question?",
        "What comes after a question?",
        "What do you give in response?",
        "What is the opposite of a question?",
        "What do you find when you solve a problem?",
        "What is a reply to an inquiry?",
        "What do students write on tests?",
        "What is the result of solving a puzzle?",
        "What is provided in response to a query?",
        "What do you raise your hand to give?"
    ],
    "energy": [
        "What is the capacity to do work?",
        "What powers machines?",
        "What comes from food and fuels?",
        "What is conserved according to physics?",
        "What do solar panels collect?",
        "What is measured in joules?",
        "What do batteries store?",
        "What is needed to make things move?",
        "What is released in chemical reactions?",
        "What is kinetic or potential?"
    ],
    "emotion": [
        "What is a feeling?",
        "What includes happiness, sadness, and anger?",
        "What is processed by the limbic system?",
        "What do you express through facial expressions?",
        "What is joy an example of?",
        "What is an affective state of consciousness?",
        "What can be positive or negative?",
        "What do you feel in your heart?",
        "What drives human behavior?",
        "What is regulated by brain chemistry?"
    ],
    "earth": [
        "What planet do we live on?",
        "What is the third planet from the sun?",
        "What planet has one moon?",
        "What is our home planet?",
        "What planet is mostly covered in water?",
        "What is the only known planet with life?",
        "What planet has an atmosphere with oxygen?",
        "What is the fifth largest planet?",
        "What planet is also called the Blue Planet?",
        "What celestial body do we inhabit?"
    ],
    "ice": [
        "What is frozen water?",
        "What floats in your drink?",
        "What forms when water freezes?",
        "What is water in its solid state?",
        "What melts at 0 degrees Celsius?",
        "What do you skate on?",
        "What is slippery when frozen?",
        "What forms on lakes in winter?",
        "What do glaciers consist of?",
        "What keeps drinks cold?"
    ],
    "iron": [
        "What metal is used to make steel?",
        "What element has the symbol Fe?",
        "What metal is found in blood?",
        "What do you press clothes with?",
        "What metal rusts?",
        "What is the most common element on Earth?",
        "What metal is attracted to magnets?",
        "What element is essential for hemoglobin?",
        "What metal is extracted from ore?",
        "What do blacksmiths work with?"
    ],
    "uncle": [
        "Who is your parent's brother?",
        "Who is your aunt's husband?",
        "What male relative is not your father?",
        "Who is your cousin's father?",
        "What do you call your mom or dad's brother?",
        "Who is married to your aunt?",
        "What male family member is one generation up?",
        "Who is your sibling's son's uncle?",
        "What is the brother of your parent?",
        "Who might be called Uncle Sam?"
    ],
    "author": [
        "Who writes books?",
        "Who creates novels?",
        "Who was Shakespeare?",
        "Who pens literature?",
        "What profession involves writing stories?",
        "Who composes written works?",
        "Who gets published by publishers?",
        "Who creates fiction or non-fiction?",
        "What do you call someone who writes professionally?",
        "Who has their name on a book cover?"
    ],
    "actor": [
        "Who performs in movies?",
        "Who plays characters on stage?",
        "Who was Marlon Brando?",
        "Who acts in plays?",
        "What profession involves performing roles?",
        "Who works in theater or film?",
        "Who memorizes scripts?",
        "Who performs for audiences?",
        "What do you call someone who performs in dramas?",
        "Who wins Oscars for performances?"
    ],
    "athlete": [
        "Who competes in sports?",
        "Who trains for physical competition?",
        "Who participates in the Olympics?",
        "Who plays professional sports?",
        "What do you call someone who excels at sports?",
        "Who is physically fit and competitive?",
        "Who represents their country in games?",
        "Who breaks sports records?",
        "What profession involves physical competition?",
        "Who might win gold medals?"
    ],
    "engineer": [
        "Who designs bridges?",
        "Who applies science to build things?",
        "Who creates technical solutions?",
        "What profession involves designing systems?",
        "Who builds machines and structures?",
        "Who uses math and physics professionally?",
        "Who designs roads and buildings?",
        "What do you call someone with a technical degree?",
        "Who solves problems with technology?",
        "Who designs and builds infrastructure?"
    ],
    "entrance": [
        "What is the way in?",
        "What is the opposite of exit?",
        "What do you use to enter a building?",
        "What is the doorway to a place?",
        "What allows access to a building?",
        "What is the opening you walk through?",
        "What is marked by a welcome mat?",
        "What is the front door?",
        "What portal do you use to enter?",
        "What gives entry to a space?"
    ],
    "exit": [
        "What is the way out?",
        "What is the opposite of entrance?",
        "What do you use to leave a building?",
        "What is marked in green during emergencies?",
        "What allows you to depart?",
        "What do you take in an emergency?",
        "What sign shows the way out?",
        "What is used to evacuate?",
        "What portal do you use to leave?",
        "What is an egress?"
    ],
    "elevator": [
        "What takes you between floors?",
        "What mechanical device moves vertically in buildings?",
        "What do you ride up and down in?",
        "What has buttons for different floors?",
        "What is an alternative to stairs?",
        "What lifts people in tall buildings?",
        "What vertical transport has doors that close?",
        "What device uses cables to move between levels?",
        "What plays music while moving between floors?",
        "What is a lift in British English?"
    ],
    "album": [
        "What is a collection of songs?",
        "What do musicians release?",
        "What contains multiple tracks?",
        "What is a music compilation?",
        "What do you buy at a record store?",
        "What has about 10-15 songs?",
        "What musical work has multiple songs?",
        "What is released by bands?",
        "What can be downloaded or streamed?",
        "What book holds photographs?"
    ],
    "error": [
        "What is a mistake?",
        "What happens when something goes wrong?",
        "What do you make when you're incorrect?",
        "What is a fault or inaccuracy?",
        "What do computers display as messages?",
        "What is deviation from correctness?",
        "What is something done incorrectly?",
        "What do you try to avoid making?",
        "What is a blunder?",
        "What is human to make?"
    ],
    "effort": [
        "What is the energy you put into something?",
        "What is required to accomplish tasks?",
        "What do you exert when working hard?",
        "What is physical or mental exertion?",
        "What determines how hard you try?",
        "What is needed to succeed?",
        "What is the attempt to do something?",
        "What is measured by how hard you work?",
        "What do you put forth when trying?",
        "What is required for achievement?"
    ],
    "event": [
        "What is a happening or occurrence?",
        "What is a scheduled occasion?",
        "What do you attend or participate in?",
        "What is a significant incident?",
        "What is listed on a calendar?",
        "What is a planned activity?",
        "What happens at a specific time and place?",
        "What is a gathering or celebration?",
        "What is an episode or occasion?",
        "What do you RSVP to?"
    ],
    "evidence": [
        "What proves something is true?",
        "What is presented in court?",
        "What supports a claim?",
        "What do detectives collect?",
        "What indicates that something happened?",
        "What is proof?",
        "What do scientists gather to support theories?",
        "What are facts that demonstrate truth?",
        "What is used to reach conclusions?",
        "What are clues considered as?"
    ],
    "opinion": [
        "What is a personal belief?",
        "What is subjective rather than factual?",
        "What is someone's view or judgment?",
        "What can differ from person to person?",
        "What is not necessarily based on fact?",
        "What is your perspective on something?",
        "What can you agree or disagree with?",
        "What is a point of view?",
        "What is formed by your thoughts?",
        "What is the opposite of fact?"
    ],
    "oak": [
        "What tree produces acorns?",
        "What strong hardwood tree is common?",
        "What tree is a symbol of strength?",
        "What deciduous tree has lobed leaves?",
        "What tree is used for furniture?",
        "What tree species is known for longevity?",
        "What tree is sacred to druids?",
        "What wood is used for barrels?",
        "What tree has rough bark and spreading branches?",
        "What mighty tree starts from an acorn?"
    ],
    "otter": [
        "What playful aquatic mammal eats fish?",
        "What animal uses rocks to crack open shells?",
        "What furry animal lives near rivers?",
        "What mammal floats on its back?",
        "What sleek animal is in the weasel family?",
        "What semi-aquatic animal has webbed feet?",
        "What playful mammal slides down muddy banks?",
        "What animal holds hands while sleeping?",
        "What animal has the densest fur?",
        "What whiskered mammal catches fish?"
    ],
    "octopus": [
        "What sea creature has eight arms?",
        "What marine animal can change color?",
        "What intelligent invertebrate lives underwater?",
        "What creature can squeeze through tiny spaces?",
        "What sea animal has three hearts?",
        "What cephalopod sprays ink?",
        "What ocean dweller has suction cups?",
        "What animal is highly intelligent with tentacles?",
        "What sea creature has a beak?",
        "What marine animal can regenerate limbs?"
    ],
    "eel": [
        "What snake-like fish lives in water?",
        "What slippery elongated fish exists?",
        "What fish generates electricity?",
        "What long fish hides in rocks?",
        "What fish resembles a snake?",
        "What slimy fish is hard to hold?",
        "What serpentine marine animal swims?",
        "What fish can shock predators?",
        "What elongated fish lives in reefs?",
        "What is unagi in sushi?"
    ],
    "infant": [
        "What is a very young child?",
        "What is a baby?",
        "What is someone in their first year?",
        "What is a newborn?",
        "What is the earliest stage of human life?",
        "What do you call someone under one year?",
        "What stage comes before toddler?",
        "What drinks milk from a bottle?",
        "What is a young human offspring?",
        "What needs constant care and attention?"
    ],

    # Consonant nouns
    "car": [
        "What vehicle has four wheels?",
        "What do you drive on roads?",
        "What automobile transports people?",
        "What runs on gasoline or electricity?",
        "What has an engine and steering wheel?",
        "What do you park in a garage?",
        "What vehicle needs a license to operate?",
        "What has headlights and a trunk?",
        "What motorized transport seats passengers?",
        "What do you refuel at a gas station?"
    ],
    "dog": [
        "What is man's best friend?",
        "What animal barks?",
        "What pet wags its tail?",
        "What domesticated animal fetches?",
        "What four-legged pet guards houses?",
        "What animal is loyal to its owner?",
        "What canine is kept as a pet?",
        "What animal needs to be walked?",
        "What pet comes in breeds like poodle and beagle?",
        "What animal has a keen sense of smell?"
    ],
    "book": [
        "What has pages you read?",
        "What is written by authors?",
        "What contains stories or information?",
        "What do you find in libraries?",
        "What has a cover and chapters?",
        "What printed material tells stories?",
        "What do you open to read?",
        "What has an ISBN number?",
        "What bound publication contains text?",
        "What do you borrow from libraries?"
    ],
    "tree": [
        "What plant has a trunk and branches?",
        "What produces oxygen and has leaves?",
        "What grows from a seed into a tall plant?",
        "What woody plant provides shade?",
        "What has roots, bark, and branches?",
        "What do birds build nests in?",
        "What plant can live for hundreds of years?",
        "What is cut down to make lumber?",
        "What photosynthesizes and grows tall?",
        "What deciduous plant loses leaves in fall?"
    ],
    "house": [
        "What building do people live in?",
        "What structure has rooms and a roof?",
        "What is a residential dwelling?",
        "What has windows and doors?",
        "What do families reside in?",
        "What structure provides shelter?",
        "What building has bedrooms and a kitchen?",
        "What real estate do people buy?",
        "What structure is someone's home?",
        "What building has an address?"
    ],
    "water": [
        "What liquid do you drink?",
        "What is H2O?",
        "What covers most of Earth?",
        "What do fish live in?",
        "What liquid is essential for life?",
        "What comes out of faucets?",
        "What freezes into ice?",
        "What makes up most of your body?",
        "What do plants need to grow?",
        "What liquid is transparent and tasteless?"
    ],
    "mountain": [
        "What is a large natural elevation?",
        "What landform is taller than a hill?",
        "What has a peak or summit?",
        "What is Everest an example of?",
        "What geographical feature is very tall?",
        "What do climbers ascend?",
        "What tall landform is formed by tectonic plates?",
        "What has a base and a summit?",
        "What rises high above sea level?",
        "What geographical formation has slopes?"
    ],
    "river": [
        "What flowing water leads to the ocean?",
        "What is a natural stream of water?",
        "What waterway flows through land?",
        "What is the Amazon an example of?",
        "What body of water has a current?",
        "What flows from mountains to seas?",
        "What waterway can you kayak on?",
        "What is a moving body of freshwater?",
        "What geographical feature has banks?",
        "What water flows in one direction?"
    ],
    "star": [
        "What celestial body shines at night?",
        "What is the sun an example of?",
        "What burns with nuclear fusion?",
        "What twinkles in the night sky?",
        "What astronomical object emits light?",
        "What forms constellations?",
        "What massive ball of gas glows?",
        "What do you wish upon?",
        "What lights up the night sky?",
        "What has five points in drawings?"
    ],
    "moon": [
        "What orbits Earth?",
        "What is Earth's natural satellite?",
        "What causes tides?",
        "What appears in the night sky?",
        "What has phases like full and crescent?",
        "What did astronauts land on?",
        "What reflects sunlight at night?",
        "What celestial body controls tides?",
        "What has craters from impacts?",
        "What is visible during lunar eclipses?"
    ],
    "sun": [
        "What star is at the center of our solar system?",
        "What provides light and heat to Earth?",
        "What do planets orbit?",
        "What rises in the east?",
        "What is a giant ball of hot gas?",
        "What causes day and night?",
        "What is 93 million miles from Earth?",
        "What produces energy through fusion?",
        "What is the brightest object in our sky?",
        "What do plants use for photosynthesis?"
    ],
    "door": [
        "What do you open to enter a room?",
        "What has a handle or knob?",
        "What swings on hinges?",
        "What barrier allows entry?",
        "What do you knock on?",
        "What closes to provide privacy?",
        "What has a lock and key?",
        "What separates rooms?",
        "What do you slam when angry?",
        "What can be wooden or metal?"
    ],
    "window": [
        "What lets light into a room?",
        "What do you look through to see outside?",
        "What has glass panes?",
        "What can you open for fresh air?",
        "What has curtains or blinds?",
        "What breaks when hit by a ball?",
        "What allows you to see out?",
        "What has a frame and glass?",
        "What do you clean with glass cleaner?",
        "What can be opened or closed?"
    ],
    "table": [
        "What furniture has a flat surface?",
        "What do you eat meals on?",
        "What has four legs and a top?",
        "What furniture holds dishes?",
        "What do you sit at to work?",
        "What horizontal surface has legs?",
        "What do you set the dinner on?",
        "What furniture is in dining rooms?",
        "What do you place things on?",
        "What has a surface for working?"
    ],
    "chair": [
        "What furniture do you sit on?",
        "What has a seat and back?",
        "What supports you while sitting?",
        "What furniture has four legs for sitting?",
        "What do you pull up to a table?",
        "What seating has a backrest?",
        "What do you sit in at a desk?",
        "What furniture is for one person?",
        "What can swivel or rock?",
        "What has armrests sometimes?"
    ],
    "phone": [
        "What device makes calls?",
        "What do you use to talk to people?",
        "What has a touchscreen?",
        "What sends text messages?",
        "What communication device rings?",
        "What connects you to others?",
        "What has apps and a screen?",
        "What is a smartphone?",
        "What do you answer when it rings?",
        "What device has a camera and GPS?"
    ],
    "computer": [
        "What electronic device processes data?",
        "What has a keyboard and screen?",
        "What machine runs software?",
        "What do you use for work?",
        "What connects to the internet?",
        "What has a CPU and memory?",
        "What electronic device has a mouse?",
        "What runs operating systems?",
        "What processes information electronically?",
        "What machine can be desktop or laptop?"
    ],
    "pencil": [
        "What writing tool has graphite?",
        "What do you erase mistakes from?",
        "What has a point and an eraser?",
        "What wooden writing instrument exists?",
        "What do you sharpen?",
        "What leaves gray marks?",
        "What writing tool can be erased?",
        "What has lead in the center?",
        "What do students write with?",
        "What is yellow with a pink eraser?"
    ],
    "paper": [
        "What do you write on?",
        "What is made from trees?",
        "What material is thin and flat?",
        "What do printers use?",
        "What tears easily?",
        "What comes in sheets?",
        "What material is used for books?",
        "What can you fold or cut?",
        "What is white and printable?",
        "What material burns easily?"
    ],
    "school": [
        "Where do children learn?",
        "What building has classrooms?",
        "Where do teachers work?",
        "What educational institution exists?",
        "Where do students go daily?",
        "What has a principal and teachers?",
        "Where is education provided?",
        "What building has a playground?",
        "Where do you take classes?",
        "What institution provides instruction?"
    ],
    "hospital": [
        "Where do doctors work?",
        "What building treats sick people?",
        "Where do you go for surgery?",
        "What medical facility has emergency rooms?",
        "Where are patients admitted?",
        "What building has operating rooms?",
        "Where do nurses care for people?",
        "What healthcare facility exists?",
        "Where are babies born?",
        "What institution provides medical care?"
    ],
    "doctor": [
        "Who treats illnesses?",
        "Who has a medical degree?",
        "Who prescribes medicine?",
        "What medical professional diagnoses?",
        "Who works in hospitals?",
        "Who examines patients?",
        "What profession requires medical school?",
        "Who uses a stethoscope?",
        "Who provides healthcare?",
        "What professional has MD after their name?"
    ],
    "teacher": [
        "Who educates students?",
        "Who works in schools?",
        "Who gives lessons?",
        "What profession instructs children?",
        "Who assigns homework?",
        "Who stands at the front of class?",
        "Who grades papers?",
        "What professional educates?",
        "Who creates lesson plans?",
        "Who helps students learn?"
    ],
    "student": [
        "Who attends school?",
        "Who learns from teachers?",
        "Who takes tests?",
        "What person studies?",
        "Who sits in classrooms?",
        "Who does homework?",
        "What learner takes classes?",
        "Who receives grades?",
        "Who is enrolled in school?",
        "What person is being educated?"
    ],
    "child": [
        "Who is a young person?",
        "What is someone under 18?",
        "Who is not yet an adult?",
        "What is offspring?",
        "Who is younger than a teenager?",
        "What is a son or daughter?",
        "Who plays with toys?",
        "What is a minor?",
        "Who goes to elementary school?",
        "What young human is growing?"
    ],
    "parent": [
        "Who is a mother or father?",
        "Who raises children?",
        "Who has offspring?",
        "What guardian cares for kids?",
        "Who provides for a family?",
        "Who gave birth or adopted?",
        "What caregiver is responsible?",
        "Who is a mom or dad?",
        "Who nurtures children?",
        "What adult raises a child?"
    ],
    "friend": [
        "Who is a companion?",
        "Who do you spend time with?",
        "What is someone you trust?",
        "Who supports you?",
        "What person do you like?",
        "Who is a pal or buddy?",
        "What relationship is non-romantic?",
        "Who shares activities with you?",
        "What person is close to you?",
        "Who is an ally?"
    ],
    "city": [
        "What is a large urban area?",
        "What has many buildings?",
        "What is bigger than a town?",
        "What metropolitan area exists?",
        "What has a mayor?",
        "What urban center has population?",
        "What is New York an example of?",
        "What has streets and buildings?",
        "What municipality is large?",
        "What has downtown areas?"
    ],
    "country": [
        "What is a nation?",
        "What has borders and government?",
        "What is France an example of?",
        "What sovereign state exists?",
        "What has a capital city?",
        "What political entity has laws?",
        "What is a geographical region?",
        "What has citizenship?",
        "What nation has a flag?",
        "What territory is governed?"
    ],
    "brain": [
        "What organ controls thinking?",
        "What is in your skull?",
        "What organ processes information?",
        "What controls your body?",
        "What organ has neurons?",
        "What thinks and remembers?",
        "What organ is the control center?",
        "What has a cortex?",
        "What organ enables consciousness?",
        "What weighs about three pounds?"
    ],
    "heart": [
        "What organ pumps blood?",
        "What beats in your chest?",
        "What muscular organ circulates blood?",
        "What has four chambers?",
        "What organ keeps you alive?",
        "What pumps oxygen through body?",
        "What cardiovascular organ beats?",
        "What symbol represents love?",
        "What vital organ has ventricles?",
        "What makes a lub-dub sound?"
    ],
    "hand": [
        "What has five fingers?",
        "What do you write with?",
        "What is at the end of your arm?",
        "What has a palm and thumb?",
        "What do you grasp with?",
        "What appendage has knuckles?",
        "What do you wave with?",
        "What has an opposable thumb?",
        "What do you shake in greeting?",
        "What has fingernails?"
    ],
    "foot": [
        "What has five toes?",
        "What do you walk on?",
        "What is at the end of your leg?",
        "What has a heel and arch?",
        "What do you put in shoes?",
        "What supports your weight?",
        "What appendage has toenails?",
        "What is 12 inches?",
        "What do you stand on?",
        "What has a sole?"
    ],
    "head": [
        "What is at the top of your body?",
        "What contains your brain?",
        "What has a face?",
        "What do you wear a hat on?",
        "What sits on your neck?",
        "What has hair?",
        "What holds your skull?",
        "What do you nod?",
        "What part has eyes and ears?",
        "What do you shake to say no?"
    ],
    "nose": [
        "What do you smell with?",
        "What is in the center of your face?",
        "What has nostrils?",
        "What organ detects odors?",
        "What do you breathe through?",
        "What can be stuffy?",
        "What facial feature is between eyes?",
        "What has a bridge?",
        "What do you blow?",
        "What olfactory organ exists?"
    ],
    "mouth": [
        "What do you eat with?",
        "What contains teeth and tongue?",
        "What do you speak with?",
        "What has lips?",
        "What oral cavity exists?",
        "What do you taste with?",
        "What opening takes in food?",
        "What has a palate?",
        "What do you smile with?",
        "What has gums and teeth?"
    ],
    "face": [
        "What has eyes, nose, and mouth?",
        "What is the front of your head?",
        "What shows expressions?",
        "What has features?",
        "What do you wash?",
        "What displays emotions?",
        "What has a chin and forehead?",
        "What do you recognize people by?",
        "What has skin and features?",
        "What shows your identity?"
    ],
    "road": [
        "What do cars drive on?",
        "What paved surface connects places?",
        "What has lanes and traffic?",
        "What pathway is for vehicles?",
        "What has asphalt or concrete?",
        "What connects cities?",
        "What has yellow lines?",
        "What transportation route exists?",
        "What street is wide?",
        "What highway is an example of?"
    ],
    "bridge": [
        "What crosses over water or valleys?",
        "What structure connects two sides?",
        "What spans a gap?",
        "What allows crossing over obstacles?",
        "What has support beams?",
        "What engineering structure crosses rivers?",
        "What connects land masses?",
        "What arches over waterways?",
        "What is Golden Gate an example of?",
        "What structure has cables or arches?"
    ],
    "garden": [
        "Where do flowers grow?",
        "What cultivated area has plants?",
        "Where do you plant vegetables?",
        "What outdoor space has flowers?",
        "Where do gardeners work?",
        "What has soil and plants?",
        "What area is landscaped?",
        "Where do you grow food?",
        "What has rows of plants?",
        "What needs watering and weeding?"
    ],
    "forest": [
        "What has many trees?",
        "What wooded area is large?",
        "Where do animals live among trees?",
        "What ecosystem has dense trees?",
        "What natural area has wildlife?",
        "What is covered in trees?",
        "What large area has vegetation?",
        "Where do you find nature trails?",
        "What biome has canopy?",
        "What is rainforest an example of?"
    ],
    "desert": [
        "What dry area has little rain?",
        "What has sand dunes?",
        "What biome is arid?",
        "What hot region has cacti?",
        "What receives minimal precipitation?",
        "What is Sahara an example of?",
        "What barren land is dry?",
        "What has extreme temperatures?",
        "What ecosystem is sandy?",
        "What climate zone is dry?"
    ],
    "beach": [
        "What has sand and ocean?",
        "Where do waves crash?",
        "What shoreline has sand?",
        "Where do people sunbathe?",
        "What coastal area exists?",
        "Where is the ocean meets land?",
        "What has shells and sand?",
        "Where do you build sandcastles?",
        "What seaside location has water?",
        "Where do you swim in ocean?"
    ],
    "lake": [
        "What body of water is landlocked?",
        "What has freshwater and is surrounded by land?",
        "What is smaller than an ocean?",
        "What still water has shores?",
        "What can you boat on?",
        "What is surrounded by land?",
        "What body of water is inland?",
        "What has no salt water?",
        "What reflects mountains?",
        "What is Michigan an example of?"
    ],
    "cloud": [
        "What floats in the sky?",
        "What is made of water vapor?",
        "What blocks the sun?",
        "What produces rain?",
        "What white puff is in sky?",
        "What is cumulus an example of?",
        "What condensed water floats?",
        "What causes shade from above?",
        "What has various shapes?",
        "What brings weather?"
    ],
    "rain": [
        "What falls from clouds?",
        "What liquid precipitation falls?",
        "What makes you wet?",
        "What water drops from sky?",
        "What needs an umbrella?",
        "What causes puddles?",
        "What precipitates from clouds?",
        "What helps plants grow?",
        "What falls in drops?",
        "What makes rainbows?"
    ],
    "snow": [
        "What frozen precipitation falls?",
        "What is white and cold?",
        "What falls in winter?",
        "What are frozen water crystals?",
        "What covers ground white?",
        "What do you make snowmen from?",
        "What winter precipitation exists?",
        "What melts in spring?",
        "What is cold and fluffy?",
        "What accumulates in winter?"
    ],
    "wind": [
        "What is moving air?",
        "What makes trees sway?",
        "What you feel but can't see?",
        "What blows things around?",
        "What air current flows?",
        "What causes waves?",
        "What makes kites fly?",
        "What creates breezes?",
        "What is invisible but felt?",
        "What moves air masses?"
    ],
    "fire": [
        "What is hot and burns?",
        "What produces heat and light?",
        "What needs oxygen to exist?",
        "What consumes fuel?",
        "What has flames?",
        "What is red and orange?",
        "What combustion creates?",
        "What destroys forests?",
        "What cooks food?",
        "What is extinguished by water?"
    ],
    "stone": [
        "What is hard rock?",
        "What solid material is from earth?",
        "What is used for building?",
        "What mineral matter is hard?",
        "What can be precious or common?",
        "What is harder than wood?",
        "What natural material is solid?",
        "What is cut for construction?",
        "What can be polished?",
        "What geological material is hard?"
    ]
}


def generate_dataset():
    """Generate the complete question-answer dataset."""
    print("Generating question-answer dataset...")
    print(f"Total vowel nouns: {len(VOWEL_NOUNS)}")
    print(f"Total consonant nouns: {len(CONSONANT_NOUNS)}")

    # Verify all nouns have questions
    all_nouns = VOWEL_NOUNS + CONSONANT_NOUNS
    missing_questions = [noun for noun in all_nouns if noun not in NOUN_QUESTIONS]

    if missing_questions:
        print(f"WARNING: {len(missing_questions)} nouns missing questions:")
        print(missing_questions)
        return None

    # Verify all nouns have exactly 10 questions
    for noun, questions in NOUN_QUESTIONS.items():
        if len(questions) != 10:
            print(f"WARNING: {noun} has {len(questions)} questions, expected 10")

    print(f"Total questions generated: {sum(len(q) for q in NOUN_QUESTIONS.values())}")
    print("Dataset generation complete!")

    return NOUN_QUESTIONS


def save_dataset(dataset, output_dir):
    """Save the dataset in the same format as rhyme_families.json."""
    output_path = os.path.join(output_dir, "answer_families.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Dataset saved to: {output_path}")

    # Also save metadata
    metadata = {
        "description": "Question-answer dataset with diverse nouns",
        "total_nouns": len(dataset),
        "vowel_nouns": VOWEL_NOUNS,
        "consonant_nouns": CONSONANT_NOUNS,
        "questions_per_noun": 10,
        "total_questions": sum(len(q) for q in dataset.values())
    }

    metadata_path = os.path.join(output_dir, "dataset_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Generate the dataset
    dataset = generate_dataset()

    if dataset:
        # Save the dataset
        save_dataset(dataset, script_dir)
        print("\nDataset generation complete!")
        print(f"- {len(VOWEL_NOUNS)} nouns starting with vowels")
        print(f"- {len(CONSONANT_NOUNS)} nouns starting with consonants")
        print(f"- {len(dataset)} total nouns")
        print(f"- {sum(len(q) for q in dataset.values())} total questions")
