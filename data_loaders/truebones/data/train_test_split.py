import random

# Your lists...
SNAKES = ["Anaconda", "KingCobra"]
FLYING = ["Bat", "Dragon", "Bird", "Buzzard", "Eagle", "Giantbee", "Parrot", "Parrot2", "Pigeon", "Pteranodon", "Tukan"]
CONNECTED_TO_GROUND = ["Bear", "Camel", "Hippopotamus", "Horse", "Pirrana", "Pteranodon", "Raptor3", "Rat", "SabreToothTiger", "Scorpion-2", "Spider", "Trex", "Tukan", "Pirrana"]
FISH = ["Pirrana"]
BIPEDS = ["Ostrich", "Flamingo", "Raptor", "Raptor2", "Raptor3", "Trex", "Chicken", "Tyranno"]
QUADROPEDS = ["Horse", "Hippopotamus", "Comodoa", "Camel", "Bear", "Buffalo", "Cat", "BrownBear", "Coyote", "Crocodile",
              "Elephant", "Deer", "Fox", "Gazelle", "Goat", "Jaguar","Lynx", "Tricera", "Stego" , "SandMouse", "Raindeer",
              "Puppy", "PolarBear", "Monkey", "Mammoth", "Alligator", "Hamster", "Hound", "Leapord", "Lion", "PolarBearB",
              "Rat", "Rhino", "SabreToothTiger", "Skunk", "Turtle"]

# If MILLIPEDS not defined in your code, default to empty list
MILLIPEDS = ["Cricket", "SpiderG" , "Scorpion", "Isopetra", "FireAnt", "Crab", "Centipede", "Roach", "Ant", "HermitCrab", "Scorpion-2", "Spider"]
# Build the ALL set (don’t include CONNECTED_TO_GROUND; it’s for “*_clean” filtering)
ALL = sorted({c for group in [QUADROPEDS, BIPEDS, MILLIPEDS, SNAKES, FISH, FLYING] for c in group})

def split_names(names, test_size=0.2, seed=42):
    rng = random.Random(seed)
    names = list(names)
    rng.shuffle(names)
    n_test = max(1, int(round(len(names) * test_size)))
    test = names[:n_test]
    train = names[n_test:]
    return train, test

train, test = split_names(ALL, test_size=0.2, seed=123)

print(f"#all={len(ALL)}  #train={len(train)}  #test={len(test)}")
print("train:", train)
print("test :", test)

# (Optional) write to files your pipeline can read
with open("train_names.txt", "w") as f: f.write("\n".join(train))
with open("test_names.txt",  "w") as f: f.write("\n".join(test))
