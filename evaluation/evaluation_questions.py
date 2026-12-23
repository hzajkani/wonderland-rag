EVALUATION_DATA: list[dict[str, str]] = [
    {
        "question": "Who is Alice and what is her sister doing at the "
                    "beginning of the story?",
        "ground_truth": "Alice is a young girl who goes on an adventure. "
                        "Her sister is sitting on the bank by her, reading "
                        "a book, but Alice finds it uninteresting because "
                        "it has no pictures or conversations.",
    },
    {
        "question": "What does the White Rabbit take out of its "
                    "waistcoat-pocket?",
        "ground_truth": "The White Rabbit takes a watch out of its "
                        "waistcoat-pocket and looks at it before hurrying "
                        "on.",
    },
    {
        "question": "What is written on the bottle that Alice finds, and "
                    "what happens when she drinks from it?",
        "ground_truth": "The words 'DRINK ME' are printed on the bottle "
                        "in large letters. After drinking it, Alice "
                        "shrinks down to be only ten inches high.",
    },
    {
        "question": "Describe the character of the Caterpillar.",
        "ground_truth": "The Caterpillar is a large, blue caterpillar found "
                        "sitting on top of a mushroom, smoking a long "
                        "hookah. It speaks in a sleepy, languid voice and "
                        "gives Alice short, sometimes cryptic advice.",
    },
    {
        # Out-of-domain question: the answer is NOT in the book.
        "question": "What is the capital of Germany?",
        "ground_truth": "The story of Alice's Adventures in Wonderland does "
                        "not contain information about the capital "
                        "of Germany.",
    },
    {
        "question": "Why did the Mad Hatter and the March Hare put the "
                    "Dormouse in the teapot?",
        "ground_truth": "The story does not give a reason. As Alice leaves "
                        "the tea-party, she looks back and sees the March "
                        "Hare and the Hatter trying to put the Dormouse "
                        "into the teapot.",
    },
]
