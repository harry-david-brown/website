# measuring at the floor

---

Giving a one-pass model an undo didn't help, on hard puzzles it gets fewer than half the cells right in the first place. [Sotaku](https://github.com/chenglou/sotaku), at the same size as my model, solves nearly all of this dataset, so I thought maybe we should try looking there for answers.

One of the things it does differently is train on hard puzzles first. The other is running the same network many times over before settling on an answer. In post 5 we also trained on hard puzzles alone, but that was on the two-head model which had other problems. So I decided to try it again on a better model.

It didn't work but in checking why I found some interesting information regarding the difficulty of the puzzles.

---

## the experiment

Three models, same code, masked diffusion, 839k parameters, 20 epochs each:

- **Easy then hard:** my easy-puzzle model, fine-tuned on the 400,147 puzzles rated above 50, it'll be the control.
- **Hard-only:** trained from scratch on those same 400,147 puzzles.
- **Hardest first:** Sotaku's actual schedule. Trained from scratch on 500,000 puzzles from the whole range of ratings, but in order: only puzzles rated above 50 for the first fifth of training, then 11 and up, then 1 and up, then everything.

On 1,000 held-out hard puzzles, one cell per round:

```
                    Puzzle acc   Avg violations
Easy then hard      1.10%        2.31
Hard-only           1.80%        2.58
Hardest first       0.30%        2.62
```

Eleven solved puzzles, eighteen, and three. Didn't really move the needle.

---

## what "hard" has meant

Since the first post "hard" has literally been one line of code. "Select puzzles in `imone/sudoku-hard-v2` with a rating above 50, where the rating counts how many times a solver has to backtrack."

I investigated a little further. The test split has 422,786 puzzles from eight sources. Ratings run from 0 to 385. The puzzles I've been calling hard are the top 10%.

My easy puzzles came from a different dataset altogether. So everything in this file rated 50 or below, nine puzzles in ten, had never been loaded for anything. Not for training and not for testing. The only sign of it was a count the script printed on the way past.

Two things in there were surprising:

**Fewer clues does not necessarily mean harder.** In post 2 I wrote that hard puzzles have 17 to 25 given cells and cannot be solved by propagation. The 17-clue puzzles in this file are almost all rating 0. No backtracking at all. Meanwhile the puzzles rated above 50 average about 24 givens. The number of clues and the amount of search are separate axes.

**There is a whole range between my easy set and my hard set that I never trained on or tested.**

---

## what actually makes a puzzle hard

If it isn't the number of clues, what is it?

A puzzle can be solved by deduction when, at every step, at least one cell is forced. Either a cell has only one digit left that fits, or a digit has only one place left to go in some row, column or box. Fill it in and that usually forces another. Those are the two simplest Sudoku rules and an easy puzzle is one where they never run out.

A puzzle needs search when they do run out. Every empty cell could still take two or more digits, and every digit could still go in two or more places. Nothing is forced. The only way forward is to assume a value, follow what it forces, and see whether it ends in a contradiction.

Which one you get depends on where the clues are, not how many. 17 well-placed clues can force the other 64 cells one after another. 25 can leave nothing forced after three moves.

So I measured it. No model involved: for 2,000 puzzles per band, apply the two rules until they stall and count what they managed.

```
Band                 Puzzles   Givens  Rules fill   Rules    Nothing
                     in file           (of blank)   finish   forced
Easy Kaggle, r 0       9,954   33.8    47.2 / 47.2  100%     0%
17-clue, rating 0      3,837   17.0    44.9 / 64.0  56%      0%
Other, rating 0       47,336   25.4    45.4 / 55.6  75%      0%
Rating 1–5            67,366   25.6    12.1 / 55.4  0%       12%
Rating 6–20          110,169   24.9     2.9 / 56.1  0%       56%
Rating 21–50         139,554   25.0     3.6 / 56.0  0%       48%
Rating 51–100         40,402   24.7     2.9 / 56.3  0%       39%
Rating > 100           4,168   24.0     1.8 / 57.0  0%       36%
```

"Nothing forced" is the share of puzzles where the rules cannot fill a single cell from the starting position.

Three things to read off it.

The easy Kaggle puzzles I trained on for six posts are solved completely by the two rules, every one. That is all they ever asked of a model.

Rating 0 doesn't quite mean the two rules are enough. They finish only 56% of the 17-clue puzzles, and none of those needed a guess. The solver behind the ratings evidently deduces more than my two rules do. So there are three kinds of puzzle here, not two: ones the simple rules finish, ones that need better deduction but no guessing, and ones that need a guess¹.

And between rating 1–5 and rating 6–20 the forced cells drop from 12 to 3, and the share of puzzles with nothing forced at all goes from 1 in 8 to more than half. Past that point the measure stops telling the bands apart. By the simple rules a puzzle rated 10 and a puzzle rated 100 look the same. Almost nothing given away.

---

## the same four models, by difficulty

So I split the test file into bands and scored the models I have, 500 puzzles per band and one cell per round. Percent of puzzles solved:

```
                       Easy→hard   Easy→hard  Hard-   Hardest
Band                   Control     p_u=0.2    only    first
Easy Kaggle, rating 0  100.0       100.0      100.0   99.8
Other, rating 0        83.4        66.6       69.6    61.4
17-clue, rating 0      22.2        6.6        10.8    9.4
Rating 1–5             38.8        28.2       31.2    26.6
Rating 6–20            2.0         1.2        1.0     1.2
Rating 21–50           1.2         1.8        2.8     1.0
Rating 51–100          0.6         1.2        0.6     0.4
Rating > 100           1.2         0.6        0.8     0.0
```

(These are all masked diffusion models, except for the p_u=0.2 column which is the GIDD uniform diffusion model from post 6. All four are decoded the same way here, one cell per round with nothing revised.)

---

## what the table says

**The cliff is not where I thought it was.** Every model goes to about one percent at rating 6–20. That is the same place the simple rules stop finding anything.

**Training order does matter.** Below the cliff, easy-then-hard beats hard-only in every band: 83.4% against 69.6%, 22.2% against 10.8%, 38.8% against 31.2%. The old benchmark showed them as a tie. And past the cliff it didn't really matter, with all about scoring the same.

**In this one-pass model, wrong digit noise costs accuracy.** The Easy→hard model is better without any additional noise. Post 6 could only say the noise did not help. This says that here, it hurt.

Nothing here gets past the cliff. A little backtracking is enough to stop every model I've built and I still don't know why.

---

## where exactly it breaks

One more measurement. For each puzzle I counted two things: how many cells the two simplest Sudoku rules can fill before they run out (a cell with one candidate left, a digit with one place left in a unit), and how many cells my best model fills correctly before its first mistake.

```
Band              Unknown cells   Simple rules fill   Model, correct
                                                      before error
Rating 0          55.4            45.3                47.8
Rating 1–5        55.3            11.8                28.5
Rating 6–20       56.0            2.9                 6.5
Rating 51–100     56.4            2.9                 5.3
```

On the puzzles past the cliff, the simple rules fill three cells out of fifty-six and stop. The model fills about six and then gets one wrong. It is somewhat better than the simple rules, and noticeably better in the 1–5 band, but it runs out in the same place they do.

So the model is not just the two rules. In the 1–5 band it finishes 39% of puzzles the rules finish none of, which means it has learned some of the cleverer deduction too. But it hasn't learned what to do when deduction gives nothing.

---

## where that leaves things

Training order, training data and wrong-digit noise don't move the cliff.

That leaves the other thing Sotaku does, run the same network many times over before committing to anything. I think that's the one that matters.

Deduction is a fixed, short job. Look at a cell's row, column and box, and see what is left. Four layers can do that. Search is not fixed. Try a value, follow what it forces, hit a contradiction ten steps later, back up, try the other. How many steps that takes depends on the puzzle. My network does the same amount of work on every cell of every puzzle: four layers, once. It can't keep going when a position needs it.

So the next thing to try is giving the model more room to think before each move.

---

¹ These lines are not sharp, a long enough deduction is a guess followed to a contradiction. So you can think of it as a scale, how far ahead you have to look before anything is settled. And yet it's quantized, it's weird. There's no partial credit for almost seeing a contradiction.

Hard puzzle dataset: [HuggingFace - imone/sudoku-hard-v2](https://huggingface.co/datasets/imone/sudoku-hard-v2)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)

Code for this post: [train/gidd_sudoku.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/train/gidd_sudoku.py), [eval/eval_by_difficulty.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/eval_by_difficulty.py), [eval/band_profile.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/band_profile.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
