# looping gets past the cliff

---

So the plan is put the loop inside a diffusion model. First I needed the loop on its own trained on my own hardware, as the thing to measure against.

To be clear about what is and isn't mine: The architecture is Sotaku's, by Cheng Lou. One four-layer transformer, run over and over, feeding its own predictions back in.

---

## the laptop

The original was trained on 102 million puzzle presentations on an H200, and I have a 2020 MacBook Air.

The first attempt hung the machine for over an hour. Training through sixteen rounds means holding all sixteen in memory at once, about 130 MB per puzzle, and I'd asked for a batch of 256. The fix was to run the sixteen rounds forward without keeping anything, then replay them one at a time from last to first. Same gradients for about a tenth of the memory.

After that the laptop ran for ten hours and saw 1.44 million puzzles. Which is 1.4% of the original's training.

```
Solved, 64 rounds          Best one-pass model    Laptop
17-clue, rating 0          22.2%                  96.8%
Rating 1-5                 38.8%                  68.8%
Rating 6-20                under 3%               35.4%
Rating 21-50               under 3%               40.8%
Rating 51-100              under 3%               45.6%
Rating >100                under 3%               50.0%
```

Promising!

## the desktop

My desktop has an RTX 2060. With half-precision arithmetic it gets through 386 puzzles a second. One night is 12.8 million puzzles: 12.5% of the original's training.

```
Solved, 64 rounds     Laptop (1.4%)   Desktop (12.5%)   Sotaku's weights (100%)
Rating 1-5            68.8%           91.0%             97.5%
Rating 6-20           35.4%           64.2%             90%
Rating 21-50          40.8%           72.0%             92.5%
Rating 51-100         45.6%           83.4%             97.5%
Rating >100           50.0%           87.2%             100%
```

(My two columns are 500 puzzles per band. The last column is 40 per band, it's also 64 rounds.)

Same network with three budgets and the number keeps climbing. The three runs also differ in batch size and learning rate, so it's a trend and not a law.

## more rounds stop helping

Sotaku's weights kept getting better all the way from 1 round to 64. So I expected my model to keep improving if I let it think longer.

```
Desktop model         16 rounds   64 rounds   256 rounds
Rating 6-20           56.2%       64.2%       65.8%
Rating 51-100         73.0%       83.4%       84.8%
```

It doesn't, four times the thinking adds a point and a half. So what's left has to come from training.

## the schedule matters

Sotaku trains on its hardest puzzles first and adds easier ones as it goes. I'd copied that without testing it. So I ran the laptop budget again with every rating mixed in from the first step.

```
Solved, 64 rounds     Hardest first   All mixed
17-clue, rating 0     96.8%           85.0%
Rating 1-5            68.8%           61.2%
Rating 6-20           35.4%           18.4%
Rating 21-50          40.8%           24.8%
Rating 51-100         45.6%           23.2%
Rating >100           50.0%           28.8%
```

Hardest first is worth about double on everything past the cliff.

The model from post 7 ran this same schedule on the one-pass model and got the opposite. So the schedule helps when a network can loop and use what the hard puzzles teach, schedule isn't load-bearing itself.

One thing the schedule doesn't explain. In both columns the worst band is rating 6 to 20, and the model does better as the rating goes up. The rating is supposed to count how often a backtracking solver had to guess. But past the cliff the rating doesn't seem to measure what this network finds hard.

---

## where that leaves things

The cliff from post 7 is gone. It belonged to one-pass models and it took a loop to remove it.

That is somebody else's result, but what it gives me is a network that can work on a hard position and a number to measure against. 64% to 87% on the hard bands, for 12.8 million puzzles on a gaming card.

The looped model never commits a cell, every blank is predicted again on every round, so everything stays open to revision. That's the idea I've been after this whole time. What it doesn't have is any training on wrong digits. Next will be the loop inside the uniform diffusion model.

---

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)

Hard puzzle dataset: [HuggingFace - imone/sudoku-hard-v2](https://huggingface.co/datasets/imone/sudoku-hard-v2)

Code for this post: [sudoku/looped.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/sudoku/looped.py), [train/looped_sudoku.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/train/looped_sudoku.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
