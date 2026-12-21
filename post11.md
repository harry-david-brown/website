# uniform noise wins on the hardest puzzles

---

So we ended with a result and two things I couldn't say. This post does three things.

It corrects something I got wrong about the plain looped model. With that fixed, it compares the uniform model against the plain looped model again, and the uniform model wins on the puzzles both find hardest. Then it tries more and less uniform noise.

The models are the three from the last post: plain looped, masked + loop, and uniform + loop, all trained with cross-entropy.

---

## the plain looped model doesn't always settle

In the last post I said that the plain looped model settles after 16 passes, meaning its answer stops changing. The uniform model didn't settle, and it sometimes moves off an answer it already had right. I assumed that was something uniform noise just did.

But then I trained the plain looped model again from a different seed.

At 16 passes the two seeds are the same model, within about 3 points on every band. Past about 32 passes the second seed comes apart. At 64 passes it solves only 5.6% of the easy puzzles in the set, where the first solves all of them. At 256 it solves almost nothing at any rating.

So drifting off a solved grid is not something uniform noise intrinsically causes. Either kind of model can do it once it runs longer than it was trained. But which seeds do it I can't predict.

It also means that the plain looped numbers in posts 9 and 10 came from a seed that happened to hold.

The fix is the one from the end of the last post, stop when the answer has held still for eight passes. Importantly it uses no Sudoku rules. With it, the second seed solves every easy puzzle and lands within four points of the first on the hard ones. The first seed's numbers don't change.

From here every model is read off the same way, up to 256 passes and stopping when the answer holds still. That's more passes than last post's 64, so the numbers below are higher than the ones there.

## where each one wins

The last post ended with the uniform model behind the plain looped model. That was one seed of each, at 64 passes. Here are both read off the new way, averaged over two seeds:

```
Solved, mean of two seeds     Plain looped    Uniform + loop
Rating 6-20                   64.4%           68.3%
Rating 21-50                  71.4%           73.1%
Rating 51-100                 84.2%           79.7%
Rating >100                   87.9%           77.7%
```

Level up to rating 50, where the gaps are inside seed noise (2-4 points). Above 50 the plain looped model is ahead, by 5 and 10 points.

There's a question that's been open since post 9, and this table has it too. The rating counts how many times a backtracking solver had to guess, so a higher rating should mean a harder puzzle. But the plain looped model solves 64% at rating 6-20 and 88% above 100. It finds the low ratings hardest. Why?

It turns out that the answer is in where the puzzles come from. The dataset is several puzzle collections joined together, and every puzzle is labelled with the collection it came from. Past rating 5 almost all of them come from two. The dataset calls them `forum_hardest_1905` and `01_file1`. Both are lists of hardest known puzzles gathered by people on a Sudoku forum. The first is the bigger one: it is 65% to 83% of every band in the table above. The second is 14% to 34%.

The same table, split by collection:

```
Solved, mean of two seeds     Plain looped    Uniform + loop

forum_hardest_1905
Rating 6-20                   50.1%           60.6%
Rating 21-50                  62.3%           67.0%
Rating 51-100                 76.5%           72.7%
Rating >100                   91.3%           82.5%

01_file1
Rating 6-20                   93.3%           85.5%
Rating 21-50                  93.2%           88.6%
Rating 51-100                 90.7%           82.0%
Rating >100                   90.8%           72.7%
```

On `01_file1` the plain looped model is flat, 90-93% at every rating. On `forum_hardest_1905` it climbs from 50% to 91%. So the backwards trend is not in the dataset as a whole, it's inside one collection. In that collection the puzzles with the lowest ratings are the ones the model finds hardest, and in the other collection the rating doesn't make a meaningful difference.

I don't know why. The rating is the solver's count of its own wrong guesses. A puzzle from that list seems to be hard for a model for some reason. This is the "cliff" we identified in earlier posts.

On `forum_hardest_1905` at rating 6-50, the uniform model is 5-10 points ahead, and both of its seeds beat both plain looped seeds. Those are the puzzles that both models find hardest. Above 50 the plain looped model wins. On `01_file1` the plain looped model wins at every rating, by 5-18 points.

(There is a third, much smaller forum collection in the dataset. It shows the same thing, the uniform model ahead by about 10 points up to rating 50.)

So the two models are good at different puzzles, and the uniform model is better at the hardest puzzles. This is the first time a diffusion model of mine beats the plain looped model.

## how much uniform noise

In GIDD the noise is a mix of masked and uniform noise. For every uniform model so far we set it at 20%. But I hadn't tried any others. So two more training runs, one model at 10% and one at 30%.

The columns are the uniform share. 0% is the masked + loop model. 20% is the mean of two seeds and the others are one seed each.

```
Solved                    0%       10%      20%      30%
Rating 6-20               18.6%    49.2%    68.3%    66.6%
Rating 21-50              18.4%    54.4%    73.1%    70.2%
Rating 51-100             33.2%    64.8%    79.7%    77.6%
Rating >100               49.4%    65.4%    77.7%    79.6%
```

10% gets about 2/3's of the way from 0% to 20%. 30% is no better than 20%. It's within 3 points on every band, inside seed noise. I didn't train a 40% model, so I can't say whether it stays flat past 30% or starts to fall.

The last post said the uniform model solves more because, as the loop runs, it goes back and fixes more of its early mistakes. If that's the reason, then across these four models the fixing should rise and level off wherever the solve rate does. If the solve rate climbed while the fixing stayed flat, it would be the wrong reason.

I measured it the same way as before. Of the cells that are wrong after pass 4, how many are right by the end:

```
Rating 6-20               0%       10%      20%      30%
Early mistakes fixed      30%      52%      63%      64%
```

So more uniform noise (up to a cap) means more backtracking. This is direct evidence for the core hypothesis that this whole project has been based on.

This goes against one thing in the GIDD paper. On text its smaller models did better with a lower uniform share, but mine did worse.

---

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

Code for this post: [eval/eval_by_difficulty.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/eval_by_difficulty.py), [train/looped_gidd_sudoku.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/train/looped_gidd_sudoku.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
