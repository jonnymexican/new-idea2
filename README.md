# new-idea2

Experiments with training language models locally.

The first experiment is a **character-level transformer trained from scratch** on
Tiny Shakespeare — no pretrained weights, no fine-tuning, and no GPU. The model,
the tokenizer and the training loop are all written here; only the backward pass
(autograd) is taken as given.

## The benches

Five projects share this repo and none of them depends on another. What each one
asks, and where it stands:

| Bench | The question it asks | Where it stands |
| --- | --- | --- |
| **the model** — [`model.py`](model.py), [`train.py`](train.py), [`serve.py`](serve.py), [`peek.py`](peek.py) | What does a transformer learn, on a laptop, from scratch? | Active — the attention viewer is the newest bench |
| **[mediatop](mediatop/README.md)** — the news digest | What is the point of today's news, on one screen, in four genres? | Live — Actions run it daily at 07:00 UTC |
| **[wifi_radar](wifi_radar/README.md)** — WiFi motion sensing | Can WiFi signal be read as motion, with no special hardware? | Quiet since 23 Oct — its tests still run on every push |
| **[provenance_lab](provenance_lab/README.md)** — C2PA across platforms | Does a provenance credential survive a real platform? | Parked — the weekly job still measures on Mondays |
| **[othello](othello/README.md)** — the engine | How strong can a from-scratch Othello player get on one CPU? | Parked 28 Oct — rules pinned to perft counts, ladder at depth 4 |

The rest of this README is the model bench: training it, talking to it,
measuring it, and looking inside it. Each of the others has its own README.

**Othello is the last bench in this repo.** Five is where the map stops
answering "what is this?" and starts listing hobbies, so the next experiment
starts its own repository instead of a sixth folder here. Nothing in
`othello/` imports the rest of the repo and it needs only the standard library,
so lifting it out (`git subtree split -P othello`) stays cheap if the theme
mismatch ever stops being tolerable.

## What's here

| File | Purpose |
| --- | --- |
| [`model.py`](model.py) | The transformer: causal self-attention, multi-head projection, pre-norm residual blocks, language-model head |
| [`train.py`](train.py) | Tokeniser, batching, training loop, per-step loss logging, checkpointing and resume, text sampling |
| [`render_curve.py`](render_curve.py) | Renders the loss curve as SVG/HTML using only the standard library |
| [`bigram.py`](bigram.py) | Bigram counting model — the simplest possible LM, used as a comparison floor |
| [`bpe.py`](bpe.py) | Byte-level BPE tokenizer, trained from scratch on the corpus |
| [`infer.py`](infer.py) | Decoding: the KV cache, the window policy, and speculative drafts |
| [`chat.py`](chat.py) | Interactive prompt for a trained checkpoint |
| [`serve.py`](serve.py) | Local web prompt: a stdlib server that streams tokens into the browser |
| [`peek.py`](peek.py) | What the model is doing while it reads: attention, per-token surprise, the next-token distribution — a local page, read from the inside |
| [`bench_decode.py`](bench_decode.py) | What the cache, speculation, batching and a sustained run actually buy, measured |
| [`greedy_spec.py`](greedy_spec.py) | Greedy speculation: the target's exact text, what each guess cost, and the ceiling a free draft would reach |
| [`test_greedy_spec.py`](test_greedy_spec.py) | The bench's tests: the text is identical inside and past the window, the check can fail, the baseline is the decoder the app serves |
| [`test_all.py`](test_all.py) | The test suite (standard library only) — run it after any change |
| [`test_peek.py`](test_peek.py) | The viewer's tests: capture is inert, attention stays causal, the API's shape |
| [`archil_store.py`](archil_store.py) | A disk that outlives a run: the Archil SDK, configured from `ARCHIL_API_KEY` / `ARCHIL_REGION` / `ARCHIL_DISK_ID` |
| [`archil_check.py`](archil_check.py) | Proves it: writes a line in one exec on the disk and reads it back in a second, separate one |
| [`test_archil_store.py`](test_archil_store.py) | The store offline: `.env` parsing and precedence, the no-key refusal, the SDK wiring, all against a fake SDK |
| [`venv_check.py`](venv_check.py) | Whether a `.venv` here is still an interpreter or only a directory shaped like one — run by the test entrypoints before they start |
| [`ci_tests.py`](ci_tests.py) | Runs a suite and fails on a skip, so a green CI step means the tests ran — the workflow runs every suite through it |
| [`bench_map.py`](bench_map.py) | The benches table as one page: a tile per bench, coloured by whether it is alive, built from `README.md` so the two cannot disagree |
| [`test_bench_map.py`](test_bench_map.py) | The page's tests: table and tiles agree, counted tests match the folder, a CI claim names a job that exists, cells are escaped |
| [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) | Walkthrough of the mechanics, from tokenising to sampling |
| [`data/input.txt`](data/input.txt) | Tiny Shakespeare (~1.1 MB), the corpus |
| `runs/` | Generated output: metrics, checkpoint, sample, loss curve (not committed) |
| [`wifi_radar/`](wifi_radar/) | A separate project in the same repo: WiFi CSI motion sensing, no hardware needed — [its own README](wifi_radar/README.md) |
| [`mediatop/`](mediatop/) | A separate project in the same repo: the point of recent news, one screen, four genres — [its own README](mediatop/README.md) |
| [`othello/`](othello/) | A separate project in the same repo: an Othello engine and the ladder that rates it — [its own README](othello/README.md) |

## Architecture

A decoder-only GPT, small enough to train on a laptop CPU:

Two sizes have been trained; both fit in the table below.

| Hyperparameter | Baseline | Larger |
| --- | --- | --- |
| Parameters | 816,128 | 2,702,208 |
| Layers | 4 | 6 |
| Attention heads | 4 | 6 |
| Embedding width | 128 | 192 |
| Context window | 64 characters | 64 characters |
| Vocabulary | 65 characters | 65 characters |
| Dropout | 0.1 | 0.1 |
| Optimiser | AdamW, betas (0.9, 0.95), weight decay 0.1 | same |
| Learning rate | 3e-4, constant | 3e-4, constant, then warmup→cosine decay to 3e-5 when resumed |
| Batch size | 16 | 16 |

Token and position embeddings feed four pre-norm transformer blocks
(`x + attn(ln(x))`, then `x + mlp(ln(x))`), then a final layer norm and a linear
head projecting to the character vocabulary. Loss is cross-entropy in nats per
character; a uniform guess over 65 characters would score 4.17.

## Setup

The environment is a Python 3.12 virtual environment. It was created with
[`uv`](https://docs.astral.sh/uv/), which needs no root access:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  --index-url https://download.pytorch.org/whl/cpu
```

The CPU build of PyTorch is deliberate — there is no CUDA device on this machine.
`requirements.txt` is the list rather than the bare name `torch` because the CPU
wheel does not declare `numpy`, and a torch without it has its array interop
switched off at import: `torch.from_numpy` then raises at the call site and the
only symptom is a warning that reads like noise. The index mirrors numpy, so the
same command brings it, and CI reports the version it got.

Before trusting either environment, ask it:

```bash
python3 venv_check.py
```

It answers whether each `.venv` here is still an interpreter or only a directory
shaped like one, and names the two commands that rebuild anything it cannot use.
Run it with the system `python3`, not with a venv: the failure it looks for is
one where the venv's own interpreter cannot be started at all. The usual cause
is a `pyvenv.cfg` pointing into a uv cache under a home directory that has since
been rebuilt under another one.

`ci_tests.py` and `test_all.py` run that check themselves before building a
suite, so a stale environment stops a test run at the top, with the same
message, instead of failing somewhere inside it on a package that is not
there.

## Train

```bash
.venv/bin/python train.py --max-iters 2000
```

Useful flags: `--batch-size`, `--n-layer`, `--n-embd`, `--block-size`,
`--eval-interval`, `--lr-schedule` (`cosine` or `const`), `--warmup-iters`,
`--min-lr`, `--checkpoint-interval`, and `--max-seconds` (a hard wall-clock
budget so a run can never run away). Progress is appended to
`runs/metrics.json` at every evaluation, so a run can be watched from outside
while it is still going.

The learning rate follows a linear warmup and then a cosine decay, and the
schedule spans the whole life of the model rather than a single session: a
resumed run continues its decay from where it left off instead of jumping back
to the peak rate.

Outputs written to `runs/`:

- `metrics.json` — config, full loss history (including the learning rate at
each evaluation), final statistics, sample
- `loss_curve.csv` — `step,train_loss,val_loss`
- `model.pt` — weights, optimiser state, character vocabulary and the loss
history so far; rewritten every `--checkpoint-interval` steps
- `sample.txt` — text generated by the trained model

### Continue a run

A checkpoint carries everything needed to pick the run back up — weights,
optimiser moments, step count, best validation loss and the loss history — so a
long run can be split across several short sessions, which matters on a machine
that throttles under sustained load:

```bash
.venv/bin/python train.py --resume runs/model.pt --out-dir runs_v3 \
    --max-iters 1600 --max-seconds 2400
```

`--max-seconds` bounds each session, not the model's total training time. The
loss curve stays continuous across the seam, and `runs/metrics.json` records
`prior_steps` and `resumed_from` so it is clear where one session ended and the
next began. The checkpoint is written to a temporary file and renamed, so an
interrupted run can never truncate the last good one.

## Tokenizers

Two tokenizers can be trained against, and the choice is not cosmetic.

| | `--tokenizer char` | `--tokenizer bpe` |
| --- | --- | --- |
| Unit | one token per character | byte-level subwords |
| Vocabulary | 65 | 512 (set with `--bpe-vocab-size`) |
| Corpus | 1,115,394 tokens | 575,345 tokens (**1.94 chars/token**) |
| 64-token context | 64 characters | ~124 characters |

[`bpe.py`](bpe.py) learns the merges from scratch — 256 byte symbols, then the most
frequent adjacent pair is merged, repeatedly, until the vocabulary is the size
you asked for:

```bash
.venv/bin/python bpe.py --vocab-size 512 --out runs_bpe/tokenizer.json
```

It prints the longest tokens it learned (` shall`, ` there`, ` would`, ` thou`),
verifies that encoding and decoding round-trip exactly, and shows how a sample
line is split. Training it on this corpus takes about 30 seconds.

Then train against it, and reuse the same file on later runs:

```bash
.venv/bin/python train.py --tokenizer bpe \
    --bpe-tokenizer runs_bpe/tokenizer.json --out-dir runs_tok_bpe
```

### Comparing across tokenizers

**Loss per token is not comparable between these two**, and neither is
perplexity. A token is about two characters of text under BPE, and a uniform
guess costs `ln 65 = 4.17` nats in one case but `ln 512 = 6.24` in the other, so
the same number means different things in each. Bits per character is the unit
that survives the change:

```
bits per character = (loss in nats / ln 2) / characters per token
```

Every run records `chars_per_token` and `val_bits_per_char`, and the chart can be
plotted on that axis instead:

```bash
.venv/bin/python render_curve.py --metric bits-char \
    --metrics runs_tok_bpe/metrics.json \
    --compare runs_tok_char/metrics.json --compare-label "char" \
    --baselines runs_bpe/bigram_baseline.json --out-dir runs_tok_bpe
```

`--metric bits-char` converts every series and every reference floor from its own
tokenizer, so a character-level and a subword run can share one chart. The
bigram floor can be measured on the same tokens:

```bash
.venv/bin/python bigram.py --tokenizer bpe --out runs_bpe/bigram_baseline.json
```

## Talk to it

```bash
.venv/bin/python chat.py
```

Loads `runs_tok_bpe/model.pt` by default and drops you into a prompt. A
checkpoint carries its own tokenizer, so any run can be used:

```bash
.venv/bin/python chat.py --checkpoint runs/model.pt          # the long run
.venv/bin/python chat.py --prompt "KING HENRY:" --max-new-tokens 200
.venv/bin/python chat.py --context 24        # hand the model a shorter window
.venv/bin/python chat.py --prompt "KING:" --stop $'\n' --stats
.venv/bin/python chat.py --checkpoint runs/does_not_exist.pt   # says so clearly
echo "To be or not" | .venv/bin/python chat.py
```

**It is a completion model, not an assistant.** Nothing here was
instruction-tuned, so asking it "what is 2+2?" gets the sentence continued in the
style of its corpus rather than answered. The prompt is built around that: you
type text, it continues it, and the running conversation stays in context for the
next turn. A blank line starts over from a newline, the same seed training uses.

Sampling is streamed token by token, and Ctrl-C stops a reply without leaving.
On this CPU the cached decoder runs the BPE model at about **320 tokens/second**
with a full 64-token window, against **125** for the loop that re-reads the window
on every token — see [Making it faster](#making-it-faster). Very short replies
report a lower rate: starting up costs about as much as the next twenty tokens.
`--stop <text>` ends a reply when that text appears, which is the practical way
to get one speaker's turn and nothing else.

| Control | Effect |
| --- | --- |
| `/temp <f>` | temperature — lower is safer, higher is wilder |
| `/k <int>` | top-k cutoff; `/k 0` disables it |
| `/p <f>` | nucleus (top-p) cutoff, off by default |
| `/penalty <f>` | repetition penalty; 1.0 disables it |
| `/len <int>` | tokens per reply |
| `/seed <int>` | reseed the sampler (same seed, same text) |
| `/window <int>` | how many tokens of the end of the text to give the model; its `block_size` is the ceiling |
| `/context` | what the model will see next, how full it is, and how much of it the model has gone past |
| `/tokens <text>` | how the tokenizer splits a line — subwords are visible this way |
| `/reset`, `/save <file>`, `/help`, `/quit` | as they sound |

The same knobs are flags (`--temperature`, `--top-k`, `--top-p`,
`--repetition-penalty`, `--max-new-tokens`, `--seed`, `--stop`, `--context`) for
one-shot use. `--context` is the same window setting the browser's control
moves: a smaller number is a handicap you choose, and the model keeps writing
with less to go on.
There is a browser front end for the same prompt — see
[Talk to it in a browser](#talk-to-it-in-a-browser) below.

### Making it faster

Generation used to re-read the whole window for every token, which is the same
arithmetic repeated 64 times for no new information: attention is causal, so a
position's key and value never change once computed. [`infer.py`](infer.py) keeps
them, and `.venv/bin/python bench_decode.py` measures what that is worth rather
than asserting it:

```
mode                    tokens/s  speedup   detail
uncached                     129     1.00x   re-reads the window
cached refresh=1             125     0.97x   81 window reads for 80 tokens
cached refresh=8             281     2.19x   11 window reads for 80 tokens
cached refresh=16            308     2.40x   6 window reads for 80 tokens
cached refresh=32            325     2.53x   4 window reads for 80 tokens
spec 1L/6 ahead              289     2.25x   40% of guesses accepted, 2.12 tokens/round
```

**The obvious cache does not work, and that is the interesting part.** The
positional embeddings are absolute and trained to 64, so a cache holding a full
window has nowhere to put the next token: `refresh=1` re-reads the window on
every step and lands on top of the uncached loop, which is noise plus saved
allocation. What makes it pay is re-anchoring in chunks — read the window once,
write 31 tokens into it, re-read — so the model always sees between 33 and 64
tokens and 80 tokens cost 4 window reads instead of 81. The saving saturates near
`refresh=16`; `--refresh 1` restores the old, exactly-equivalent behaviour.

**Speculative decoding was implemented, measured, and lost.** The model's own
first two layers guess ahead and the target checks all the guesses in one pass,
which is exact (the acceptance rule reproduces the target's distribution for
any draft — the suite verifies that with ten thousand rounds against
mismatched distributions) but not faster here. On this CPU a one-token pass
costs about 2 ms and a four-token pass about 2.5 ms, so the draft's serial
guesses cost more than the verification saves: best 289 tokens/s against 325 for
plain caching. On hardware where a batched pass is much cheaper than N single
steps it should win, which is why `--spec` exists — but the honest result on a
laptop is that the cache is the whole single-reply speedup and speculation is
not.

**Greedy speculation is a different question, with its own answer.** The
sampling version above can only be checked statistically — its output is a
distribution, so there is no fixed string to be identical to. A greedy decode
has one: always the argmax, which is what the browser's Greedy preset is (its
`top_k 1` leaves exactly one candidate), so speculation either reproduces that
string or it does not.
[`greedy_spec.py`](greedy_spec.py) checks the text, then measures what each
guess was worth:

```
what a round costs           ms  of a token
a target pass              1.85       1.00x
a 1L guess                 0.48       0.26x
a 2L guess                 0.88       0.48x
a 3L guess                 1.28       0.69x
verifying 3 tokens         2.30       1.24x
verifying 5 tokens         2.89       1.56x
verifying 7 tokens         2.74       1.48x

mode                        tokens/s  vs cached   detail
uncached                         193     0.48x     re-reads the window
cached                           401     1.00x     one pass per token
spec 1L/2 ahead                  369     0.92x     47% accepted, 1.94 tok/round, bar 47%
spec 1L/4 ahead                  323     0.80x     33% accepted, 2.33 tok/round, bar 41%
spec 1L/6 ahead                  252     0.63x     22% accepted, 2.33 tok/round, bar 34%
spec 2L/2 ahead                  266     0.66x     44% accepted, 1.89 tok/round, bar 71%
spec 2L/4 ahead                  223     0.56x     30% accepted, 2.19 tok/round, bar 65%
spec 2L/6 ahead                  190     0.47x     20% accepted, 2.19 tok/round, bar 56%
spec 3L/2 ahead                  316     0.79x     71% accepted, 2.43 tok/round, bar 95%
spec 3L/4 ahead                  243     0.61x     44% accepted, 2.77 tok/round, bar 86%
spec 3L/6 ahead                  202     0.50x     33% accepted, 3.00 tok/round, bar 77%
oracle 2 ahead                   837     2.09x     free and always right, 12 passes
oracle 4 ahead                  1071     2.67x     free and always right, 8 passes
oracle 6 ahead                  1500     3.74x     free and always right, 6 passes
```

All nine draft settings — three depths by three lookaheads — reproduced the
cached baseline token for token. That is the property worth having: the draft's
accuracy changes the speed and never the text, because a guess the target
disagrees with is discarded, not written. And it lost anyway. The best row is
one layer guessing two ahead at 0.92x — the cheapest draft there is, and still
just under the cache it has to beat.

The `bar` column is what the round's own prices say it must clear. A round
spends one pass over every guess plus one pass to verify them, and returns one
token even when every guess is wrong, so the bar is `(guesses × guess + verify
− token) / (guesses × token)`. Built from three measured numbers, it says the
same thing for every row: a 1L guess costs a quarter of a target pass, a 3L
guess two thirds, and verifying five tokens costs 1.56 of a pass — a price
nothing else in the bench charges to the draft. Three layers guessing two ahead
therefore needs **95%** acceptance to pay, and is right 71% of the time. That is
why it lost, and it is a fact about prices rather than about the draft guessing
badly; it moves to another machine as three numbers instead of as a depth.

The oracle rows are there to say whether that is a fact about the machine or
about the draft. Handed the target's own continuation, and spending nothing to
produce it, the decoder reaches **3.74x** at six guesses ahead: 32 tokens in six
target passes instead of thirty-two, every guess accepted, 6.60 tokens per
round. So free drafting has 3.7x of headroom here, and the layer-truncated draft
is spending all of it to be right 33–71% of the time. The draft worth trying next
is the one that costs no forward pass at all — an n-gram or prompt-lookup drafter
— not a deeper one.

Two caveats, both stated rather than buried. Past `block_size` the target has no
position left, so the window has to slide — and sliding is a choice that changes
the text, because `infer.Decoder` re-reads `window - refresh + 1` tokens while a
loop that re-reads the whole window emits different tokens from there on. This
decoder makes `infer.Decoder`'s choice on `infer.Decoder`'s trigger, so its text
past the window is the served decoder's text at the same `refresh`, and the
tests hold it to that: 40 tokens past a 32-token window, three refreshes, six
draft settings, against the server's own `infer.Decoder`. The bench itself stays
inside the window, where a slide cannot confound the rate it is measuring. And
the same two-thread machine that made `--sustained` necessary moves these
numbers between runs — the uncached row has read 62, 79 and 193 tokens/s in
different sessions, and `cached` 134 and 401 — so read the ratio to `cached`,
the pass counts and the bar, not the absolute rate.

### Serving several replies at once

A server has a different problem from a terminal: eight people are waiting. The
cache saves work on the past, and the second lever is the present — a model pass
reads every weight to produce one row of output, so giving it eight rows costs a
little more than one row did, rather than eight times as much.
[`infer.py`](infer.py)'s
`BatchDecoder` decodes several prompts through one pass, padding the prompts to a
common width and masking the pads so a row's text is still exactly what it would
have been alone. `bench_decode.py` measures the two together:

```
rows x refresh          served/s  per-row/s   detail
1 row x refresh=1            123        123   81 window reads, 1.0x uncached
8 rows x refresh=1           188         24   81 window reads, 1.5x uncached
1 row x refresh=32           321        321   4 window reads, 2.5x uncached
2 rows x refresh=32          505        252   4 window reads, 3.9x uncached
4 rows x refresh=32          787        197   4 window reads, 6.1x uncached
8 rows x refresh=32         1178        147   4 window reads, 9.2x uncached
16 rows x refresh=32        1494         93   4 window reads, 11.6x uncached
4 mixed lengths              608        152   9 window reads
```

**Batch size does not beat the cache; it multiplies it.** Batching eight rows
*without* the cache serves 188 tokens/s — still less than one row *with* it, at
321 — so the cache is the larger lever and the one to have. But they compose:
cache plus eight rows is 1178 tokens/s, about 3.7× what the cache alone serves,
because each of the four window reads now serves eight replies. Sixteen rows
reaches 1494 and then flattens out: the machine has two threads to feed.

**Per reply, batching is slower.** Eight rows each run at 147 tokens/s against
321 alone, so a single user is better served alone and a batch only pays when
there is someone else waiting. Eight simultaneous 80-token replies finish in
0.54 s each; queued behind one decoder they would take 2.0 s for the last one.
That trade is why the server's batch limit defaults to 4 rather than 16, and why
it gathers for only 30 ms: a lone request should not pay much for company that
never arrives.

**Mixed lengths cost extra re-reads.** A batch shares one cache, so it re-reads
when the row closest to its window needs to; four rows with a very short prompt
among them is 608 tokens/s against 787 for four full ones. The text is
unaffected — that is what the padding mask buys — and a row that has not yet
filled its window is re-read whole rather than trimmed, so a short prompt keeps
its own window instead of inheriting a long sibling's.

**A minute later it is still fast, and that had to be checked.** Every number
above is the best of three runs of under a second, which is the right way to
compare two decoders and the wrong way to describe a machine: a peak is what a
warm start shows, and a plateau is what a long reply gets. `--sustained 60`
repeats the same cached decode for a minute and reports the second half
separately, with the error on the medians it compares:

```
rows   tokens  peak/s  plateau/s  drift      ±  verdict
   1    17838     321        298    2%  1.2%  steady
   8    61432    1120       1032    0%  1.1%  steady
```

Eight rows keep 3.5× one row for the whole minute, and neither drops by more
than the noise, so the batching claim is not an artefact of short runs. `±` is
the standard error of the two medians, and a drift below it is not a measurement
— which matters, because this machine is not quiet: the same 60-second command
once reported 496 tokens/s for its second half, and four runs straight after it
reported ~1000 with 0–6% drift. The first was another process competing for the
two threads, not a thermal limit, which is why the verdict needs the error
column and why the output ends with a per-second sparkline: a fall-off that does
not reproduce is not the machine.

**The server can now answer that about itself.** `--sustained` times a run the
bench started; a server is a different question, because someone else is using
it. The worker stamps every model pass into a five-second trailing window, and
`/api/info` reports it:

```
"throughput": {"window_s": 5.0, "span_s": 2.09, "tokens": 861,
               "tokens_per_second": 412.4, "total": 2361}
```

That sample is real: three 400-token replies in flight, decoded as one batch.
One reply alone on the same box reports 124–164 tokens/s in the same meter, so
batching still multiplies live throughput about threefold. The absolute numbers
sit below the bench's, and the difference is the path rather than the model: the
bare decoder runs at 326 tokens/s here, the server's own in-process batch at
240–254, and the rest is the cost of writing every token to a socket as its own
chunk. The meter reports what the server actually did, not what the decoder
could do — which is the point of having it report at all.

Three details make it honest rather than decorative. The span is
the time since the oldest token still inside the window, so a server busy for
two seconds is not divided by five and understated by 60%. A window that has
expired reports zero tokens and zero rate rather than the last rate it saw,
because an idle machine is not still decoding at its old speed — `total` keeps
the work that produced it. And the count is rows decoded, not replies: a row
whose client walked away is dropped from the batch before the next pass, so it
stops being counted at the moment it stops being work. That retirement is why
the meter falls rather than plateaus when the last browser in a batch closes —
`/api/info` reports how many rows have left that way under
`batch.retired`. While a reply is streaming, the page shows this number next to
"sampling…" — with three replies in flight it reads several times one row's
speed, which is the point of batching.

`--no-table` skips the sweeps, so a sustained run costs only the time you ask
for. `--refresh <n>` and `--spec <n>` are chat flags; the browser gets the cached,
batched decoder automatically.

## View the loss curve

```bash
.venv/bin/python render_curve.py
```

This writes `runs/loss_curve.svg` and a self-contained `runs/loss_curve.html`
that includes the generated sample. Open the HTML file in any browser. The chart
overlays the learning rate on a right-hand axis and marks where a resumed run
picked up.

`--run "label=path/to/metrics.json"` adds a row to the runs table, and can be
repeated. `--compare path` overlays another run's validation curve:

```bash
.venv/bin/python render_curve.py \
    --metrics runs/metrics.json \
    --baselines runs/bigram_baseline.json \
    --compare runs_baseline/metrics.json --compare-label "816K baseline" \
    --run "816K, 4 layers=runs_baseline/metrics.json" \
    --run "2.7M, constant lr=runs_larger/metrics.json" \
    --run "2.7M, + cosine decay=runs_v3/metrics.json" \
    --run "2.7M, + 2 h in one run=runs/metrics.json"
```

## Talk to it in a browser

```bash
.venv/bin/python serve.py                       # then open http://127.0.0.1:8765/
.venv/bin/python serve.py --checkpoint runs_v3/model.pt --port 9000
.venv/bin/python serve.py --open                # open the page for you
.venv/bin/python serve.py --batch 8             # up to eight replies per pass
.venv/bin/python serve.py --batch 1             # one at a time (the old shape)
```

One standard-library process: no framework, no build step, no new dependency.
It serves a single self-contained page (inline CSS and JS) and a small JSON API.
Sampling is not reimplemented — the server builds its replies from the same
`Sampler`, `Reply` and `BatchDecoder` that [`infer.py`](infer.py) and
`chat.py` use, so the browser, the terminal prompt and training-time sampling
share one set of rules, and the page says so.

Requests are batched. A worker thread gathers whatever arrived in the last 30 ms
(up to `--batch`, four by default) and decodes them together, one token per row
per pass — 8 concurrent replies measured 1178 tokens/s against 321 for one at a
time, and each reply is exactly what it would have been alone. `--batch 1` turns
it off; `--batch-wait` changes how long a request waits for company. A reply
whose browser closes is dropped from its batch before the next pass, so it stops
costing model time instead of being decoded to the end for nobody. `/api/info`
reports what the batching did (`batches`, `replies`, `largest`), how many rows
left that way (`retired`), and how fast it is going right now (`throughput`),
and every `done` event carries `batch`, the number of rows that shared its model
passes.

Tokens appear as they are sampled, not when the reply ends. The server writes
newline-delimited JSON over chunked transfer encoding, and the page appends each
chunk as it arrives:

```
{"t": "meta",  ...}                        what the reply is being made with
{"t": "chunk", "text": "..."}              text to append, as it is sampled
{"t": "done",  "text": ..., "steps": 8, "seconds": 0.6, "in_context": 41, ...}
{"t": "error", "message": "..."}           mid-stream, after the headers
```

NDJSON over `fetch` rather than Server-Sent Events, because `EventSource` cannot
POST the settings along with the prompt — and a `TextDecoder` over a stream is a
smaller cost than marshalling the request through a query string.

`done` also carries the two counts that make the context window honest.
`in_context` is every token written, but the model only reads the last
`block_size` of them: `dropped_tokens` is how many ended up outside the window,
and `dropped_prompt_tokens` is how many of the prompt alone never reached it. A
prompt longer than the window is the quiet case — without those numbers the page
would look as though the model had read all of it.

`boundary_chars` is the third piece of the same story: where that window begins,
as a character offset into the transcript the model was given, or `null` when the
offset cannot be placed in the text. It is measured from the visible tail rather
than from the dropped prefix, because a byte-level token can cut a multi-byte
character in half and the two ways of slicing then disagree by exactly that
character.

**The controls are the sampling controls**, wired to the same names the CLI uses:
temperature, top-k (0 disables it), top-p with an on/off toggle, repetition
penalty and its window, max new tokens, a stop string, and a seed. Four presets
— Default, Steady, Wild, Greedy — set them together. Because the server seeds
torch per request, a fixed seed makes a reply reproducible: the same text and the
same seed give the same continuation, which is what makes the page testable.

One control is not a sampling control: **Context** sets how many tokens of the
end of the text the model is actually given. `block_size` is what the checkpoint
was trained for and therefore a ceiling, not a requirement — the positional
embeddings cannot address more — so the control only ever shortens the window.
Dragging it moves the line in the transcript at once, without generating
anything, so the boundary is something you can watch travel up and down a
transcript while the replies lose the thread around it. Lower it far enough and
even the text you just typed partly falls outside.

Two conveniences worth knowing: **Stop** aborts a reply and keeps the part that
was already sampled, and **Tokens** shows how the tokenizer split the current
text into subwords (`the king` → `t | he | k | ing`), which is the browser's
version of `/tokens` in `chat.py`.

The window is stated rather than implied. A line under the title reads
`context window: 28/64 tokens in view`, and turns amber once the transcript is
longer than the model can read: `the last 64 tokens are what the model reads —
284 of 348 written are out of view`. When the prompt alone overflows it says so
in words — the opening of what you typed was never read. In the token view the
chips that have fallen out of the window are dimmed and dashed, so "what does
the model actually see" is something you can look at rather than infer.

The transcript carries the boundary itself. Once the window overflows, a dashed
rule appears where the model's memory begins — `outside the model's window · 730
tokens above` — and everything above it is dimmed, so the line between what the
model reads and what it has forgotten is a place on the page rather than a number
to hold in your head while reading. The offset is exact: the characters below the
line tokenise to precisely `block_size` tokens. Two things it deliberately does
not do. It is drawn only for a *completed* reply, because an abandoned one leaves
no boundary that was ever computed — and a line in the wrong place is worse than
no line. And its label is a CSS pseudo-element rather than text, because the
document's text is the transcript the next prompt is built from and that Copy
puts on the clipboard.

It binds to `127.0.0.1` by default. It serves whatever checkpoint you point it at
to anyone who can reach the port, so the flag is there if you want it elsewhere.
Loading a checkpoint takes a few seconds on this CPU, and the socket is not bound
until that finishes — the banner says so rather than leaving you refreshing.

## Watch it read

```bash
.venv/bin/python peek.py                          # then open http://127.0.0.1:8766/
.venv/bin/python peek.py --checkpoint runs_v3/model.pt --port 9001
```

`serve.py` answers what the model says. `peek.py` answers what it was doing
while it read, from the same weights, through the same `GPT.forward`:

- **the strip** — every token shaded by the bits the model was wrong by *before*
  it saw that token, `−log₂ p` for the token that actually came next. On the
  512-token BPE checkpoint a newline after `ROMEO:` costs it 0.09 bits; the `But`
  after it costs 5.97, which is what "no idea" looks like as a colour.
- **the gallery** — every head of the chosen layer at once, a thumbnail per
  head over the same window, so their different habits are compared by eye
  rather than one click apart. The white line across each tile is the token you
  are reading from, which is the one place all six can be compared at once, and
  the line under it names that head's strongest read from that token: on the
  Shakespeare window, from the question mark, head 2 reads `“M” 28%` where head
  4 reads `“:” 17%` and head 5 only itself. The caption follows the token you
  click, so the same six pictures answer “which head is doing what” for any
  position without opening one.
- **the matrix** — one square per reader/read pair for the chosen layer and
  head: rows are the token doing the reading, columns the tokens read, brightest
  where the attention is. The empty upper triangle is the causal mask as a
  shape rather than an assertion, and the gallery makes it plain that the six
  heads read for visibly different reasons.
- **the bars** — the distribution it holds for the next token, with its entropy
  in bits, so "how undecided is it" is a number rather than a feeling.

Attention leaves the model through an optional `capture` list on
`GPT.forward`, so nothing is recomputed: the weights are detached
after the softmax they were already computed for, and the logits are bit-identical
with and without it. The suite pins that, because a viewer that changed what it
looks at would be worse than no viewer at all.

A checkpoint's `block_size` is a hard ceiling, so a passage longer than the
window is read from its tail and the page says how many tokens fell outside it —
the same honesty the browser prompt applies to its context line. Everything runs
in one stdlib process with plain JavaScript on the page: no framework, no build
step, and the checkpoint never leaves the machine.

## Tests

```bash
.venv/bin/python test_all.py            # the whole suite, about 90 seconds
.venv/bin/python test_all.py TestBPE    # just one class
.venv/bin/python -m unittest test_peek  # the attention viewer
.venv/bin/python -m unittest test_archil_store  # the disk store, no key and no network

# What CI runs instead: the same suites, but a skip fails the run.
python ci_tests.py test_all test_peek test_greedy_spec
```

The suite runs on the standard library alone — no pytest — and covers the
properties the numbers above depend on — each of which has broken at least once,
and would quietly invalidate the results if it broke again:

- a BPE round-trip is lossless (including non-ASCII), deterministic, and the
  encoder never stops with a known merge still adjacent
- a checkpoint rebuilds the exact vocabulary its weights were trained against,
  including the legacy `itos`/`stoi` checkpoints written before the tokenizer
  was pluggable
- `sample_next` matches an independently written reference of its documented
  rules for every control, `top_k <= 0` disables the cutoff instead of crashing,
  and `generate` is exactly a loop over `sample_next`
- the cached decoder is the same function as the uncached one: `refresh=1`
  reproduces the reference loop's tokens exactly, no call ever reads a position
  past the window, and the speculative path reproduces the greedy sequence while
  the acceptance rule reproduces the target distribution (checked by histogram
  over 10,000 rounds, against a draft that disagrees with it), and the greedy
  bench's reference is the decoder the app serves — pinned to
  `infer.Decoder` at the page's own Greedy settings — with its mismatch
  verdict shown to fire on a deliberately corrupted emission
- a batched row is a solo row: every row of a mixed-length batch reproduces its
  own uncached decode token for token, no pad is ever attended to (including the
  pad that ends up between a short row's old tokens and its new ones), four rows
  cost the model calls of one, and overlapping browser requests really do share
  a batch — with a per-row RNG, so a seeded reply is unchanged by its company
- the bigram floor is measured on the same validation split as the model, so the
  two can honestly share one bits-per-character axis
- a resumed run keeps its history, records no duplicate point at the seam step,
  and does not jump back to the peak learning rate
- the web server serves a self-contained page, streams NDJSON chunks over
  chunked framing, rejects bad settings with a reason, and stops a reply when the
  browser walks away instead of sampling on into a dead socket
- the attention viewer observes without altering: capturing weights leaves the
  logits bit-identical, the published matrix is still causal and sums to one per
  row, the reported surprise matches the model's own probability for the token
  that came next, and a passage longer than the window reports what it dropped
- the window arithmetic the page reports is exact: a prompt of exactly
  `block_size` tokens drops nothing and one token more drops one, with the counts
  cross-checked against an independent `/api/tokens` encode
- the token view cannot be squeezed out of its own height: the layout contract
  that keeps it visible is resolved from the stylesheet the server actually
  sends — who shrinks, who caps, who yields — and the check is shown to fail on
  the layout that once collapsed the panel to about twelve pixels
- the window can be deliberately shortened but never stretched past what the
  checkpoint was trained for, and the crop is pinned where sampling noise cannot
  mask it — on the width of the tensors the model is actually handed — alongside
  a check that the preview the control asks for is exactly what a reply of the
  same window reports
- the edge of the model's window is a real place in the text, not a close one:
  the offset is cross-checked by slicing the same tokenisation two ways, holds
  for both tokenizers, and lands before the character when a byte-level token
  cuts one in half — and an offset that cannot be placed is refused, not guessed
- the label on that line cannot join the transcript: it comes from a
  pseudo-element, so the document's text stays exactly what the next prompt is
  built from and what Copy copies

## Fetching the corpus again

`data/input.txt` is Tiny Shakespeare from
[karpathy/char-rnn](https://github.com/karpathy/char-rnn):

```bash
curl -sSL -o data/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Results

Trained on this machine — CPU only, no GPU, no pretrained weights. Four runs,
same corpus, same context window and same model; the fourth is the third one
continued:

| Run | Params | Steps | Tokens seen | Wall clock | Val loss | Perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 816,128 | 1,534 | 1.6 M | 600 s | 2.0495 | 7.76 |
| Larger | 2,702,208 | 2,673 | 2.7 M | 2,400 s | 1.8249 | 6.20 |
| Larger, resumed with cosine decay | 2,702,208 | 4,206 | 4.3 M | 4,801 s | 1.7018 | 5.48 |
| **Larger, two more hours in one unattended run** | **2,702,208** | **14,706** | **25.8 M** | **11,930 s** | **1.5289** | **4.61** |

The first three stopped at their wall-clock budget rather than converging, so
they show where each got to in the time available. The fourth ran out of
*schedule* instead of time: it completed all 10,500 steps with 71 s of
its two-hour budget to spare, and the learning rate reached its floor of
3e-05 exactly as the steps ran out. It is the only run here that
finished what it set out to do.

```bash
# the long run: continue the cosine-decay checkpoint for two more hours
.venv/bin/python train.py --resume runs_v3/model.pt --out-dir runs \
    --max-iters 10500 --max-seconds 7200 --eval-interval 200 \
    --checkpoint-interval 1000 --sample-tokens 1200
```

Tripling the parameters and quadrupling the time bought **0.2246 nats**.
Replacing the constant rate with a warmup-then-cosine decay bought
**0.1231** more. Two further hours — 21.5 M tokens at
the default batch size of 32 — bought **0.1729**:

| What changed | Val loss |
| --- | --- |
| 816K params | 2.0495 |
| 3.3x the parameters | 1.8249 |
| + cosine decay instead of a constant rate | 1.7018 |
| + 2 h in one unattended run (25.8 M tokens) | **1.5289** |

Two things to know about that last number. It is the run's *final* evaluation;
the curve's minimum is 1.4797 at step 14,206, and over the last 2,400 steps
the validation loss bounced between 1.4797 and 1.5378 with no
trend left in it — a spread of 0.06 that is mostly
evaluation noise from scoring 20 sampled batches, so treat differences smaller
than that as noise and read the curve rather than one number. The batch size also
changed for this run (16 in the first three, where the flag was passed
explicitly, and the default 32 here), which is why the table counts tokens rather
than trusting steps: 21.5 M tokens in two hours against
4.3 M in the four hours before it, at
**3,017 tokens/s**.

The earlier runs are kept in `runs_baseline/` (the 816K model), `runs_larger/`
(the constant-rate 2.7M model) and `runs_v3/` (the same model after cosine
decay), so the curves can be drawn together; `runs/` holds the long run.

### How it compares

| Model | Val loss (nats) | Perplexity |
| --- | --- | --- |
| Uniform — guess any of the 65 characters | 4.1744 | 65.00 |
| Bigram — sees only the previous character | 2.4838 | 11.99 |
| **Transformer** — sees 64 characters | **1.5289** | **4.61** |

Context and attention are worth **0.955 nats** over the bigram floor.

### Character-level vs subword

A matched pair: identical model, batch size, context length, learning-rate
schedule and step budget — the only difference is the tokenizer. Both reached
1,000 steps and both finished with the learning rate at its floor.

| Run | Vocab | Params | Steps | Val loss | Perplexity | Bits/char |
| --- | --- | --- | --- | --- | --- | --- |
| Character-level | 65 | 2,702,208 | 1,000 | 2.1774 nats/char | 8.82 | 3.1413 |
| **Byte-level BPE** | **512** | **2,873,856** | **1,000** | **3.5878 nats/token** | **36.15** | **2.7269** |

Loss per token and perplexity are **not** comparable across these rows — a BPE
token is about two characters of text, and a uniform guess costs `ln 512 = 6.24`
nats under BPE but `ln 65 = 4.17` under characters. Bits per character is
computed from each run's own `chars_per_token` and is the only number that means
the same thing in both rows: **2.73 vs 3.14, a 13% improvement from the
tokenizer.**

The gap is stable rather than an artifact of where the runs happened to stop:

| Step | Char-level | BPE-512 | Gap |
| --- | --- | --- | --- |
| 800 | 3.1860 | 2.7531 | +0.4329 |
| 850 | 3.1677 | 2.7458 | +0.4219 |
| 900 | 3.1601 | 2.7428 | +0.4173 |
| 1,000 | 3.1274 | 2.7232 | +0.4042 |

(validation bits per character, from each run's own evaluation points)

**Two caveats, both cutting against the subword run**, so treat ~0.42 bits/char as
a conservative estimate rather than a measured effect:

- The character run reached 1,000 steps in two sessions, and the second one
  omitted `--batch-size`, so its last 150 steps ran at batch 32 instead of 16.
  From step 850 on it saw *more* tokens per step than the subword run, which is
  why the gap narrows slightly in the table above; up to step 850 the two are
  matched exactly.
- At equal *steps* a subword model has read more text: 1,000 steps is 1.74
  passes over the corpus versus 0.92 for characters.

What is structural rather than measured is that a subword model needs ~1.94x
fewer steps to cover the same text. Wall clock says nothing here — this machine's
speed varied by roughly 5x between the two sessions (2,496 tokens/s measured for
the character run against 530 for the subword one, while the character run was
simply running during a faster spell).

The more interesting result is what happens to the *floor*:

| Model | char-level | BPE-512 |
| --- | --- | --- |
| Uniform | 6.0224 | 4.7416 |
| Bigram — one token of history | 3.5834 | 2.7768 |
| Transformer — full context window | **3.1413** | **2.7269** |
| Attention's gain over its own bigram | **0.4421** | **0.0499** |

(all in bits per character, lower is better)

Switching the unit from characters to subwords improves the *trivial* bigram by
**0.807 bits/char** — more than the 0.442 that the whole transformer buys over a
bigram at the character level. And the BPE transformer is only 0.05 bits/char
above BPE's own bigram, while the character transformer sits 0.44 below its.

The reading: at the character level the model has to learn from scratch that `q`
precedes `u` and `t`,`h`,`e` come in that order; a subword vocabulary hands it
most of that for free, so there is much less left for attention to discover on
this corpus. Character-level modelling is the harder problem, and it is where the
architecture earns its keep. This is one corpus at one size with a single run per
configuration, so treat the sizes of these effects as indicative, not measured.

### Sample output

Generated at temperature 0.8, top-k 200, from a single newline seed, after the
two-hour run:

```text
I will cunnible sound on born: both helps
If she were repored? all this is cried,
Great to whom he prays heart them.

First Murderer:
Believe my needs: but I know with me confess
Whiles me confined.

ROMEO:
I do be, and not much this that I can past the
return of heir wills throne into her slowned
So with all vies twird and his heart in them
Of comminments, let's go see her with heaven?

LADY ady:
Go sink me be thus would in the lettern do prose.
As stoolf sweet by his flesh friend,
And never shall to the before I that for death.
It is true of my father man be a mouled a
resign or any foul honour by his poor willingbrows,
And waw, countenance, that sound it were weat;
and makes him in my so half fear it our friends,
And in deathful stand well thy law hold,
And all slowed them with me and thee and in hell.
Thy curses sharp and head blackard stow the air,
And which every hour made foesters than a straight
In the air the tributs of a brotherhing strunky?
Or my parlets, the droce of heart and die,
And women of my charge. It will not shame thy bajest
Inswerace with earlth all that arm than from you than brazen
To promiss the very stroke.

Provost:
No; therefore short canst breath from t
```

The register arrives. `First Murderer`, `ROMEO` and `Provost` are speakers that
occur in the corpus, the line breaks and punctuation land where Shakespeare puts
them, and most lines read as English — `Believe my needs: but I know with me
confess / Whiles me confined.` Two hours moved it from *words that look like
words* to *lines that read like lines*.

Sense is what did not arrive. `slowned`, `cunnible`, `bajest`, `strunky` and
`Inswerace` are inventions, and read end to end the sample is pleasant noise
rather than a scene. Two reasons, both structural rather than accidental: the
context window is 64 characters, which is not enough to remember who is speaking
or what was just said, and the model has now read the corpus 23 times,
so its training loss (1.235) has pulled well clear of its
validation loss (1.529). It is fitting this corpus rather than the language.
At this context length another few hours would buy a little more fluency, not
coherence — read the sample as "the model has learned to sound like Shakespeare",
not "the model has learned Shakespeare".

The same architecture with the BPE tokenizer, after 1,000 steps:

```text
TIZELUS:
Yes, Yer-What Which I done of So's didizenall

MENTESTIO:
ppange: myself, my lord, that loved jes bre you quarlie.

IVINIUS:
OMERBRY:
Preck, Yorse, good
HKING RICHE:
This co:
Now well sway theirst if thou pittan, leak, when in night; she is nothant.

OK upont as our you not he hadead in man upon,
Therest lets again, you, and your tells.
Se the entlembreritther; and it nothy them.

ISEENBENIUS:
And as my fold?

Here aroughter.

DY Ser:
My, OFallow it, sir, to do, the may, Ith, Ourness;
They are anou cause: by my
Theraciouser was beav I seght, like out the pard
```

Those two samples are no longer a fair fight and should not be read as one: the
character-level text above is from the long run (25.8 M tokens) and the subword
text from a 1,000-step run (1.7 M tokens), so the subword sample is the rougher of
the two. What the matched pair in *Character-level vs subword* measures is the
floor at equal steps — about 0.42 bits/char in the subword run's favour — and both
tokenizers beat their own bigram floor. No tokenizer setting buys coherence: the
context window and the size of the corpus are what bound it.

Curves are written to `runs/loss_curve.html` (the long character-level run, in
nats) and `runs_tok_bpe/loss_curve.html`, which overlays both tokenizers on one
bits-per-character axis. Training mechanics are explained in
[HOW_IT_WORKS.md](HOW_IT_WORKS.md).
