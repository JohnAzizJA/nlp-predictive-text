# Predictive Text: Sentence Autocomplete with HMM, RNN, LSTM, GRU and Transformer Language Models

*NLP course project #9*

## 1. Problem

Typing on a phone or in an editor is faster when the system proposes what comes next. This project
builds such a system. From the text typed so far it:

1. **suggests the next word** (the top 3 candidates, with their probabilities),
2. **completes the word being typed** (`"the old ma"` → *man*, *matter*, …),
3. **completes the whole sentence** (greedy decoding until the end-of-sentence token).

People write differently, so a single model for "English" is not enough. Every model is first trained
on general English and then **personalised to one user's writing style**. Three authors play the users:
Jane Austen, G. K. Chesterton and William Shakespeare.

The course requires five sequence-model families: **HMM, RNN, LSTM, GRU and Transformer**. All five are
implemented and compared on exactly the same data, vocabulary, context length and test sentences.

## 2. Data

| Corpus | Role | Sentences (train / val / test) |
|---|---|---|
| Brown (NLTK), 15 genres, POS-tagged | general English | 40,365 / 4,486 / 11,213 |
| Austen: *Emma*, *Persuasion*, *Sense and Sensibility* | user 1 | 11,188 / 1,244 / 3,108 |
| Chesterton: *The Ball and the Cross*, *The Wisdom of Father Brown*, *The Man Who Was Thursday* | user 2 | 8,435 / 938 / 2,344 |
| Shakespeare: *Julius Caesar*, *Hamlet*, *Macbeth* | user 3 | 3,204 / 356 / 891 |

The data is split **by sentence** (80 % train / 20 % test, then 10 % of train for validation) with a
fixed seed. No test sentence is ever seen during training, and every model is evaluated on the same
test sentences.

## 3. Pre-processing

* **Cleaning**: lower-casing, removal of bracketed editorial notes (`[Emma by Jane Austen 1816]`),
  normalisation of curly quotes and whitespace.
* **Sentence tokenization**: NLTK Punkt (Gutenberg). Brown is already sentence-split.
* **Word tokenization**: a regular expression that keeps inner apostrophes (*don't*, *o'er*) and
  drops punctuation and digits. Brown is tokenized word by word so that every token keeps its POS tag.
  A hyphenated word such as *well-known* becomes two tokens that share the tag.
* **No stop-word removal, stemming or lemmatization.** An autocomplete system has to predict the real
  next word (*the*, *running*), and those steps would delete exactly what it must learn.
* **Vocabulary**: the 10,000 most frequent words in the training splits (min. frequency 2), plus
  `<pad>`, `<unk>` and `<eos>`.
* **Samples**: a sliding window over each sentence. The previous **20 words** (left-padded) form the
  input and the next word is the target. Every sentence ends in `<eos>`, so the models learn where
  sentences stop. Targets that are `<unk>` are skipped, since suggesting "unknown" is never useful.

## 4. Models

All five models solve the same problem: from the 20 previous words, output a probability distribution
over the 10,000-word vocabulary.

### 4.1 Hidden Markov Model

The HMM treats the sentence as words (observations) emitted by a hidden sequence of **part-of-speech
tags** (states):

P(w₁…w_T) = Σ over tag paths of π(s₁) B(s₁,w₁) ∏ A(s_{t-1},s_t) B(s_t,w_t)

* **States**: the Brown tags, simplified (`NN-TL` → `NN`). Tags seen fewer than 100 times are merged
  into one `X` state, and an `<EOS>` state emits the end-of-sentence token. This gives **84 states**.
* **General model**: supervised maximum-likelihood estimation from the tagged Brown training sentences
  (counting transitions and emissions), with add-k smoothing (k = 0.1 for transitions, 0.01 for
  emissions).
* **Prediction**: the **forward algorithm** runs over the context window and gives α, the belief over
  the tag of the last word. Then P(next word = w) = Σ_s' B(s',w) Σ_s A(s,s') α(s). If the window does
  not start at the beginning of the sentence, the first state is drawn from the tag marginal instead
  of π.
* **Personalisation**: the author texts are untagged, so the HMM is adapted with **Baum-Welch**
  (EM with the scaled forward-backward algorithm, 3 iterations). The general parameters act as a
  Dirichlet prior (MAP adaptation, 2,000 pseudo-counts per distribution). The states keep their POS
  meaning, and only the probabilities move towards the author's style.
* **Viterbi** decoding is implemented as well. The demo uses it to display the most likely tag of
  each typed word.

### 4.2 Simple RNN, LSTM and GRU

`Embedding(100) → recurrent layer(128) → Dropout(0.2) → Dense(10,000, softmax)`

* **RNN**: a single tanh (Elman) recurrent layer. It is the simplest recurrent model and is exposed to
  vanishing gradients.
* **LSTM**: a memory cell with input, forget and output gates.
* **GRU**: update and reset gates. It has fewer parameters than the LSTM and usually reaches similar
  quality.

### 4.3 Transformer

`token + learned position embedding(128) → 2 × [LayerNorm → causal multi-head self-attention (4 heads) → residual → LayerNorm → feed-forward(256, GELU) → residual] → LayerNorm → last position → Dropout → Dense(10,000, softmax)`

The causal mask lets each position attend only to earlier positions, as in a GPT-style decoder. The
prediction is read from the last position, which has attended to the whole context.

### 4.4 Training (neural models)

* Loss: sparse categorical cross-entropy. Optimiser: Adam with gradient clipping (norm 1.0). Batch
  size: 512.
* **General model**: up to 10 epochs on Brown, learning rate 1e-3, early stopping on validation loss
  (patience 2, best weights restored).
* **Personalised model**: a copy of the general model fine-tuned on the author's training sentences
  for up to 6 epochs at a lower learning rate (3e-4), with the same early stopping. This is transfer
  learning: the general knowledge of English is kept and the style is learned on top of it.

### 4.5 Baseline

A frequency baseline always predicts the most frequent training words (*the*, *of*, *and*). Any useful
model must beat it.

## 5. Evaluation metrics

* **Top-1 accuracy**: the first suggestion is the true next word.
* **Top-3 accuracy**: the true word is among the three suggestions. This is the metric closest to the
  user experience, since three suggestion buttons are shown.
* **Perplexity**: exp of the average negative log-likelihood of the true word (lower is better).
  It measures the whole distribution, not only the top guesses.
* **Confusion matrix and macro precision / recall / F1** over the 15 most frequent test words.

## 6. Results

Every number below is on the held-out **test** sets. The full table, including macro precision and
recall, is in [`results/metrics/metrics.md`](../results/metrics/metrics.md).

### 6.1 General models on general English (Brown test set, 196k predictions)

| Model | Parameters | Top-1 acc. | Top-3 acc. | Perplexity | Macro F1 (top-15 words) |
|---|---:|---:|---:|---:|---:|
| Frequency baseline | – | 0.072 | 0.166 | – | – |
| HMM | 0.85 M | 0.109 | 0.217 | 408 | 0.053 |
| RNN | 2.32 M | 0.175 | 0.292 | 231 | 0.176 |
| LSTM | 2.41 M | 0.176 | 0.291 | 236 | 0.178 |
| **GRU** | 2.38 M | **0.182** | **0.302** | 208 | **0.193** |
| **Transformer** | 2.84 M | 0.180 | 0.299 | **207** | 0.191 |

![Top-3 accuracy of every model family](../results/figures/comparison_top3_accuracy.png)

### 6.2 Personalisation: general vs personalised model on each author

Top-3 accuracy (general → personalised) and perplexity (general → personalised):

| Model | Austen top-3 | Austen ppl | Chesterton top-3 | Chesterton ppl | Shakespeare top-3 | Shakespeare ppl |
|---|---|---|---|---|---|---|
| HMM | 0.176 → 0.208 | 434 → 218 | 0.209 → 0.224 | 393 → 255 | 0.153 → 0.163 | 1035 → 300 |
| RNN | 0.233 → 0.295 | 343 → 125 | 0.273 → 0.304 | 279 → 153 | 0.183 → 0.226 | 1953 → 215 |
| LSTM | 0.236 → 0.289 | 360 → 142 | 0.277 → 0.300 | 286 → 171 | 0.184 → 0.213 | 2264 → 299 |
| GRU | 0.246 → 0.305 | 318 → 117 | 0.284 → 0.312 | 261 → 144 | 0.187 → 0.227 | 1964 → 213 |
| **Transformer** | 0.247 → **0.312** | 309 → **105** | 0.280 → **0.315** | 257 → **131** | 0.186 → **0.242** | 1737 → **174** |

![Perplexity, general vs personalised](../results/figures/personalisation_perplexity.png)

![Perplexity of every model family](../results/figures/comparison_perplexity.png)

### 6.3 Example completions (greedy decoding)

| Prompt | Model | General | Austen | Shakespeare |
|---|---|---|---|---|
| *she was very* | Transformer | well in the house | much to be sure that she had been so much in the | well |
| *i do not think that* | Transformer | i said | i am sure i have been so much in the world | i am not to be my lord |
| *what is the* | Transformer | same thing is to be done | matter of the world | matter |
| *my lord i* | Transformer | was a good thing | have been so much in the world | am not to my selfe |
| *what is the* | HMM | first | other | lord |

All prompts and models are in [`results/metrics/examples.md`](../results/metrics/examples.md).

### 6.4 Training

![Training curves](../results/figures/training_curves.png)

The neural models reach their best validation loss after 5–10 epochs on Brown (Transformer 5,
RNN 8, GRU 9, LSTM 10), and early stopping restores those weights. After that point the training loss keeps falling while the validation loss
stays flat, which is the start of over-fitting. The Transformer reaches the lowest validation loss
(5.35, just ahead of the GRU at 5.36; RNN 5.46, LSTM 5.47) and does so fastest (epoch 5).

The HMM needs no gradient descent. The general model is estimated by counting in **2.5 s**, and each
author adaptation (3 Baum-Welch iterations) takes 8–40 s on a CPU. On an NVIDIA GTX 1650 GPU the
neural general models take 7.5 minutes (LSTM, GRU), 9.6 minutes (RNN) and 14 minutes (Transformer),
and each author fine-tune 0.3–4.5 minutes.

![HMM transition matrix](../results/figures/hmm_transitions.png)

The learned HMM transitions are good English grammar. A determiner (`AT`) is followed by a noun 52 %
of the time and by an adjective 22 %. A possessive pronoun (`PP$`) behaves like a determiner. A
subject pronoun (`PPS`, *he*/*she*) is followed by a past-tense verb 34 % of the time. Nouns end a
sentence about 14 % of the time.

### 6.5 Robustness: random seeds and a longer context

The final models use a 20-word context. This section shows why, and how stable the results are.
Each neural family was trained with **3 random seeds** (42, 1, 2) and with both a **5-word** and a
**20-word** context (`python -m predictive_text.experiments`). The data split stays fixed,
so only the weight initialisation and batch order change and every run is tested on the same
sentences. The HMM has no random seed; it was evaluated with both window lengths. Full tables, with
mean ± standard deviation, are in
[`results/experiments/summary.md`](../results/experiments/summary.md).

![Context length and seeds](../results/figures/context_seed_top3_accuracy.png)

| Model | Brown top-3 (ctx 5 → 20) | Brown perplexity (ctx 5 → 20) | Austen top-3 (ctx 5 → 20) | Shakespeare perplexity (ctx 5 → 20) |
|---|---|---|---|---|
| HMM | 0.217 → 0.217 | 408 → 408 | 0.208 → 0.208 | 300 → 300 |
| RNN | 0.289 → 0.293 | 237 → 230 | 0.293 → 0.296 | 212 → 214 |
| LSTM | 0.292 → 0.292 | 235 → 234 | 0.289 → 0.289 | 299 → 305 |
| GRU | 0.294 → **0.302** | 225 → 209 | 0.298 → 0.304 | 219 → 211 |
| Transformer | 0.299 → 0.300 | 213 → **205** | 0.313 → **0.315** | 174 → **173** |

*(Mean over 3 seeds; the standard deviations are 0.000–0.004 top-3 accuracy and 0.2–3 perplexity,
except the LSTM on Shakespeare at 20 words, ± 28.)*

**Seeds hardly matter.** Changing the seed moves top-3 accuracy by about ± 0.001, far less than the
gaps between families (0.003–0.02). The ranking is therefore real, not luck: at 20 words,
GRU ≈ Transformer > RNN ≈ LSTM on Brown, the Transformer leads on every author, and the LSTM is reliably the weakest at adapting to
Shakespeare (perplexity 299 ± 7 vs 212–219 for the RNN and GRU).

**A longer context helps a little, and only some models.** The GRU gains most (Brown perplexity
225 → 209, top-3 0.294 → 0.302, now level with the Transformer on top-3). The Transformer and RNN
gain slightly, and the LSTM not at all. The HMM does not change at all. Its prediction passes
through one hidden tag state, and the forward algorithm forgets words more than a few positions
back. On 400 test sentences the average change in its next-word distribution between the two window
lengths is 0.0001, and its top-1 word changes for 0.02 % of the windows. The modest gains for the
neural models show that, at this data size, most of the predictable information lies in the last few
words. The 20-word window is never worse on average, so it was adopted for the final models
(sections 6.1–6.4).

## 7. Discussion

**1. Every model beats the baseline, and the neural models beat the HMM by a wide margin.**
The HMM only knows which *kind* of word comes next. Its prediction passes through one of 84 tag
states, so it cannot tell that *very* is likely after *she was* while *house* is not. It ends up
predicting the most frequent word of the predicted tag (*the first*, *the other*, *the man*). The
neural models condition on the actual words, which nearly halves perplexity (408 → 207–236) and
raises top-3 accuracy from 0.22 to 0.29–0.30. Giving the HMM a longer window does not help (6.5):
a first-order Markov state cannot keep information from far back.

**2. The Transformer is the best personalised model; on general English the GRU matches it.**
Self-attention lets the last position look at every earlier word directly, instead of through a
compressed recurrent state. On Brown the two are level: the GRU is slightly ahead on accuracy
(top-3 0.302 vs 0.299) and the Transformer on perplexity (207 vs 208). After personalisation the
Transformer leads on every author (Austen perplexity 105 vs 117 for the GRU; Shakespeare top-3 0.242
vs 0.227), so it adapts best from little data. Its completions also follow the author's style:
*"i am sure i have been so much in the world"* (Austen), *"am not to my selfe"* (Shakespeare's
spelling).

**3. Among the recurrent models the GRU is clearly best; RNN and LSTM are tied.**
The gates of the LSTM and GRU exist to carry information over long distances and to fight vanishing
gradients. With a 5-word context the three were within 0.005 top-3 accuracy (6.5). With 20 words the
GRU pulls ahead (Brown top-3 0.302 vs 0.292 and 0.291, perplexity 208 vs 231 and 236), while the
LSTM gains nothing. The seed experiment shows these gaps are stable (± 0.001 between seeds). The GRU
is better than the LSTM everywhere.
It has fewer parameters to adapt, which matters most on the smallest dataset (Shakespeare, 3,204
training sentences), where the LSTM adapts the least (perplexity 299 vs 213–215).

**4. Personalisation always helps, and most where the style is furthest from general English.**
Every model family improves on every author. For Austen and Chesterton, perplexity falls by a factor
of 1.5–3. For Shakespeare it falls by a factor of 3.5–10. His Early Modern English (*haue*, *selfe*,
*thou*, *my lord*) is almost absent from Brown, so the general models are very surprised by it
(perplexity up to 2,264), and fine-tuning gives the largest gain. Even the HMM, which never sees a tag
for these texts, learns the author's vocabulary through Baum-Welch: its Shakespeare model completes
almost every prompt with *lord*.

**5. Top-3 accuracy is the most relevant metric for the user.**
About one word in three (0.24–0.32) is among the three suggestions of the personalised Transformer,
so a user can accept a suggestion instead of typing roughly a third of the time. The top-15 confusion
matrices (`results/confusion/`) show where the rest goes. The model over-predicts *the*, the single
most frequent word: true *his* (73 %), *it* (62 %), *he* (53 %) and *a* (53 %) are all most often
predicted as *the*. The model knows a determiner or pronoun comes next but cannot tell which one.
*and* is often confused with the end of the sentence (40 %): after a complete clause, both are
plausible. The words with clear contexts are recognised well (*the* 77 %, *of* 65 % recall).

## 8. Limitations and future work

* **Context length.** Going from 5 to 20 words gave only small gains (best: GRU, Brown perplexity
  225 → 208). With more training data, or document-level rather than sentence-level context, a
  longer window would likely matter more.
* **Greedy decoding** repeats frequent phrases (*the world*, *a man*). Beam search or nucleus sampling
  would give more varied completions.
* **Authors stand in for users.** Real personalisation would adapt continuously from a user's own
  messages, with far less data than three novels.
* **Word-level vocabulary.** Words outside the 10,000-word vocabulary can never be suggested;
  sub-word tokenization (BPE) would remove that limit.
* **Combining models.** The HMM's grammatical view and the neural models' word view are
  complementary, so interpolating their probabilities is a natural next experiment.

## 9. Conclusion

All five model families required by the course were built, trained and evaluated on the same
predictive-text task, with a 20-word context. The ranking is clear: **Transformer ≈ GRU > RNN ≈ LSTM
≫ HMM > frequency baseline**, with the Transformer the best personalised model on every author. It
holds across 3 random seeds (± 0.001 top-3 accuracy). A 20-word context helps the GRU most and the
HMM not at all. Personalisation by fine-tuning (neural models) or by Baum-Welch (HMM) improves every
model on every author. It cuts perplexity by up to 11× and turns generic suggestions into ones that
follow the user's own style. The interactive demo (`streamlit run app.py`) lets you type with any
model family and writing style and compare them side by side.
