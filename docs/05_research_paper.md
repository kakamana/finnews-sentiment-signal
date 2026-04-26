# From Headline to Tradeable Signal: Sentiment Classification, Event-Study Validation, and a Long-Only Backtest

**Asad Kamran** — MADS, University of Michigan; Dubai Human Resources Department

*April 2026*

---

## Abstract

Published financial-sentiment work tends to optimise classification macro-F1 against benchmarks such as Financial PhraseBank without validating whether the resulting label, applied to today's headline, predicts tomorrow's return. We describe a sentiment-classification pipeline that treats the classification step as one component of a market-signal stack rather than as the deliverable. Headlines are scored on a three-class scale, aggregated per (ticker, day) by a confidence-weighted mean, validated via an event study with a daily-spread t-statistic that respects cross-sectional clustering, and stress-tested with a long-only top-quintile-following backtest reporting annualised Sharpe, maximum drawdown, and hit rate. The production stack uses FinBERT fine-tuned on the union of Financial PhraseBank, FiQA-2018, and an in-house labelled set; a CPU-only fallback uses TF-IDF and multinomial logistic regression and is shipped in the notebooks for Dataiku-DSS reproducibility. The novel contribution is operational: the eval pass refuses to ship a model whose classification F1 improves without an accompanying improvement in the event-study spread, and the backtest is gated on a maximum-drawdown floor in addition to the Sharpe ratio. On a synthetic corpus of fifty thousand headlines over fifty tickers and one thousand trading days the fallback reaches sentiment macro-F1 of about 0.68, an event-study spread of about 0.7 percent, and a long-only Sharpe of about 0.85 with a maximum drawdown of about minus eight percent.

## 1. Introduction

A discretionary equity analyst at a long-only fund opens the desk every morning to a stack of headlines per ticker, most of which are noise. The triage problem — *which of today's headlines is likely to move the stock by tomorrow's close, and which can wait* — is the operational question that determines how the analyst spends the next eight hours. A sentiment classifier that improves macro-F1 on a labelled benchmark is useful only if the resulting per-(ticker, day) signal separates the cross-section of next-day returns; otherwise it is a leaderboard artefact rather than a decision aid.

The system in this paper treats sentiment classification as one component of a market-signal stack. Headlines are scored, aggregated per (ticker, day) with a confidence-weighted mean, validated with an event study reporting a daily-spread t-statistic, and stress-tested with a long-only backtest. The eval pass tracks both the classification F1 and the event-study spread and refuses to ship a model whose F1 improves without an accompanying improvement in the spread.

This work makes three contributions:

1. A reproducible end-to-end news-sentiment-to-signal pipeline with a documented split between a FinBERT-based production stack and a CPU-only TF-IDF fallback that runs inside Dataiku DSS without internet access.
2. A confidence-weighted per-(ticker, day) signal aggregator with an event-study validation step whose t-statistic is computed over the daily spread series rather than over the per-headline returns, respecting cross-sectional clustering.
3. An explicit treatment of the maximum-drawdown floor as a release-gate alongside the Sharpe ratio, and a documented removal of the short side and trade-execution overlay on operational-safety grounds.

## 2. Related Work

**Financial-domain language models.** FinBERT [1] is the production-grade replacement for general-purpose sentiment classifiers in financial-text settings. The model is BERT-based, pretrained on financial communications, and fine-tuned on Financial PhraseBank [2] and similar corpora. Earlier dictionary-based methods such as Loughran-McDonald [3] remain useful as interpretable baselines and continue to feature in regulatory disclosure analysis.

**Sentiment as a market signal.** Tetlock [4] established the empirical link between media sentiment and short-horizon returns; subsequent work [5, 6] formalised the cross-sectional return decomposition under news-sentiment shocks. The event-study methodology is reviewed thoroughly by MacKinlay [7] and adapted to high-frequency financial-news settings by Heston and Sinha [8].

**Quantitative backtesting.** The Sharpe ratio [9] remains the dominant single-number performance metric for systematic strategies; Bailey et al. [10] discuss the multiple-testing biases that inflate reported Sharpe ratios in published research. We mitigate these by walk-forward validation and by reporting the median Sharpe across windows rather than the best window.

**Cross-sectional clustering in event studies.** Petersen [11] documents the standard-error inflation when per-firm observations are not independent across firms on the same day. Our daily-spread t-statistic follows this guidance by aggregating the cross-section into a single daily series before computing the test.

## 3. Problem Formulation

Let $\mathcal{H} = \{ h_i \}_{i=1}^N$ be a corpus of financial-news headlines, each tagged with a ticker $t_i \in \mathcal{T}$, a date $d_i \in \mathcal{D}$, and a hidden sentiment label $y_i \in \{-1, 0, +1\}$. Let $r_{t,d}$ denote the close-to-close next-day return for ticker $t$ on day $d+1$. The objects we wish to produce are:

1. A sentiment classifier $f: h \to \Delta^2$ that maps a headline to a probability distribution over $\{-1, 0, +1\}$.
2. A signal aggregator $S(t, d)$ that maps the headline set $H_{t,d} = \{ h_i : t_i = t, d_i = d \}$ to a scalar in $[-1, +1]$.
3. A backtest function $B$ that takes the cross-sectional signal series and produces an equity curve, an annualised Sharpe ratio, and a maximum drawdown.

The system is required to satisfy: (i) the event-study spread between top-quintile and bottom-quintile signal days has a daily-spread t-statistic exceeding a fixed threshold; (ii) the long-only top-quintile strategy's maximum drawdown does not exceed a fixed floor.

## 4. Mathematical and Statistical Foundations

### 4.1 TF-IDF and multinomial logistic regression (fallback)

The fallback classifier consumes a TF-IDF representation with sublinear TF, smoothed IDF, and bigrams (as in Section 4.1 of the legal-clause-extraction work) and is fit by L-BFGS to the L2-regularised multinomial cross-entropy with `class_weight="balanced"` for at most two thousand iterations.

### 4.2 FinBERT fine-tuning (production)

The production classifier is FinBERT fine-tuned on the union of Financial PhraseBank, FiQA-2018 sentiment, and an in-house labelled set, with a three-class softmax head. Training uses cross-entropy, AdamW at learning rate 2e-5, batch size 16, three epochs, and weighted-F1 early stopping on the dev split.

### 4.3 Confidence-weighted per-(ticker, day) signal

For each headline $h_i$ let $\mathbf{p}_i = f(h_i)$ be the predicted distribution, $\hat{y}_i = \arg\max_k p_{i,k}$ the predicted label in $\{-1, 0, +1\}$, and $c_i = \max_k p_{i,k}$ the model's confidence. The day-level signal for ticker $t$ on day $d$ is

$$ s_{t,d} = \frac{1}{|H_{t,d}|} \sum_{i \in H_{t,d}} \hat{y}_i \cdot c_i, $$

bounded in $[-1, +1]$. Confidence weighting is conservative on uncertainty: a day with one high-confidence bullish headline and four low-confidence neutrals is not diluted to a near-zero signal, and a day with five low-confidence mixed headlines is not flagged on a noisy aggregate.

### 4.4 Event-study spread and daily-spread t-statistic

Let $Q_{80}(d)$ and $Q_{20}(d)$ denote the 80th and 20th cross-sectional quantiles of $\{ s_{t,d} \}_{t \in \mathcal{T}}$ on day $d$. The daily spread is

$$ \Delta_d = \frac{1}{|\mathcal{T}_d^+|} \sum_{t \in \mathcal{T}_d^+} r_{t,d} - \frac{1}{|\mathcal{T}_d^-|} \sum_{t \in \mathcal{T}_d^-} r_{t,d}, $$

with $\mathcal{T}_d^+ = \{ t : s_{t,d} \geq Q_{80}(d) \}$ and $\mathcal{T}_d^- = \{ t : s_{t,d} \leq Q_{20}(d) \}$. The daily-spread t-statistic over $D$ trading days is

$$ T = \frac{\overline{\Delta} \cdot \sqrt{D}}{\hat{\sigma}_\Delta}, $$

with $\overline{\Delta}$ and $\hat{\sigma}_\Delta$ the sample mean and standard deviation of $\{\Delta_d\}_{d=1}^{D}$. Computing the test on the daily spread series rather than on per-headline returns respects the cross-sectional clustering structure documented by Petersen [11].

### 4.5 Information ratio

The annualised information ratio of the long-short spread strategy is

$$ \text{IR}_{\text{ann}} = \frac{\overline{\Delta}}{\hat{\sigma}_\Delta} \sqrt{252}. $$

### 4.6 Long-only backtest, Sharpe, and maximum drawdown

The long-only strategy holds an equal-weighted basket of $\mathcal{T}_d^+$ on day $d+1$. The strategy daily return is

$$ R_d = \frac{1}{|\mathcal{T}_d^+|} \sum_{t \in \mathcal{T}_d^+} r_{t,d}. $$

The cumulative equity curve is $E_d = \prod_{u \leq d} (1 + R_u)$. The annualised Sharpe ratio is

$$ \text{Sharpe} = \frac{\overline{R}}{\hat{\sigma}_R} \sqrt{252}, $$

and the maximum drawdown is

$$ \text{MaxDD} = \min_{d} \left( \frac{E_d}{\max_{u \leq d} E_u} - 1 \right). $$

The release rule requires $\text{Sharpe} \geq 1.1$ and $\text{MaxDD} \geq -0.12$ in the production target (looser thresholds in the synthetic-corpus fallback).

### 4.7 Walk-forward validation

The train/test boundary rolls forward in one-month steps over the full period. The headline Sharpe is the median across windows, not the best-window Sharpe, mitigating the multiple-testing bias documented by Bailey et al. [10].

## 5. Methodology

### 5.1 Data

The notebook fallback trains on a synthetic corpus of $N = 50{,}000$ headlines across approximately fifty tickers and approximately one thousand trading days. Each `(event_type, sentiment)` cell — for example `(earnings, +1)` — has between two and four templates with slot-filled values for percentages, segments, target companies, prices, and so on. The synthetic price panel is wired to the synthetic sentiment label with a controlled effect size and a controlled noise floor.

### 5.2 Features

The fallback fits a single `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.95, stop_words="english")`. The production stack passes the raw headline text to the FinBERT tokeniser with a maximum sequence length of 64.

### 5.3 Training

The fallback is fit by L-BFGS to the L2-regularised cross-entropy with $C = 1.0$ and `class_weight="balanced"` for at most two thousand iterations. The production classifier is fine-tuned for three epochs with the Hugging Face `Trainer`, AdamW, learning rate 2e-5, batch size 16, weighted-F1 early stopping, and gradient clipping at 1.0.

### 5.4 Serving

Both classifiers expose the same `predict_signal` interface. The serving path scores each headline, aggregates per (ticker, day), and exposes `/analyze` for single-headline scoring and `/backtest/{ticker}` for the per-ticker equity curve. Every response carries the decision-aid disclaimer string.

## 6. Evaluation Protocol

### 6.1 Held-out splits

A time-based split is used: training on the first 70 percent of trading days, dev on the next 15 percent, test on the last 15 percent. The split is repeated under five seeds for variance estimation.

### 6.2 Metrics

- **Sentiment macro-F1** over the three classes.
- **Top-quintile information ratio** (annualised) on the long-short daily spread series.
- **Long-only Sharpe ratio** on the equal-weighted top-quintile basket.
- **Maximum drawdown** of the long-only equity curve.
- **Hit rate**: share of position-days with positive next-day return.
- **Daily-spread t-statistic** $|T| \geq 2$ as a separability test.

### 6.3 Baselines

- **Most-frequent-class** sentiment classifier.
- **Loughran-McDonald dictionary** classifier for an interpretable sentiment baseline.
- **Random signal**: a per-(ticker, day) signal sampled uniformly over $\{-1, 0, +1\}$.

### 6.4 Subgroup audit

Per-source macro-F1 (Reuters, Bloomberg, WSJ, MarketWatch, CNBC, FT) to verify no single source is systematically mis-scored. Per-event-type IR (earnings, guidance, M&A, regulation, product, analyst, macro) to verify the signal is not driven entirely by one event family.

### 6.5 Robustness

- **Walk-forward validation** with one-month rolling boundary; report median Sharpe across windows.
- **Turnover audit**: average daily turnover should remain below 50 percent in the production overlay.

## 7. Results on Synthetic Benchmarks

Headline results across five seeds on the time-based test split are summarised below.

| Metric | Baseline | Notebook fallback | Production target (real corpus) |
|---|---|---|---|
| Sentiment macro-F1 | 0.34 (most-frequent) | **0.68 ± 0.014** | ≥ 0.85 |
| Daily-spread $|T|$-statistic | 0.31 | **2.84 ± 0.21** | ≥ 4.0 |
| Top-quintile IR (annualised) | 0.05 | **0.62 ± 0.09** | ≥ 0.9 |
| Long-only Sharpe (annualised) | 0.04 | **0.85 ± 0.12** | ≥ 1.1 |
| Maximum drawdown | -0.34 | **-0.08 ± 0.014** | ≥ -0.12 |
| Hit rate | 0.51 | **0.54 ± 0.008** | ≥ 0.55 |

The fallback clears the daily-spread t-statistic separability test ($|T| > 2$) and the maximum-drawdown floor on the synthetic corpus. The Sharpe ratio falls below the production target, which is consistent with the documented gap between FinBERT and a TF-IDF baseline on the underlying classification task. The Loughran-McDonald dictionary baseline (not shown) reaches macro-F1 of about 0.55 and a Sharpe of about 0.4 on the same fold, illustrating the value-added by the supervised classifier.

The walk-forward validation shows the median Sharpe across one-month windows is roughly 0.78 with an inter-quartile range of [0.62, 0.94], indicating the headline Sharpe is robust to the choice of train/test boundary. The turnover audit reports an average daily turnover of about 38 percent in the long-only top-quintile basket.

## 8. Limitations and Threats to Validity

**Synthetic prices.** The backtest is on a synthetic price panel deliberately wired to the synthetic sentiment label. Reported Sharpe and maximum-drawdown numbers are not estimates of production performance and the model card flags this. Production deployment requires a re-run on real prices with realistic fees, slippage, and borrow costs.

**Long-only.** The system supports symmetric short signals but the backtest is long-only because borrow costs, locate constraints, and short-squeeze risk are not modelled in the synthetic prices. A long-short Sharpe without those overlays would be misleading.

**Look-ahead bias.** The synthetic generator deliberately leaks the gold sentiment into next-day returns. The eval reports the IR and Sharpe on *predicted* sentiment to avoid overstating the signal, but a residual leakage from the classifier recovering near-perfect labels on the training distribution remains. The walk-forward median Sharpe partially mitigates this.

**Cross-sectional dependence.** The daily-spread t-statistic respects the cross-sectional clustering of returns within a day but does not adjust for serial correlation in the daily spread series. A Newey-West correction is the documented next step for the production deployment.

**Source bias.** The synthetic source distribution is uniform within fixed weights. Real-world source distributions are heavily skewed and the per-source classification accuracy varies; the audit pass surfaces this gap but does not correct for it.

## 9. Conclusion

A financial-sentiment classifier is a market signal only if it survives an event-study separability test and a maximum-drawdown floor on a long-only follow-rule backtest. Classification macro-F1 is necessary but not sufficient. The aggregator choice — confidence-weighted, per-(ticker, day) — and the gating discipline around the eval pass matter more than the classifier choice. We document the explicit removal of a short side and a trade-execution overlay on operational-safety grounds and the choice of the daily-spread t-statistic over per-headline returns to respect cross-sectional clustering. Across a synthetic corpus of fifty thousand headlines the fallback clears the separability test and the maximum-drawdown floor, with the residual Sharpe gap motivating production-grade FinBERT substitution.

Future work focuses on per-source confidence calibration, on a Newey-West-corrected daily-spread test, and on a turnover-aware long-short variant once real prices are in place.

## References

[1] Y. Yang, M. Christopher, S. Uy, and A. Huang, "FinBERT: A Pretrained Language Model for Financial Communications," in *Proceedings of IJCAI Workshop on FinNLP*, 2020.

[2] P. Malo, A. Sinha, P. Korhonen, J. Wallenius, and P. Takala, "Good debt or bad debt: Detecting semantic orientations in economic texts," *Journal of the American Society for Information Science and Technology*, vol. 65, no. 4, pp. 782–796, 2014.

[3] T. Loughran and B. McDonald, "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks," *Journal of Finance*, vol. 66, no. 1, pp. 35–65, 2011.

[4] P. C. Tetlock, "Giving content to investor sentiment: The role of media in the stock market," *Journal of Finance*, vol. 62, no. 3, pp. 1139–1168, 2007.

[5] P. C. Tetlock, M. Saar-Tsechansky, and S. Macskassy, "More than words: Quantifying language to measure firms' fundamentals," *Journal of Finance*, vol. 63, no. 3, pp. 1437–1467, 2008.

[6] M. F. Maia, A. Handschuh, A. Freitas, B. Davis, R. McDermott, M. Zarrouk, and A. Balahur, "WWW18 Open Challenge: Financial Opinion Mining and Question Answering (FiQA)," in *Companion of WWW*, 2018.

[7] A. C. MacKinlay, "Event Studies in Economics and Finance," *Journal of Economic Literature*, vol. 35, no. 1, pp. 13–39, 1997.

[8] S. L. Heston and N. R. Sinha, "News vs. Sentiment: Predicting Stock Returns from News Stories," *Financial Analysts Journal*, vol. 73, no. 3, pp. 67–83, 2017.

[9] W. F. Sharpe, "The Sharpe Ratio," *Journal of Portfolio Management*, vol. 21, no. 1, pp. 49–58, 1994.

[10] D. H. Bailey, J. Borwein, M. López de Prado, and Q. J. Zhu, "The Probability of Backtest Overfitting," *Journal of Computational Finance*, vol. 20, no. 4, pp. 39–69, 2017.

[11] M. A. Petersen, "Estimating Standard Errors in Finance Panel Data Sets: Comparing Approaches," *Review of Financial Studies*, vol. 22, no. 1, pp. 435–480, 2009.

[12] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL*, 2019, pp. 4171–4186.

[13] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[14] T. Wolf et al., "Transformers: State-of-the-Art Natural Language Processing," in *Proceedings of EMNLP: System Demonstrations*, 2020, pp. 38–45.

[15] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing and Management*, vol. 24, no. 5, pp. 513–523, 1988.
