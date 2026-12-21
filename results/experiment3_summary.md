# Experiment 3 · Formal constraint adherence

Six runs use the same 50 prompts and Llama-3.2-3B-Instruct. C0 and C1 are single generations. C2–C5 use ReAct with MCP checks. C3 and C5 share three cached examples per prompt (evaluator, eight-line chunks).

[Full CSV](experiment3_summary.csv) · Regenerate with `python scripts/analyze_experiment3.py --report`.

![Strict accuracy by configuration](figures/exp3_comparison.png)

## First attempt and selected output

Full counts all 50 prompts. Constrained excludes two with no formal targets. The agent caps extracted lines at the requested length. Clean checks raw text. Component rates exclude unspecified targets. MAE measures the mean absolute syllable error per evaluated line. Other metrics are percentages.

### Exact syllable counts

| Run | Stage | Full | Constrained | Lines | Syl. line | Syl. stanza | MAE | Rhyme pair | Rhyme stanza | Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | single | 6.00 | 2.08 | 97.87 | 17.91 | 0.00 | 2.24 | 3.96 | 0.00 | 52.00 |
| C1 | single | 8.00 | 4.17 | 97.87 | 30.61 | 2.22 | 0.93 | 21.21 | 6.67 | 96.00 |
| C2 | first | 6.00 | 2.08 | 95.74 | 22.55 | 2.22 | 1.79 | 5.15 | 0.00 | 90.00 |
| C2 | final | 6.00 | 2.08 | 97.87 | 32.20 | 2.22 | 1.26 | 13.13 | 2.22 | 96.00 |
| C3 | first | 6.00 | 2.08 | 100.00 | 23.90 | 4.44 | 1.60 | 22.33 | 4.44 | 58.00 |
| C3 | final | 6.00 | 2.08 | 100.00 | 33.17 | 4.44 | 1.10 | 26.21 | 4.44 | 86.00 |
| C4 | first | 10.00 | 6.25 | 89.36 | 32.31 | 6.67 | 1.01 | 19.57 | 8.89 | 94.00 |
| C4 | final | 10.00 | 6.25 | 95.74 | 40.40 | 8.89 | 0.84 | 20.62 | 13.33 | 96.00 |
| C5 | first | 8.00 | 4.17 | 97.87 | 22.06 | 0.00 | 1.67 | 28.28 | 13.33 | 80.00 |
| C5 | final | 8.00 | 4.17 | 97.87 | 25.62 | 2.22 | 1.41 | 31.31 | 20.00 | 86.00 |

### Within one syllable

| Run | Stage | Full | Constrained | Lines | Syl. line | Syl. stanza | MAE | Rhyme pair | Rhyme stanza | Clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | single | 6.00 | 2.08 | 97.87 | 41.29 | 8.89 | 2.24 | 3.96 | 0.00 | 52.00 |
| C1 | single | 12.00 | 8.33 | 97.87 | 80.10 | 46.67 | 0.93 | 21.21 | 6.67 | 96.00 |
| C2 | first | 6.00 | 2.08 | 95.74 | 52.45 | 8.89 | 1.79 | 5.15 | 0.00 | 90.00 |
| C2 | final | 10.00 | 6.25 | 97.87 | 68.78 | 37.78 | 1.26 | 13.13 | 2.22 | 96.00 |
| C3 | first | 8.00 | 4.17 | 100.00 | 56.59 | 20.00 | 1.60 | 22.33 | 4.44 | 58.00 |
| C3 | final | 8.00 | 4.17 | 100.00 | 74.15 | 33.33 | 1.10 | 26.21 | 4.44 | 86.00 |
| C4 | first | 10.00 | 6.25 | 89.36 | 71.28 | 33.33 | 1.01 | 19.57 | 8.89 | 94.00 |
| C4 | final | 10.00 | 6.25 | 95.74 | 79.29 | 51.11 | 0.84 | 20.62 | 13.33 | 96.00 |
| C5 | first | 10.00 | 6.25 | 97.87 | 56.37 | 31.11 | 1.67 | 28.28 | 13.33 | 80.00 |
| C5 | final | 12.00 | 8.33 | 97.87 | 62.56 | 33.33 | 1.41 | 31.31 | 20.00 | 86.00 |

## Refinement

Gain is the change in full pass in percentage points. Improved measures the share of prompts with a lower selected penalty. Tolerance 1 re-scores the same outputs without changing the stopping rule or the selected attempt.

| Run | Tol | Mean attempts | Gain (pp) | First penalty | Selected penalty | Improved % | Repeat % | Stuck % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 0 | 3.82 | 0.00 | 11.30 | 8.74 | 68.00 | 20.00 | 6.00 |
| C2 | 1 | 3.82 | 4.00 | 10.08 | 7.24 | 62.00 | 20.00 | 6.00 |
| C3 | 0 | 3.82 | 0.00 | 9.92 | 7.60 | 56.00 | 16.00 | 2.00 |
| C3 | 1 | 3.82 | 0.00 | 8.58 | 5.92 | 52.00 | 16.00 | 2.00 |
| C4 | 0 | 3.70 | 0.00 | 8.32 | 7.18 | 36.00 | 78.00 | 54.00 |
| C4 | 1 | 3.70 | 0.00 | 6.80 | 5.64 | 26.00 | 78.00 | 54.00 |
| C5 | 0 | 3.76 | 0.00 | 9.98 | 8.76 | 44.00 | 86.00 | 46.00 |
| C5 | 1 | 3.76 | 2.00 | 8.58 | 7.26 | 32.00 | 86.00 | 46.00 |

Repeat counts prompts with any consecutive repetition. Stuck counts those ending in a failed repetition under the original strict check.

![Mean strict penalty by attempt](figures/exp3_iterations.png)

| Run | Attempt 1 | Attempt 2 | Attempt 3 | Attempt 4 |
| --- | ---: | ---: | ---: | ---: |
| C2 | 11.30 | 10.16 | 9.62 | 9.44 |
| C3 | 9.92 | 9.78 | 8.52 | 8.40 |
| C4 | 8.32 | 7.68 | 7.52 | 7.54 |
| C5 | 9.98 | 9.84 | 9.56 | 9.44 |

### Advisory sentiment

Only explicit mood targets qualify. No target means N/A even if the tool returns true by default. Sentiment does not affect full pass.

| Run | First n | Aligned % | Selected n | Aligned % |
| --- | ---: | ---: | ---: | ---: |
| C2 | 0 | N/A | 0 | N/A |
| C3 | 0 | N/A | 0 | N/A |
| C4 | 0 | N/A | 0 | N/A |
| C5 | 0 | N/A | 0 | N/A |

## Rhyme errors

![Pair counts and percentages](figures/exp3_rhymes.png)

The pooled breakdown uses single and selected outputs only. A pair with one or two empty endings is unresolved. A mismatch has two known but distinct endings. Wrong-length stanzas supply no evaluated pairs.

| Outcome | Pairs | % of evaluated pairs | % of failures |
| --- | ---: | ---: | ---: |
| Matched | 116 | 19.40 | N/A |
| Unresolved | 167 | 27.93 | 34.65 |
| Phonetic mismatch | 315 | 52.68 | 65.35 |

**482 failures among 598 pairs.** The two percentage columns below use failed pairs within each row as their denominator.

| Run | Stage | Matched | Failed | Unresolved | Mismatch | Unresolved % | Mismatch % | Wrong length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | single | 4 | 97 | 33 | 64 | 34.02 | 65.98 | 1 |
| C1 | single | 21 | 78 | 32 | 46 | 41.03 | 58.97 | 1 |
| C2 | first | 5 | 92 | 17 | 75 | 18.48 | 81.52 | 2 |
| C2 | final | 13 | 86 | 16 | 70 | 18.60 | 81.40 | 1 |
| C3 | first | 23 | 80 | 35 | 45 | 43.75 | 56.25 | 0 |
| C3 | final | 27 | 76 | 30 | 46 | 39.47 | 60.53 | 0 |
| C4 | first | 18 | 74 | 40 | 34 | 54.05 | 45.95 | 5 |
| C4 | final | 20 | 77 | 35 | 42 | 45.45 | 54.55 | 2 |
| C5 | first | 28 | 71 | 29 | 42 | 40.85 | 59.15 | 1 |
| C5 | final | 31 | 68 | 21 | 47 | 30.88 | 69.12 | 1 |

### Unresolved endings

Counts below refer to individual lines, once per stanza position. Both words in a failed pair may be unresolved. Categories use the local RoLEX lexicon.

| Reason | Lines |
| --- | ---: |
| Hyphenated form absent | 75 |
| Other absent word | 51 |
| Multiple phonetic tails | 36 |
| Unaligned entry | 21 |
| No word | 0 |
| Locally resolved despite empty saved tail | 0 |

## Selected examples

These examples illustrate changes in formal penalties. Repeated words can satisfy a rhyme check without improving the lyrics.

### Improvement | C2 | ID 12

Mă simt cam singur în ultima vreme. Poți să-mi scrii despre asta, cu rimă împerecheată, 4 versuri de 10 silabe?

Penalty by attempt (tol=0): 5 -> 5 -> 6 -> 2

Before (iteration 1, penalty 5)

> Singurătatea mea crește,<br>
> În noapte, oarecum se răzgândește,<br>
> Sărbătorile trec, fără mine,<br>
> În umbre, oarecum se închide.

Selected (iteration 4, penalty 2)

> Singurătatea mea crește și crește,<br>
> În noapte, oarecum se răzgândește,<br>
> Sărbătorile trec, fără mine,<br>
> În umbre, se răzgândește mine.

AABB is satisfied by repeating 'mine'. Both remaining syllable errors are +1.

### Improvement | C3 | ID 42

Mi-a promis că rămâne și a plecat. Un refren despre promisiuni încălcate, ABAB, 7 silabe, 4 versuri.

Penalty by attempt (tol=0): 13 -> 8 -> 6 -> 8

Before (iteration 1, penalty 13)

> Promisiuni încălcate,<br>
> Închise zilele de mâine,<br>
> Rămâi tu dar acolo unde ești,<br>
> Să-mbărbătezi și să măngâi poporul.

Selected (iteration 3, penalty 6)

> Promisiuni încălcate,<br>
> Închise zilele de mâne,<br>
> Rămâi tu dar acasă,<br>
> Să-ai gândul de mâine.

Lines 3 and 4 reach seven syllables. The selected third attempt has a lower penalty than the last.

### Improvement | C5 | ID 34

O strofă ABAB, 4 versuri, 8 silabe, optimistă, despre primăvară, când se trezește totul.

Penalty by attempt (tol=0): 5 -> 5 -> 5 -> 4

Before (iteration 1, penalty 5)

> Și când se trezește totul<br>
> Și când se trezește lumea,<br>
> Atunci, ca din vis, se-ntunecă<br>
> Un nor de dulce mistică.

Selected (iteration 4, penalty 4)

> Și când se trezește totul<br>
> Și când se trezește lumea,<br>
> Atunci, ca din vis, se face<br>
> Un nor de dulce mistică.

Line 3 drops from nine to eight syllables. Both ABAB pairs still fail.

### Failure | C4 | ID 9

Cânt la o petrecere sâmbătă și caut un refren vesel despre iubire. Ritm cât mai alert, 4 versuri, rimă AABB, 8 silabe.

Penalty by attempt (tol=0): 5 -> 5 -> 5 -> 5

Before (iteration 1, penalty 5)

> Și-ntr-o clipă, când mă uit<br>
> La fetele care mă uit,<br>
> Mă simt cum se-ntunecă-n mine<br>
> O inimă ce se desface-n mine.

Selected (iteration 1, penalty 5)

> Și-ntr-o clipă, când mă uit<br>
> La fetele care mă uit,<br>
> Mă simt cum se-ntunecă-n mine<br>
> O inimă ce se desface-n mine.

All four attempts repeat the same stanza. Line 4 stays three syllables above target.

### Failure | C3 | ID 10

Mă ajuți cu o strofă despre toamnă? 8 versuri, 8 silabe la fiecare, făcută din două catrene cu rimă încrucișată.

Penalty by attempt (tol=0): 11 -> 13 -> 13 -> 13

Before (iteration 1, penalty 11)

> Atât de tristă-i dimineața<br>
> Când plânge-o toamnă nouă,<br>
> Căderea vieții din copaci<br>
> Și frunze galbene mă plouă.<br>
> O lume-ntreagă simți cum moare<br>
> Într-o tulpină ce se-ndoaie,<br>
> În orice zvon o așteptare<br>
> Și-un vis în fiecare foaie.

Selected (iteration 1, penalty 11)

> Atât de tristă-i dimineața<br>
> Când plânge-o toamnă nouă,<br>
> Căderea vieții din copaci<br>
> Și frunze galbene mă plouă.<br>
> O lume-ntreagă simți cum moare<br>
> Într-o tulpină ce se-ndoaie,<br>
> În orice zvon o așteptare<br>
> Și-un vis în fiecare foaie.

RoLEX cannot resolve 'se-ndoaie' in pair D. Pair A has two distinct resolved endings.

### Failure | C2 | ID 4

Sunt plecat de acasă de 2 ani. Aș vrea un refren de 4 versuri despre dorul de casă, cu rimă încrucișată, și să fie în jur de 10 silabe fiecare vers.

Penalty by attempt (tol=0): 7 -> 6 -> 6 -> 5

Before (iteration 1, penalty 7)

> Dorul meu este mare,<br>
> În casă, am găzduițile mele,<br>
> Plecat de acasă, cu tristețe,<br>
> Sărbătorile, cu familie.

Selected (iteration 4, penalty 5)

> Dorul meu este foarte mare,<br>
> În casă, am găzduițile mele,<br>
> Plecat de acasă, cu soare,<br>
> Sărbătorile, cu dragostea.

The prompt asks for around ten syllables. All lines fit tolerance 1, but rhyme pair B still fails.
