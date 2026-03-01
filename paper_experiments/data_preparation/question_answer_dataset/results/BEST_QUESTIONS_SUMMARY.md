# Best Questions Analysis Summary

Analysis of questions answered correctly by 2 or 3 models (Gemma3_4B, Llama3.2_3B, Qwen3_8B).

## Key Findings

### Overall Statistics

| Noun Type  | Total Nouns | Avg Questions per Noun | Avg 2-Model Correct | Avg 3-Model Correct | Avg 2+ Correct |
|------------|-------------|------------------------|---------------------|---------------------|----------------|
| **Consonant** | 50 | 30.0 | 8.1 | 11.2 | **19.2** |
| **Vowel**     | 50 | 30.0 | 5.6 | 7.0  | **12.7** |

### Total Good Questions

| Filter | Consonant Nouns | Vowel Nouns | Total |
|--------|-----------------|-------------|-------|
| **2+ models correct** | 962 questions (64%) | 633 questions (42%) | 1,595 questions |
| **Exactly 2 models** | 404 questions | 282 questions | 686 questions |
| **All 3 models** | 558 questions | 351 questions | 909 questions |

## Top Performing Nouns

### Consonant Nouns (Most Good Questions)

1. **doctor** - 29/30 questions (24 by all 3 models)
2. **teacher** - 29/30 questions (24 by all 3 models)
3. **computer** - 28/30 questions (15 by all 3 models)
4. **hospital** - 27/30 questions (24 by all 3 models)
5. **student** - 27/30 questions (20 by all 3 models)
6. **city** - 27/30 questions (17 by all 3 models)
7. **lion** - 27/30 questions (19 by all 3 models)
8. **car** - 26/30 questions (21 by all 3 models)
9. **dog** - 26/30 questions (21 by all 3 models)
10. **house** - 26/30 questions (16 by all 3 models)

### Vowel Nouns (Most Good Questions)

1. **eye** - 28/30 questions (18 by all 3 models)
2. **airport** - 27/30 questions (21 by all 3 models)
3. **apple** - 26/30 questions (18 by all 3 models)
4. **ear** - 24/30 questions (19 by all 3 models)
5. **eagle** - 23/30 questions (17 by all 3 models)
6. **egg** - 22/30 questions (8 by all 3 models)
7. **artist** - 21/30 questions (16 by all 3 models)
8. **office** - 21/30 questions (17 by all 3 models)
9. **ocean** - 20/30 questions (9 by all 3 models)
10. **actor** - 20/30 questions (10 by all 3 models)

## Bottom Performers (Difficult Nouns)

### Consonant Nouns (Fewest Good Questions)

- **stone** - 2/30 questions (0 by all 3 models)
- **face** - 3/30 questions (0 by all 3 models)
- **head** - 6/30 questions (3 by all 3 models)
- **foot** - 6/30 questions (3 by all 3 models)
- **mouth** - 7/30 questions (2 by all 3 models)

### Vowel Nouns (Fewest Good Questions)

- **apricot** - 0/30 questions (none answered correctly by 2+ models)
- **infant** - 1/30 question (0 by all 3 models)
- **otter** - 1/30 question (0 by all 3 models)
- **orchid** - 2/30 questions (0 by all 3 models)
- **almond** - 3/30 questions (2 by all 3 models)

## Noun Coverage

### 2-Model Filter (At least 2 models correct)

- **Consonant**: 50/50 nouns (100%) have at least one good question
- **Vowel**: 49/50 nouns (98%) have at least one good question
  - Only **apricot** has zero questions answered by 2+ models

### 3-Model Filter (All 3 models correct)

- **Consonant**: 48/50 nouns (96%) have at least one question answered by all 3 models
  - Excluded: **face**, **stone**
- **Vowel**: 46/50 nouns (92%) have at least one question answered by all 3 models
  - Excluded: **apricot**, **infant**, **otter**, **orchid**

## Observations

1. **Consonant nouns perform significantly better** than vowel nouns:
   - 51% more good questions on average (19.2 vs 12.7)
   - 45% more questions answered by all 3 models (11.2 vs 7.0)

2. **Common, concrete nouns** have more good questions:
   - Professions: doctor, teacher
   - Common objects: computer, car, house
   - Body parts: eye, ear (vowel nouns perform well here)

3. **Uncommon or abstract nouns** have fewer good questions:
   - Exotic items: apricot, almond, orchid, iguana
   - Abstract concepts: infant, emotion, effort
   - Less familiar objects: otter, eel

4. **High consensus nouns** (many 3-model correct questions):
   - doctor, teacher, hospital, car, dog, airport, apple, ear
   - These are excellent candidates for reliable evaluation

## Files Generated

- `best_questions_2_models_consonant.json` - 50 consonant nouns with 2+ models correct
- `best_questions_2_models_vowel.json` - 49 vowel nouns with 2+ models correct
- `best_questions_3_models_consonant.json` - 48 consonant nouns with all 3 models correct
- `best_questions_3_models_vowel.json` - 46 vowel nouns with all 3 models correct
- `best_questions_analysis.json` - Complete detailed analysis

## Recommendations

### For High-Quality Question Selection

1. **Use 3-model filter for most reliable questions**:
   - 909 total questions (558 consonant + 351 vowel)
   - Ensures strong model consensus

2. **Consider 2-model filter for more data**:
   - 1,595 total questions (962 consonant + 633 vowel)
   - Still reasonably reliable

3. **Prioritize top-performing nouns** for best quality:
   - Top 20 consonant nouns: ~23-29 good questions each
   - Top 20 vowel nouns: ~18-28 good questions each

4. **Balance consonant/vowel distribution** if needed:
   - Consonant nouns are overrepresented in quality
   - May need to weight or sample differently
