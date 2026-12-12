# Categorical, text, and embedding features

CTBoost can fit a preprocessing pipeline together with the booster. The pipeline is
serialized with the estimator and reused for validation and prediction.

These transformations add or prepare input features; they do not replace the
conditional-inference feature-selection and split-search mechanism used by
the tree learner.

## Categorical features

As of 0.1.65, `ctboost.train` and `Pool` retain the code order of inferred
pandas categorical columns. A prediction for one row uses the same codes as
a prediction for the whole frame. Keep the training column order when passing
a named frame. For example, the following check uses a batch containing just
one of the two cities seen during training.

```python
import ctboost
import numpy as np
import pandas as pd

frame = pd.DataFrame({"city": ["Berlin", "Oslo"] * 64})
pool = ctboost.Pool(frame, label=np.tile([0.0, 1.0], 64))
model = ctboost.train(pool, {"objective": "RMSE"}, num_boost_round=6)
np.testing.assert_array_equal(model.predict(frame.iloc[[1]]), model.predict(frame)[[1]])
```

For older low-level models without category metadata, supply the original
codes or the original pandas categorical dtype, including unused categories.
See [distributed training](distributed.md) for how workers share a vocabulary.

When fitting the sklearn estimators directly to a pandas DataFrame with the
default preprocessing options, CTBoost learns the category codes for object,
string, and categorical columns from the training frame. Validation and
prediction reuse those codes even for a single row or a different pandas
category order. Missing and unseen labels receive the pandas code `-1`.
Numbers and strings such as `1` and `"1"` stay distinct. Custom Python
category objects require stable, distinct type names and representations.

The fitted vocabulary travels with estimator and booster JSON and pickle
files. A model saved before vocabularies were recorded still requires its
original category ordering. For portable exports, numeric arrays, and
pre-encoded Pools, supply training codes directly. The inference manifest
lists the labels in code order under `pandas_category_labels` for each
inferred column.

Keep columns in their training order when two pandas names have the same text,
such as `1` and `"1"`, or when two columns share a name. Starting with 0.1.64,
new fits store a separate vocabulary for each such categorical column at its
original position. Use CTBoost 0.1.64 or later for raw pandas prediction
with these position-specific vocabularies. With a 0.1.63 model
that had multiple inferred categorical columns under one name, only the last
such column's vocabulary was saved. Supply the training codes for each earlier
categorical column or refit that model to recover raw-frame prediction.
When continuing training with a prepared `Pool`, pass the original categorical
column positions as `cat_features` along with the numeric codes.

```python
model = CTBoostClassifier(
    cat_features=["city", "segment"],
    ordered_ctr=True,
    one_hot_max_size=8,
    max_cat_threshold=64,
)
```

Available categorical transforms include one-hot values, smoothed target statistics,
ordered CTRs, feature combinations, and per-feature CTR configuration. Unknown and
missing values have deterministic routes.

Starting in 0.1.60, a positive `ctr_prior_strength` below one preserves the
unscaled target prior for first occurrences and unseen categories. Zero-prior
cold starts retain their previous behavior. Pipeline format 4 introduced this correction;
loaded older pipelines preserve their original smoothing until explicitly
refitted. See [deployment](deployment.md) for saved-model compatibility.

New pipelines now use format 5. Mean CTR priors, category totals, and ordered
prefix totals accumulate in double precision, then the resulting features are
checked and converted to float32. This reduces cancellation and accumulation
drift and permits a finite mean when its total exceeds the float32 range. It is
not exact summation for arbitrary target magnitudes. Frequency CTRs retain their
existing arithmetic. Loaded formats 1–4 keep their previous accumulation,
including during explicit refitting or warm-start replay; create a new pipeline
to use the improved precision.

Fitted pipelines record `categorical_key_encoding_version` in their state and
inference manifest. New fits use version 2, which keeps actual missing values,
literal strings such as `__ctboost_missing__` and `__ctboost_other__`, synthetic
"other" buckets, backslashes, and categorical-combination delimiters distinct.
Pipelines saved before this field existed load as version 1 and retain their
historical key behavior for prediction and warm starts. CTBoost model documents use
schema version 2 for new saves while the current runtime continues to read schema
version 1 artifacts.

## Text features

```python
model = CTBoostClassifier(
    text_features=["title", "description"],
    text_tokenizer="word",
    text_ngram_range=(1, 2),
    text_lowercase=True,
    text_feature_calcer="tfidf",
    text_min_token_count=2,
    text_max_dictionary_size=50_000,
)
```

Tokenizers are intentionally deterministic and dependency-free. CTBoost currently
provides word, whitespace, and character tokenization; count, binary, and raw
count-times-IDF features. It does not claim CatBoost's tokenizer/dictionary breadth.

## Embeddings

Fixed-width embedding columns can produce descriptive statistics and optional
target-supervised projections. Supervised projections must be fitted only on training
data. They are regularized correlation/ridge-style transforms, not ordered or
leave-one-out target encoders.
