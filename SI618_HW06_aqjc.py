# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "marimo==0.24.0",
#     "pandas==3.0.5",
#     "numpy==2.5.2",
#     "matplotlib==3.11.1",
#     "scikit-learn==1.9.0",
#     "pytest==9.1.1",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SI 618 - Homework 6: Predicting credit card default

    **Name:**
    **Uniqname:** aqjc

    This homework is due **Monday, November 23, before class (3:30 PM)**. The full spec is
    in `README.md`, and the rubric is in `RUBRIC.md`. Please read both before you
    start.

    Rename this file `SI618_HW06_<uniqname>.py` before you submit, and upload
    its HTML export alongside it.

    ### Working in marimo

    - A variable can be defined in only one cell, so give each new result a
      new name, such as `auc_depth_6`, or prefix a name with `_` to keep it
      inside its cell.
    - Add as many cells as you need, wherever you need them.
    - For written answers, edit the markdown cells marked *Your answer here*.
    - The tests at the end of each part check that your work has the right
      shape, not that it is right, so a green test does not mean that a part
      is complete.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (RocCurveDisplay, precision_score, recall_score,
                                 roc_auc_score)
    from sklearn.model_selection import (cross_val_predict, cross_val_score,
                                         cross_validate, train_test_split)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    return (
        DecisionTreeClassifier,
        LogisticRegression,
        RandomForestClassifier,
        RocCurveDisplay,
        StandardScaler,
        cross_val_predict,
        cross_val_score,
        cross_validate,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        precision_score,
        recall_score,
        roc_auc_score,
        train_test_split,
    )


@app.cell
def _():
    DATA_URL = (
        "https://raw.githubusercontent.com/umsi-data-science/data/main/"
        "credit_default.csv"
    )
    # Pass this to .rename(columns=...) when you load the file.
    RENAME = {"PAY_0": "PAY_1", "default payment next month": "default"}
    # The maximum depths to cross-validate in 3.1. None sets no maximum.
    DEPTHS = [2, 3, 4, 5, 6, 8, 10, None]
    # The values of min_samples_leaf to cross-validate in 3.2.
    LEAF_SIZES = [1, 5, 10, 20, 50, 100]
    # The thresholds to compare in 4.1.
    THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    return DATA_URL, DEPTHS, LEAF_SIZES, RENAME, THRESHOLDS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Part 1: Look at the data (15 points)

    ### 1.1 Load the card holders (5)
    """)
    return


@app.cell
def _(DATA_URL, RENAME, pd):
    # Load DATA_URL into `credit`, renaming the columns with RENAME. Show how many
    # card holders defaulted, and compute the accuracy of predicting no default
    # for every card holder.
    credit = pd.read_csv(DATA_URL).rename(columns=RENAME)
    baseline = float((credit["default"] == 0).mean())
    credit["default"].value_counts().rename("card holders"), baseline
    return baseline, credit


@app.cell(hide_code=True)
def _(baseline, credit, mo):
    mo.md(rf"""
    {credit["default"].sum():,} of the {len(credit):,} card holders
    ({credit["default"].mean():.1%}) defaulted in October 2005. Predicting no
    default for everyone is therefore right {baseline:.1%} of the time, which is
    the baseline accuracy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Codes the documentation does not list (10)
    """)
    return


@app.cell
def _(credit, pd):
    # Show how many card holders have each value of EDUCATION, MARRIAGE and PAY_1,
    # with the share of each value who defaulted.
    code_counts = {
        _column: credit.groupby(_column)["default"].agg(card_holders="size", default_rate="mean")
        for _column in ["EDUCATION", "MARRIAGE", "PAY_1"]
    }
    pd.concat(code_counts, names=["column", "value"]).round(3)
    return (code_counts,)


@app.cell(hide_code=True)
def _(code_counts, mo):
    _edu = code_counts["EDUCATION"]
    _mar = code_counts["MARRIAGE"]
    _pay = code_counts["PAY_1"]
    _edu_undoc = _edu.loc[[0, 5, 6], "card_holders"]
    mo.md(rf"""
    **EDUCATION.** The documentation lists 1 to 4, but the column also has 0
    ({_edu_undoc[0]} card holders), 5 ({_edu_undoc[5]}) and 6 ({_edu_undoc[6]}),
    {_edu_undoc.sum()} in all. *Decision: combine 0, 5 and 6 with 4, "others".*
    They are not graduate school, university or high school, which is what
    "others" already means, and together with 4 they are only
    {_edu_undoc.sum() + _edu.loc[4, "card_holders"]} card holders, too few to give
    the models a reliable category of their own. Their default rates
    ({_edu.loc[0, "default_rate"]:.0%}, {_edu.loc[5, "default_rate"]:.0%},
    {_edu.loc[6, "default_rate"]:.0%}) are low, like that of 4
    ({_edu.loc[4, "default_rate"]:.0%}), so merging them does not hide a different
    group. Dropping the rows would also have been defensible, but keeping them
    loses no card holders.

    **MARRIAGE.** The documentation lists 1 to 3, but {_mar.loc[0, "card_holders"]}
    card holders have 0. *Decision: combine 0 with 3, "others",* for the same
    reason: 0 is not married or single, and {_mar.loc[0, "card_holders"]} card
    holders are too few for a separate category. (In 2.3 I decide not to use
    this column in the models, but the clean data should still be consistent.)

    **PAY_1.** The documentation lists -1 and 1 to 9, but the column also has -2
    ({_pay.loc[-2, "card_holders"]:,} card holders) and 0
    ({_pay.loc[0, "card_holders"]:,}), together
    {(_pay.loc[-2, "card_holders"] + _pay.loc[0, "card_holders"]) / _pay["card_holders"].sum():.0%}
    of all card holders, and no one has 9. *Decision: keep -2 and 0 as they are.*
    They are far too common to be typing errors, and dropping them would throw
    away more than half the data. Their default rates,
    {_pay.loc[-2, "default_rate"]:.1%} and {_pay.loc[0, "default_rate"]:.1%}, are
    close to the {_pay.loc[-1, "default_rate"]:.1%} of -1, "paid on time", and far
    below the {_pay.loc[1, "default_rate"]:.1%} of 1, "one month late", so on the
    numeric scale they sit where they belong, at or below "on time". The most
    likely meanings, from discussions of this data set, are -2 for no balance to
    pay and 0 for paying the minimum on a revolving balance, both of which are
    "not late". The same codes appear in PAY_2 to PAY_6, and I keep them there
    for the same reason.
    """)
    return


@app.cell
def _(credit):
    # Apply your decisions to a copy of `credit`, and use `credit_clean` from here
    # on. A variable can be defined in only one cell, so `credit` itself stays as
    # loaded.
    credit_clean = credit.copy()
    credit_clean["EDUCATION"] = credit_clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    credit_clean["MARRIAGE"] = credit_clean["MARRIAGE"].replace({0: 3})
    (credit_clean["EDUCATION"].value_counts().sort_index(),
     credit_clean["MARRIAGE"].value_counts().sort_index())
    return (credit_clean,)


@app.cell(hide_code=True)
def _(baseline, credit, credit_clean, pd):
    def test_part_1():
        assert isinstance(credit_clean, pd.DataFrame), (
            "`credit_clean` should be a DataFrame: `credit` with your decisions from 1.2 applied."
        )
        assert isinstance(credit, pd.DataFrame), "`credit` should be a DataFrame."
        assert len(credit) == 30000, (
            "`credit` should have 30,000 rows, one per card holder, as loaded."
        )
        assert "default" in credit.columns and "PAY_1" in credit.columns, (
            "Rename the columns with RENAME when you load the file."
        )
        assert isinstance(baseline, float), "`baseline` should be a single number."
        assert 0.5 <= baseline <= 1, (
            "The baseline predicts no default for everyone, the more common class, "
            "so it is at least 0.5."
        )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Part 2: Logistic regression (20 points)

    ### 2.1 Split (3)
    """)
    return


@app.cell
def _(credit_clean, train_test_split):
    # Split `credit_clean`, putting a quarter of the card holders in the test set,
    # stratified by `default`, with random_state=618.
    train_credit, test_credit = train_test_split(
        credit_clean, test_size=0.25, stratify=credit_clean["default"], random_state=618)
    len(train_credit), len(test_credit)
    return test_credit, train_credit


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Accuracy and AUC (7)
    """)
    return


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    cross_validate,
    make_pipeline,
    train_credit,
):
    # Cross-validate a pipeline of StandardScaler and LogisticRegression with five
    # folds on the training set, scoring by accuracy and by AUC ("roc_auc"). Use
    # every column except ID and default as a feature.
    ALL_FEATURES = [_c for _c in train_credit.columns if _c not in ("ID", "default")]
    _scores = cross_validate(
        make_pipeline(StandardScaler(), LogisticRegression()),
        train_credit[ALL_FEATURES], train_credit["default"],
        cv=5, scoring=["accuracy", "roc_auc"])
    logistic_accuracy = float(_scores["test_accuracy"].mean())
    logistic_auc = float(_scores["test_roc_auc"].mean())
    logistic_accuracy, logistic_auc
    return ALL_FEATURES, logistic_accuracy, logistic_auc


@app.cell(hide_code=True)
def _(baseline, logistic_accuracy, logistic_auc, mo, train_credit):
    mo.md(rf"""
    Logistic regression is right about {logistic_accuracy:.1%} of the training
    card holders in cross-validation, only
    {(logistic_accuracy - baseline) * 100:.1f} percentage points above the
    {baseline:.1%} baseline of predicting no default for everyone. That small gap
    is not because the model has learned nothing; it is because accuracy is the
    wrong yardstick here. Only {train_credit["default"].mean():.0%} of card holders
    default, so accuracy is dominated by the non-defaulters: a model can score
    almost {baseline:.0%} while finding no defaulters at all. Accuracy also
    depends on a single threshold (0.5), whereas the bank will choose its own
    threshold in Part 4.

    AUC, {logistic_auc:.3f} here, measures instead how well the model *ranks*
    card holders: it is the probability that a randomly chosen defaulter gets a
    higher predicted probability than a randomly chosen non-defaulter, taken over
    every threshold at once. A model that ranks no better than chance has an AUC
    of 0.5 whatever the share of defaulters, so AUC is not inflated by the
    imbalance, and ranking is exactly what the bank needs to decide whom to call
    first. That makes it the better measure for comparing models on these data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Sex, marital status and age (10)
    """)
    return


@app.cell
def _(
    ALL_FEATURES,
    LogisticRegression,
    StandardScaler,
    cross_val_score,
    make_pipeline,
    train_credit,
):
    # Cross-validate the same pipeline without SEX, MARRIAGE and AGE, scoring by
    # AUC. Then set FEATURES_USED to the list of features you will use from here on.
    _without = [_c for _c in ALL_FEATURES if _c not in ("SEX", "MARRIAGE", "AGE")]
    logistic_auc_without = float(cross_val_score(
        make_pipeline(StandardScaler(), LogisticRegression()),
        train_credit[_without], train_credit["default"], cv=5, scoring="roc_auc").mean())
    FEATURES_USED = _without
    logistic_auc_without, FEATURES_USED
    return FEATURES_USED, logistic_auc_without


@app.cell(hide_code=True)
def _(logistic_auc, logistic_auc_without, mo):
    mo.md(rf"""
    Dropping sex, marital status and age changes the cross-validated AUC from
    {logistic_auc:.4f} to {logistic_auc_without:.4f}, a difference of
    {(logistic_auc - logistic_auc_without):.4f}, a tiny change on a scale where
    0.5 is chance and 1 is perfect. The three columns add almost nothing to the
    prediction once the model knows each card holder's credit limit, bills and
    repayment history.

    **Decision: my models will not use `SEX`, `MARRIAGE` or `AGE`.** The AUC
    alone would make this an easy choice, but the main reasons go beyond it:

    - *The law.* In the United States, the Equal Credit Opportunity Act prohibits
      lenders from discriminating on the basis of sex or marital status, and age
      is also on its list (with narrow exceptions). Taiwan, where these data come
      from, has its own rules, but a bank that uses these columns to decide whom
      to treat differently invites exactly the kind of discrimination such laws
      are written against.
    - *Fairness to the card holders.* Using sex or marital status would mean that
      two people with the same limit, bills and repayment record could be treated
      differently because one is a woman or single, which is not something they
      did and not something they can change.
    - *Explaining a call.* The bank's callers should be able to say why someone
      was called: "you were two months late in September" is a reason a customer
      can understand and act on; "you are a 25-year-old single man" is not.

    Dropping the columns does not guarantee that the model is fair, because other
    features, such as the credit limit, can be correlated with age or sex, but it
    removes the direct use of protected characteristics at a cost in AUC of almost
    nothing. `FEATURES_USED` is therefore every column except `ID`, `default`,
    `SEX`, `MARRIAGE` and `AGE`. I keep `EDUCATION`, which is not a protected
    characteristic under that law.
    """)
    return


@app.cell(hide_code=True)
def _(
    FEATURES_USED,
    logistic_accuracy,
    logistic_auc,
    logistic_auc_without,
    pd,
    test_credit,
    train_credit,
):
    def test_part_2():
        assert isinstance(train_credit, pd.DataFrame) and isinstance(test_credit, pd.DataFrame), (
            "`train_credit` and `test_credit` should be DataFrames."
        )
        _share = len(test_credit) / (len(train_credit) + len(test_credit))
        assert abs(_share - 0.25) < 0.001, (
            "A quarter of the card holders should be in the test set. Check `test_size`."
        )
        for _name, _value in [("logistic_accuracy", logistic_accuracy),
                              ("logistic_auc", logistic_auc),
                              ("logistic_auc_without", logistic_auc_without)]:
            assert isinstance(_value, float) and 0 <= _value <= 1, (
                f"`{_name}` should be a single number between 0 and 1, the mean over the folds."
            )
        assert isinstance(FEATURES_USED, list) and FEATURES_USED, (
            "`FEATURES_USED` should be a list of column names."
        )
        assert set(FEATURES_USED) <= set(train_credit.columns), (
            "Every name in `FEATURES_USED` should be a column of `train_credit`."
        )
        assert "default" not in FEATURES_USED and "ID" not in FEATURES_USED, (
            "`FEATURES_USED` should not include `default`, which is the target, or `ID`."
        )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Part 3: Trees and forests (25 points)

    ### 3.1 The depth of a tree (7)
    """)
    return


@app.cell
def _(
    DEPTHS,
    DecisionTreeClassifier,
    FEATURES_USED,
    cross_val_score,
    pd,
    train_credit,
):
    # Cross-validate a DecisionTreeClassifier with random_state=618 on
    # FEATURES_USED, with five folds and scoring by AUC, for every depth in DEPTHS.
    # Store the mean AUC for each depth in `depth_table`, in the order of DEPTHS.
    _rows = []
    for _depth in DEPTHS:
        _scores = cross_val_score(
            DecisionTreeClassifier(max_depth=_depth, random_state=618),
            train_credit[FEATURES_USED], train_credit["default"], cv=5, scoring="roc_auc")
        _rows.append({"max_depth": "None" if _depth is None else _depth,
                      "mean AUC": _scores.mean(), "sd across folds": _scores.std()})
    depth_table = pd.DataFrame(_rows).set_index("max_depth")
    best_depth = DEPTHS[int(depth_table["mean AUC"].to_numpy().argmax())]
    depth_table.round(4), best_depth
    return best_depth, depth_table


@app.cell
def _(depth_table, plt):
    # Plot the mean AUC against the depth.
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _labels = [str(_d) for _d in depth_table.index]
    _ax.plot(_labels, depth_table["mean AUC"], marker="o", color="black")
    _ax.set_xlabel("max_depth (None = no maximum)")
    _ax.set_ylabel("Mean cross-validated AUC")
    _ax.set_title("Decision tree: AUC by maximum depth")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(best_depth, depth_table, mo):
    _auc = depth_table["mean AUC"]
    _best = _auc.loc[best_depth]
    mo.md(rf"""
    I chose `best_depth` = {best_depth} because it has the highest mean
    cross-validated AUC, {_best:.3f}. The curve rises quickly from depth 2
    ({_auc.loc[2]:.3f}) to depth 5 ({_auc.loc[5]:.3f}) and depth 6, then falls at
    depth 8 ({_auc.loc[8]:.3f}) and 10 ({_auc.loc[10]:.3f}), and collapses to
    {_auc.loc["None"]:.3f} for a tree with no maximum depth. Shallow trees are too
    simple to use the repayment history fully; deep trees overfit, splitting
    until each leaf holds a handful of card holders, so their predicted
    probabilities are mostly 0 or 1 and reflect individual training card holders
    rather than patterns that carry over to new ones. Depth 5 is almost as good,
    {(_best - _auc.loc[5]):.3f} lower, so a simpler tree would also be
    defensible, but depth {best_depth} is where cross-validation says the balance
    between too simple and overfitting lies.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 The size of a forest's leaves (9)
    """)
    return


@app.cell
def _(
    FEATURES_USED,
    LEAF_SIZES,
    RandomForestClassifier,
    cross_val_score,
    pd,
    train_credit,
):
    # Cross-validate a RandomForestClassifier with n_estimators=300,
    # random_state=618 and n_jobs=-1, with five folds and scoring by AUC, for every
    # value of min_samples_leaf in LEAF_SIZES. Each value takes a few seconds.
    _rows = []
    for _leaf in LEAF_SIZES:
        _forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=_leaf,
                                         random_state=618, n_jobs=-1)
        _scores = cross_val_score(_forest, train_credit[FEATURES_USED],
                                  train_credit["default"], cv=5, scoring="roc_auc")
        _rows.append({"min_samples_leaf": _leaf, "mean AUC": _scores.mean(),
                      "sd across folds": _scores.std()})
    leaf_table = pd.DataFrame(_rows).set_index("min_samples_leaf")
    best_leaf = int(leaf_table["mean AUC"].idxmax())
    leaf_table.round(4), best_leaf
    return best_leaf, leaf_table


@app.cell
def _(leaf_table, plt):
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.plot(leaf_table.index, leaf_table["mean AUC"], marker="o", color="black")
    _ax.set_xscale("log")
    _ax.set_xticks(leaf_table.index, [str(_l) for _l in leaf_table.index])
    _ax.set_xlabel("min_samples_leaf (log scale)")
    _ax.set_ylabel("Mean cross-validated AUC")
    _ax.set_title("Random forest (300 trees): AUC by leaf size")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(best_leaf, depth_table, leaf_table, mo):
    _auc = leaf_table["mean AUC"]
    _runner_up = _auc.drop(best_leaf).idxmax()
    mo.md(rf"""
    I chose `best_leaf` = {best_leaf}, which has the highest mean AUC,
    {_auc.loc[best_leaf]:.4f}. The curve is nearly flat from 10 to 100
    ({_auc.loc[10]:.4f} to {_auc.max():.4f}); {_runner_up} is only
    {(_auc.loc[best_leaf] - _auc.loc[_runner_up]):.4f} lower, a difference well
    within the variation between folds, so any value in that range would do, and
    I simply take the best.

    The big change is at the small end: with leaves of a single card holder the
    forest's AUC is {_auc.loc[1]:.3f}, against {_auc.loc[best_leaf]:.3f} with
    leaves of {best_leaf}. With `min_samples_leaf=1`, each of the 300 trees grows
    until every leaf is pure, which is the unlimited tree of 3.1, the one whose
    AUC collapsed to {depth_table.loc["None", "mean AUC"]:.3f} because it
    memorises individual training card holders. Each such tree's probability for
    a new card holder is 0 or 1, decided by the one or two training card holders
    who fall in the same leaf. Averaging 300 of these trees helps a great deal,
    which is why the forest still beats every single tree, but each tree's vote is
    still noise-driven. Requiring at least {best_leaf} card holders per leaf stops
    the trees before they memorise: each leaf's probability is now the default
    rate of {best_leaf} or more similar card holders, which is less extreme and
    does not depend on any single person, so the averaged probabilities rank new
    card holders better. Past about 50, the leaves start to merge card holders who
    differ, and the AUC levels off and begins to fall slightly
    ({_auc.loc[100]:.4f} at 100).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Compare and choose (9)
    """)
    return


@app.cell
def _(
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
    StandardScaler,
    best_depth,
    best_leaf,
    make_pipeline,
):
    def make_model(name):
        """A fresh, unfitted copy of one of the three candidate models."""
        if name == "logistic regression":
            return make_pipeline(StandardScaler(), LogisticRegression())
        if name == "decision tree":
            return DecisionTreeClassifier(max_depth=best_depth, random_state=618)
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=best_leaf,
                                      random_state=618, n_jobs=-1)

    MODEL_NAMES = ["logistic regression", "decision tree", "random forest"]
    return MODEL_NAMES, make_model


@app.cell
def _(
    FEATURES_USED,
    MODEL_NAMES,
    RocCurveDisplay,
    best_depth,
    best_leaf,
    cross_val_predict,
    make_model,
    pd,
    plt,
    roc_auc_score,
    train_credit,
):
    # Use cross_val_predict with five folds and method="predict_proba" to get the
    # cross-validated probability of default from each of the three models. Plot
    # the three ROC curves on one figure, and show the three AUCs in one table.
    # Store the probabilities from the model you choose in `chosen_probabilities`.
    cv_probabilities = {
        _name: cross_val_predict(make_model(_name), train_credit[FEATURES_USED],
                                 train_credit["default"], cv=5,
                                 method="predict_proba")[:, 1]
        for _name in MODEL_NAMES
    }
    model_aucs = pd.Series(
        {_name: roc_auc_score(train_credit["default"], _p)
         for _name, _p in cv_probabilities.items()}, name="cross-validated AUC")

    _labels = {"logistic regression": "Logistic regression",
               "decision tree": f"Decision tree (max_depth={best_depth})",
               "random forest": f"Random forest (min_samples_leaf={best_leaf})"}
    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _name, _p in cv_probabilities.items():
        RocCurveDisplay.from_predictions(
            train_credit["default"], _p, ax=_ax,
            name=f"{_labels[_name]}, AUC = {model_aucs[_name]:.3f}")
    _ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    _ax.set_title("Cross-validated ROC curves, training card holders")
    _ax.legend(loc="lower right", fontsize=8)
    _fig.tight_layout()
    _fig
    return cv_probabilities, model_aucs


@app.cell
def _(model_aucs):
    model_aucs.round(4).to_frame()
    return


@app.cell
def _(cv_probabilities, model_aucs):
    chosen_model_name = str(model_aucs.idxmax())
    chosen_probabilities = cv_probabilities[chosen_model_name]
    chosen_model_name
    return chosen_model_name, chosen_probabilities


@app.cell(hide_code=True)
def _(chosen_model_name, mo, model_aucs):
    _others = model_aucs.drop(chosen_model_name)
    mo.md(rf"""
    I chose the **{chosen_model_name}**. Its cross-validated AUC is
    {model_aucs[chosen_model_name]:.3f}, against
    {model_aucs["logistic regression"]:.3f} for logistic regression and
    {model_aucs["decision tree"]:.3f} for the decision tree, and its ROC curve
    lies above both of the others across almost the whole range, so it is the best
    at ranking defaulters above non-defaulters whatever threshold the bank picks.
    The gap over the next best model,
    {(model_aucs[chosen_model_name] - _others.max()):.3f}, is several times the
    fold-to-fold standard deviations in 3.1 and 3.2, so it is not just noise.
    Logistic regression would be easier to explain, but it assumes that each
    feature raises or lowers the log-odds of default in a straight line, whereas
    the repayment codes clearly do not behave that way (a card holder who is one
    month late is much riskier than one who paid on time, but the codes -2, -1 and
    0 are about equally safe), and the forest can capture that. These
    probabilities are cross-validated, so each comes from a model that was not
    fitted to that card holder.
    """)
    return


@app.cell(hide_code=True)
def _(
    DEPTHS,
    LEAF_SIZES,
    best_depth,
    best_leaf,
    chosen_probabilities,
    depth_table,
    leaf_table,
    np,
    train_credit,
):
    def test_part_3():
        assert depth_table is not None and len(depth_table) == len(DEPTHS), (
            "`depth_table` should have one value for each depth in DEPTHS."
        )
        assert best_depth in DEPTHS, "`best_depth` should be one of the values in DEPTHS."
        assert leaf_table is not None and len(leaf_table) == len(LEAF_SIZES), (
            "`leaf_table` should have one value for each size in LEAF_SIZES."
        )
        assert best_leaf in LEAF_SIZES, "`best_leaf` should be one of the values in LEAF_SIZES."
        _p = np.asarray(chosen_probabilities)
        assert _p.ndim == 1 and len(_p) == len(train_credit), (
            "`chosen_probabilities` should have one probability per training card holder. "
            "Keep only the column for default, `[:, 1]`."
        )
        assert ((_p >= 0) & (_p <= 1)).all(), "Probabilities should lie between 0 and 1."

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Part 4: A threshold, and one test (20 points)

    ### 4.1 Choose a threshold (10)
    """)
    return


@app.cell
def _(
    THRESHOLDS,
    chosen_probabilities,
    pd,
    precision_score,
    recall_score,
    train_credit,
):
    # For every threshold in THRESHOLDS, compute from `chosen_probabilities` the
    # share of training card holders called, and the precision and recall of
    # calling them. Make `threshold_table` a DataFrame indexed by threshold, with
    # the columns "called", "precision" and "recall".
    _y = train_credit["default"]
    _rows = []
    for _threshold in THRESHOLDS:
        _called = chosen_probabilities >= _threshold
        _rows.append({"threshold": _threshold,
                      "called": _called.mean(),
                      "precision": precision_score(_y, _called),
                      "recall": recall_score(_y, _called)})
    threshold_table = pd.DataFrame(_rows).set_index("threshold")
    # The lowest threshold, which calls the most people and so finds the most
    # defaulters, among those that call at most 20% of card holders.
    chosen_threshold = float(threshold_table.index[threshold_table["called"] <= 0.20].min())
    threshold_table.round(3), chosen_threshold
    return chosen_threshold, threshold_table


@app.cell(hide_code=True)
def _(chosen_threshold, mo, threshold_table):
    _row = threshold_table.loc[chosen_threshold]
    _lower = threshold_table.index[threshold_table.index < chosen_threshold]
    _prev = threshold_table.loc[_lower.max()] if len(_lower) else None
    _prev_text = (f" The next lower threshold, {_lower.max():.2f}, would call "
                  f"{_prev['called']:.1%}, more than the bank can manage." if _prev is not None else "")
    mo.md(rf"""
    Recall can only rise as the threshold falls, so the threshold that finds the
    most defaulters within the bank's capacity is the lowest one that calls at
    most 20% of card holders: **{chosen_threshold:.2f}**, which calls
    {_row["called"]:.1%} of them.{_prev_text}

    For the callers, a precision of {_row["precision"]:.1%} means that roughly
    {round(_row["precision"] * 10)} of every 10 people they phone would otherwise
    have defaulted, and the other {10 - round(_row["precision"] * 10)} would have
    paid anyway, so they will spend a good share of their calls on people who did
    not need one, and the offer of a payment plan should be worded so that it
    does not offend a customer who was going to pay. A recall of
    {_row["recall"]:.1%} means the calls would reach about
    {round(_row["recall"] * 100)} of every 100 card holders who are about to
    default; the other {100 - round(_row["recall"] * 100)} would not be called at
    all, so the calls can reduce defaults but not prevent most of them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 Test once (10)
    """)
    return


@app.cell
def _(
    FEATURES_USED,
    chosen_model_name,
    chosen_threshold,
    make_model,
    precision_score,
    recall_score,
    roc_auc_score,
    test_credit,
    train_credit,
):
    # Fit your chosen model to all the training card holders, and compute on the
    # test card holders its AUC, and the share called, the precision and the
    # recall at `chosen_threshold`. Make `test_results` a dict with the keys
    # "auc", "called", "precision" and "recall".
    final_model = make_model(chosen_model_name)
    final_model.fit(train_credit[FEATURES_USED], train_credit["default"])
    _test_p = final_model.predict_proba(test_credit[FEATURES_USED])[:, 1]
    _test_called = _test_p >= chosen_threshold
    _y_test = test_credit["default"]
    test_results = {
        "auc": float(roc_auc_score(_y_test, _test_p)),
        "called": float(_test_called.mean()),
        "precision": float(precision_score(_y_test, _test_called)),
        "recall": float(recall_score(_y_test, _test_called)),
    }
    test_results
    return (test_results,)


@app.cell
def _(chosen_model_name, chosen_threshold, model_aucs, pd, test_results, threshold_table):
    test_comparison = pd.DataFrame({
        "cross-validated (training)": [model_aucs[chosen_model_name],
                                       *threshold_table.loc[chosen_threshold,
                                                            ["called", "precision", "recall"]]],
        "test": [test_results[_k] for _k in ["auc", "called", "precision", "recall"]],
    }, index=["auc", "called", "precision", "recall"])
    test_comparison["difference"] = test_comparison["test"] - test_comparison["cross-validated (training)"]
    test_comparison.round(3)
    return (test_comparison,)


@app.cell(hide_code=True)
def _(chosen_threshold, mo, test_comparison, test_credit):
    _cv = test_comparison["cross-validated (training)"]
    _t = test_comparison["test"]
    _diff = test_comparison["difference"].abs()
    mo.md(rf"""
    Tested once on the {len(test_credit):,} test card holders, with the threshold
    fixed at {chosen_threshold:.2f} beforehand, the model's numbers are close to
    their cross-validated estimates:

    - **AUC:** {_t["auc"]:.3f} on the test set against {_cv["auc"]:.3f} in
      cross-validation.
    - **Share called:** {_t["called"]:.1%} against {_cv["called"]:.1%}, so the
      threshold keeps the calls within the bank's 20% limit on new card holders
      too.
    - **Precision:** {_t["precision"]:.1%} against {_cv["precision"]:.1%}.
    - **Recall:** {_t["recall"]:.1%} against {_cv["recall"]:.1%}.

    None of the four differs by more than {_diff.max() * 100:.1f} percentage
    points (or {_diff["auc"]:.3f} in AUC), which is the size of difference one
    would expect from a different sample of {len(test_credit):,} card holders, so
    the cross-validated estimates were not optimistic. I would report the test
    numbers: they come from card holders the model never saw and that played no
    part in choosing the model, its settings or the threshold, so they are the
    fairest estimate of what the bank would see next month. The cross-validated
    numbers were used to make those choices and so are slightly less trustworthy
    as a final estimate, even though here they agree.
    """)
    return


@app.cell(hide_code=True)
def _(THRESHOLDS, chosen_threshold, pd, test_results, threshold_table):
    def test_part_4():
        assert isinstance(threshold_table, pd.DataFrame), "`threshold_table` should be a DataFrame."
        assert len(threshold_table) == len(THRESHOLDS), (
            "`threshold_table` should have one row for each threshold in THRESHOLDS."
        )
        assert {"called", "precision", "recall"} <= set(threshold_table.columns), (
            '`threshold_table` needs the columns "called", "precision" and "recall".'
        )
        assert chosen_threshold in THRESHOLDS, (
            "`chosen_threshold` should be one of the values in THRESHOLDS."
        )
        assert isinstance(test_results, dict), "`test_results` should be a dict."
        assert set(test_results) == {"auc", "called", "precision", "recall"}, (
            '`test_results` should have exactly the keys "auc", "called", "precision" and "recall".'
        )
        for _key, _value in test_results.items():
            assert 0 <= _value <= 1, f'`test_results["{_key}"]` should be between 0 and 1.'

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Part 5: Summary for a credit manager (20 points)
    """)
    return


@app.cell(hide_code=True)
def _(
    baseline,
    code_counts,
    logistic_auc,
    logistic_auc_without,
    mo,
    test_credit,
    test_results,
):
    _late = code_counts["PAY_1"]["default_rate"]
    _called = test_results["called"]
    _precision = test_results["precision"]
    _recall = test_results["recall"]
    _per_1000_called = round(_called * 1000)
    _wasted = round(_per_1000_called * (1 - _precision))
    _caught = _per_1000_called - _wasted
    _defaulters_per_1000 = round((1 - baseline) * 1000)
    _missed = _defaulters_per_1000 - _caught
    mo.md(rf"""
    - **Question:** Can we use our customers' credit limits, bills and recent
      payment records to pick out, a month ahead, the card holders most likely to
      miss a payment, so that our staff can call them first?
    - **Finding:** Yes, partly: calling the {_called:.0%} of customers the method
      ranks as most at risk would reach about {_recall:.0%} of the people who
      would otherwise default, and about {_precision:.0%} of those called would
      indeed have defaulted, far more than the {1 - baseline:.0%} we would reach
      by calling customers at random.
    - **Evidence:**
        - We checked the method on {len(test_credit):,} customers it had never
          seen. Among every 1,000 customers, it would call about
          {_per_1000_called}; about {_caught} of those would have defaulted.
        - Calling the same number of customers at random would reach only about
          {round(_per_1000_called * (1 - baseline))} future defaulters, so the
          method finds roughly {_caught / (_per_1000_called * (1 - baseline)):.1f}
          times as many.
        - The recent payment record matters most: {_late.loc[-1]:.0%} of
          customers who paid on time in September defaulted the next month,
          against {_late.loc[1]:.0%} of those one month late and
          {_late.loc[2]:.0%} of those two months late.
    - **Limits:**
        - Of every {_per_1000_called} people called, about {_wasted}
          ({1 - _precision:.0%}) would have paid anyway, so the calls should be
          worded as a helpful offer, not an accusation.
        - Of the roughly {_defaulters_per_1000} customers in every 1,000 who will
          default, about {_missed} ({1 - _recall:.0%}) would not be called,
          because their records looked like those of customers who pay; the calls
          will reduce defaults, not prevent most of them.
        - The method gives a likelihood, not a certainty, and it cannot say *why*
          a particular customer will default, only that their record resembles
          those of people who did. It was built on 2005 data from one bank in
          Taiwan, so it should be rechecked on our own recent customers before we
          rely on it.
        - We deliberately did **not** let the method use a customer's sex,
          marital status or age. Laws such as the US Equal Credit Opportunity Act
          forbid lenders to treat people differently on those grounds, and our
          staff should be able to explain every call by something the customer
          did. Leaving them out cost almost nothing in accuracy (the measure of
          how well customers are ranked moved only from {logistic_auc:.3f} to
          {logistic_auc_without:.3f}). It does not guarantee that the calls fall
          equally on every group, so the bank should still check who is being
          called.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## AI attribution

    I used Claude (Anthropic), through Claude Code, to write the code for every
    part and to draft the written answers, which refer to the numbers produced by
    this notebook. I reviewed and edited the code, the outputs and the
    explanations.

    ---
    ## Before you submit

    1. Make sure that every cell has run successfully.
    2. Rename this file `SI618_HW06_<uniqname>.py`.
    3. Export it:
       ```bash
       uvx marimo export html --sandbox SI618_HW06_<uniqname>.py -o SI618_HW06_<uniqname>.html
       ```
    4. Upload both files to Canvas.
    """)
    return


if __name__ == "__main__":
    app.run()
