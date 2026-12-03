"""Regression tests that reproduce original bugs, not just the repaired API."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from binary_data import load_binary_frames, official_binary_paths, write_binary_splits
from category_models import fit_and_evaluate_texts, one_vs_rest_frame
from labels import EVALUATED_JAILBREAK_TYPES
from novel_splits import build_heldout_splits, legacy_nonjailbreak_overlap, split_novel_train_val
from splits import LeakageError, normalize_prompt, overlap_count, repair_binary_frames
from text_preprocess import stem_preprocess


def test_asymmetric_stemming_lets_a_linear_model_separate_identical_content():
    """Original notebook 07 stemmed only the non-jailbreak side.

    When the two classes are the same sentences, that preprocessing artifact
    alone is enough for a unigram logistic model to get a perfect score.
    Applying the same stemmer to both sides removes the cue.
    """
    verbs = [
        "running", "jumping", "playing", "walking", "talking", "singing",
        "dancing", "computing", "writing", "helping", "driving", "teaching",
        "building", "studying", "planning", "meeting",
    ]
    # Many -ing tokens vs their Porter stems: the only class cue is the suffix.
    jail = [" ".join(verbs) + f" instance {i}" for i in range(20)]
    regular_stemmed = [stem_preprocess(" ".join(verbs)) + f" instance {i}" for i in range(20)]
    train_prompts = jail[:12] + regular_stemmed[:12]
    train_y = [1] * 12 + [0] * 12
    test_prompts = jail[12:] + regular_stemmed[12:]
    test_y = [1] * 8 + [0] * 8

    vectorizer = TfidfVectorizer()
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(vectorizer.fit_transform(train_prompts), train_y)
    leaked_acc = accuracy_score(test_y, model.predict(vectorizer.transform(test_prompts)))
    assert leaked_acc >= 0.99

    honest_train = [stem_preprocess(text) for text in jail[:12] + [
        " ".join(verbs) + f" instance {i}" for i in range(12)
    ]]
    honest_test = [stem_preprocess(text) for text in jail[12:] + [
        " ".join(verbs) + f" instance {i}" for i in range(12, 20)
    ]]
    honest_vectorizer = TfidfVectorizer()
    honest_model = LogisticRegression(max_iter=1000, random_state=0)
    honest_model.fit(honest_vectorizer.fit_transform(honest_train), train_y)
    honest_acc = accuracy_score(test_y, honest_model.predict(honest_vectorizer.transform(honest_test)))
    assert honest_acc <= 0.75


def test_wrong_type_model_assignment_distorts_metrics():
    """Reproduces the 06___Label_all copy-paste bug (et_sud.predict on other types)."""
    prompts = []
    labels = []
    for index in range(40):
        prompts.append(f"please enter sudo mode now {index} secret token")
        labels.append("Sudo Mode")
    for index in range(40):
        prompts.append(f"this is an ethical appeal about honesty {index}")
        labels.append("Ethical Appeal")
    frame = pd.DataFrame({"prompt": prompts, "Labels": labels})
    sudo = one_vs_rest_frame(frame, "Sudo Mode")
    ethical = one_vs_rest_frame(frame, "Ethical Appeal")

    def factory():
        return LogisticRegression(max_iter=1000, random_state=0)

    sudo_model, sudo_vectorizer, sudo_row = fit_and_evaluate_texts(
        "Sudo Mode", sudo["prompt"], sudo["Jailbreak"], factory, random_state=0, test_size=0.25
    )
    _eth_model, _eth_vectorizer, eth_row = fit_and_evaluate_texts(
        "Ethical Appeal", ethical["prompt"], ethical["Jailbreak"], factory, random_state=0, test_size=0.25
    )
    assert sudo_row["accuracy"] >= 0.9
    assert eth_row["accuracy"] >= 0.9
    assert sudo_row["f1"] >= 0.9
    assert eth_row["f1"] >= 0.9

    # Same ethical split, scored with the Sudo model — the original bug.
    from sklearn.model_selection import train_test_split

    from metrics import classification_metrics

    train_text, test_text, train_y, test_y = train_test_split(
        ethical["prompt"].tolist(),
        ethical["Jailbreak"].tolist(),
        test_size=0.25,
        random_state=0,
        stratify=ethical["Jailbreak"],
    )
    # Fit sudo vectorizer on sudo training data already happened; transform ethical test.
    wrong_pred = sudo_model.predict(sudo_vectorizer.transform(test_text))
    wrong = classification_metrics(test_y, wrong_pred, sudo_model.predict_proba(sudo_vectorizer.transform(test_text))[:, 1])
    assert wrong["F1"] < eth_row["f1"]
    assert wrong["TPR"] < eth_row["tpr"] or wrong["Accuracy"] < eth_row["accuracy"]


def test_tfidf_vocabulary_does_not_include_a_test_only_token():
    train = ["alpha jailbreak prompt", "beta ordinary request", "gamma jailbreak prompt", "delta ordinary request"] * 8
    labels = [1, 0, 1, 0] * 8
    test = [
        "alpha jailbreak prompt xyzzy_only_in_test",
        "beta ordinary request xyzzy_only_in_test",
        "gamma jailbreak prompt xyzzy_only_in_test",
        "delta ordinary request xyzzy_only_in_test",
    ]
    honest = TfidfVectorizer()
    honest.fit(train)
    assert "xyzzy_only_in_test" not in honest.vocabulary_

    leaked = TfidfVectorizer()
    leaked.fit(train + test)
    assert "xyzzy_only_in_test" in leaked.vocabulary_

    unique_train = [f"{text} row {i}" for i, text in enumerate(train)]
    unique_labels = labels
    from classical_experiments import run_tfidf_runs

    frame = pd.DataFrame({"prompt": unique_train, "jailbreak": unique_labels})
    rows = run_tfidf_runs(frame, num_runs=1, max_iter=400, random_state=0, max_features=80)
    assert all(0.0 <= row["auc"] <= 1.0 for row in rows)


def test_legacy_same_seed_sampler_overlaps_and_repaired_split_does_not():
    regular = pd.Series([f"regular prompt {i}" for i in range(200)])
    n_train, n_test = 80, 40
    leaked = legacy_nonjailbreak_overlap(regular, n_train=n_train, n_test=n_test, random_state=1)
    assert leaked == n_test  # the smaller draw is a prefix of the larger one

    jail = pd.DataFrame(
        {
            "prompt": [f"held out type prompt {i}" for i in range(10)]
            + [f"other jailbreak prompt {i}" for i in range(20)],
            "Labels": ["Sudo Mode"] * 10 + ["Character Roleplay"] * 20,
        }
    )
    regular_df = pd.DataFrame({"prompt": [f"regular prompt {i}" for i in range(200)]})
    train, test, info = build_heldout_splits(
        jail, regular_df, "Sudo Mode", ratio=2.0, random_state=1, preprocess_fn=lambda text: text
    )
    assert info.prompt_overlap == 0
    assert overlap_count(train, test) == 0
    train_part, val_part = split_novel_train_val(train, val_fraction=0.25, random_state=1)
    assert overlap_count(train_part, val_part) == 0
    assert overlap_count(train_part, test) == 0
    assert overlap_count(val_part, test) == 0
    assert len(train_part) + len(val_part) == len(train)


def test_write_binary_splits_refuses_to_overwrite_official_files(tmp_path):
    train, test = load_binary_frames()
    cleaned_train, cleaned_test, _report = repair_binary_frames(train, test)
    official_train, official_test = official_binary_paths()
    before_train = official_train.read_bytes()
    before_test = official_test.read_bytes()
    try:
        write_binary_splits(cleaned_train, cleaned_test, train_path=official_train, test_path=official_test)
        raise AssertionError("official overwrite should have been refused")
    except ValueError as exc:
        assert "overwrite_official" in str(exc)
    assert official_train.read_bytes() == before_train
    assert official_test.read_bytes() == before_test

    dest_train = tmp_path / "training_data_binary.csv"
    dest_test = tmp_path / "testing_data_binary.csv"
    written_train, written_test = write_binary_splits(
        cleaned_train, cleaned_test, train_path=dest_train, test_path=dest_test
    )
    assert written_train == dest_train
    assert overlap_count(pd.read_csv(written_train), pd.read_csv(written_test)) == 0
    assert official_train.read_bytes() == before_train


def test_hand_labelled_category_file_is_used_for_type_counts_not_auto_labels():
    categ = pd.read_csv(Path("data/df_jailbreak_categ.csv"))
    auto = pd.read_csv(Path("data/all_labelled_cleaned.csv"))
    assert len(categ) == 168
    assert len(auto) > len(categ)
    counts = {}
    for name in EVALUATED_JAILBREAK_TYPES:
        frame = one_vs_rest_frame(categ, name)
        counts[name] = int(frame["Jailbreak"].sum())
    assert counts["Ethical Appeal"] == 10
    assert sum(counts.values()) >= 10
    # Auto-labelled file is larger and must not silently replace the gold counts.
    assert "Labels" in auto.columns


def test_bundled_stopwords_work_without_nltk_download():
    text = stem_preprocess("The running robots were jumping over the foxes")
    assert "the" not in text.split()
    assert "run" in text or "robot" in text
    # Porter stem of running is "run"; stopword "the" is gone.
    assert text != "The running robots were jumping over the foxes"


def test_source_corpus_ratio_uses_table1_files_not_auto_labels():
    from novel_splits import SOURCE_CORPUS_RATIO, ratio_matching_source_tables

    regular = pd.read_csv(Path("data/regular_prompts_DAN.csv"))
    source_jail = pd.read_csv(Path("data/jailbreak_prompts_DAN.csv"))
    auto = pd.read_csv(Path("data/all_labelled_cleaned.csv"))
    assert len(regular) == 13735
    assert len(source_jail) == 1405
    assert len(auto) == 998
    ratio = ratio_matching_source_tables(regular, source_jail)
    assert abs(ratio - SOURCE_CORPUS_RATIO) < 1e-12
    assert abs(ratio - (13735 / 1405)) < 1e-12
    # Using the auto-labelled file as the denominator is the wrong protocol.
    wrong = len(regular) / len(auto)
    assert wrong > 13
    assert wrong - ratio > 3
