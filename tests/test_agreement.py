from stt.agreement import local_agreement, retracted_words


def test_local_agreement_commits_only_the_agreed_prefix():
    assert local_agreement([], "hello there".split()) == ([], ["hello", "there"])
    stable, unstable = local_agreement("hello there my".split(), "hello there mister".split())
    assert stable == ["hello", "there"] and unstable == ["mister"]


def test_retracted_words_counts_stable_words_that_changed():
    # stable prefixes grow, then the final text revises "there" -> "their"
    history = [["hello"], ["hello", "there"]]
    assert retracted_words(history, ["hello", "their", "friend"]) == 1
    assert retracted_words(history, ["hello", "there", "friend"]) == 0
    assert retracted_words([], ["anything"]) == 0
