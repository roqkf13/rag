from policy_rag.shared.domain.fingerprint import fingerprint


def test_fingerprint_is_stable_short_and_order_sensitive():
    assert fingerprint(["a", "b"]) == fingerprint(["a", "b"])
    assert fingerprint(["a", "b"]) != fingerprint(["b", "a"])
    assert fingerprint(["ab"]) != fingerprint(["a", "b"])
    assert len(fingerprint(["a"])) == 12
