from db.session import get_engine


def test_get_engine_honours_each_url():
    """The first URL used must not win for every later caller."""
    a = get_engine("postgresql://u:p@localhost/one")
    b = get_engine("postgresql://u:p@localhost/two")
    assert a.url.database == "one"
    assert b.url.database == "two"
    assert get_engine("postgresql://u:p@localhost/one") is a
