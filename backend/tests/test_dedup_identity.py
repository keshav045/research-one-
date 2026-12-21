from backend.models.schemas import Paper
from backend.services.ranker import filter_and_deduplicate

def paper(pid, title, year, authors, doi=""):
    return Paper(id=pid, title=title, authors=authors, publicationYear=year, doi=doi, abstract="A sufficiently long research abstract for testing.", journalConference="", source="arXiv")

def test_title_fallback_does_not_merge_different_years():
    first = paper("one", "Annual Review", 2020, ["Alice Smith"])
    second = paper("two", "Annual Review", 2021, ["Bob Jones"])
    assert len(filter_and_deduplicate([first, second])) == 2

def test_title_fallback_does_not_merge_disjoint_authors():
    first = paper("one", "Editorial", 2020, ["Alice Smith"])
    second = paper("two", "Editorial", 2020, ["Bob Jones"])
    assert len(filter_and_deduplicate([first, second])) == 2

def test_title_fallback_resolves_distinct_candidates_without_id_collision():
    first = paper("one", "Editorial", 2020, ["Alice Smith"])
    second = paper("two", "Editorial", 2020, ["Bob Jones"])
    duplicate = paper("three", "Editorial", 2020, ["A. Smith"])
    result = filter_and_deduplicate([first, second, duplicate])
    assert len(result) == 2
    assert len({p.canonical_id for p in result}) == 2

def test_ambiguous_title_without_authors_is_not_merged():
    first = paper("one", "Editorial", 2020, ["Alice Smith"])
    second = paper("two", "Editorial", 2020, ["Bob Jones"])
    unknown = paper("three", "Editorial", 2020, ["Unknown"])
    assert len(filter_and_deduplicate([first, second, unknown])) == 3

def test_shared_doi_takes_precedence_over_year_disagreement():
    first = paper("one", "Research Paper", 2020, ["Alice Smith"], "10.1234/example")
    second = paper("two", "Research Paper", 2021, ["Alice Smith"], "10.1234/example")
    assert len(filter_and_deduplicate([first, second])) == 1

def test_title_alias_of_identifier_merge_remains_searchable():
    first = paper("one", "Research Paper", 2020, ["Alice Smith"], "10.1234/example")
    variant = paper("two", "Research Paper Extended", 2020, ["Alice Smith"], "10.1234/example")
    later = paper("three", "Research Paper Extended", 2020, ["A. Smith"])
    assert len(filter_and_deduplicate([first, variant, later])) == 1

def test_non_latin_titles_and_versions_deduplicate_without_collisions():
    first = paper("one", "\u7814\u7a76\u65b9\u6cd5", 2020, ["Alice Smith"])
    second = paper("two", "\u7814\u7a76\u65b9\u6cd5 v2", 2020, ["Alice Smith"])
    third = paper("three", "\u7814\u7a76\u7ed3\u679c", 2020, ["Alice Smith"])
    assert len(filter_and_deduplicate([first, second, third])) == 2

def test_unicode_composition_does_not_split_same_title():
    first = paper("one", "Caf\u00e9", 2020, ["Alice Smith"])
    second = paper("two", "Cafe\u0301", 2020, ["Alice Smith"])
    assert len(filter_and_deduplicate([first, second])) == 1

def test_preprint_publisher_link_in_reverse_order():
    published = paper("pub", "A Comprehensive Study of Retrieval Methods", 2024, ["Alice Smith"], "10.1234/example")
    preprint = paper("pre", "A Comprehensive Study of Retrieval Methods", 2023, ["Alice Smith"], "10.48550/arxiv.2310.11511")
    result = filter_and_deduplicate([published, preprint])
    assert len(result) == 1
    assert result[0].doi == "10.1234/example"

def test_preprint_fallback_rejects_conflicting_authors_and_year_gap():
    title = "A Comprehensive Study of Retrieval Methods"
    preprint = paper("pre", title, 2020, ["Alice Smith"], "10.48550/arxiv.2001.11511")
    other = paper("pub", title, 2021, ["Bob Jones"], "10.1234/example")
    assert len(filter_and_deduplicate([preprint, other])) == 2
    late = paper("late", title, 2024, ["Alice Smith"], "10.1234/late")
    assert len(filter_and_deduplicate([preprint, late])) == 2