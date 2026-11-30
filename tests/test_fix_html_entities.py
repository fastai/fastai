from fastai.text.core import fix_html


def test_decodes_proper_html_entities():
    assert fix_html("Tom &amp; Jerry") == "Tom & Jerry"
    assert fix_html("&#39;hi&#39;") == "'hi'"
    assert fix_html("a &nbsp; &#36;") == "a   $"
    assert fix_html("&quot;hi&quot;") == "'hi'"


def test_keeps_legacy_entity_spellings():
    assert fix_html("Sarah amp; Duck...") == "Sarah & Duck …"
    assert fix_html("a nbsp; #36;") == "a   $"
