"""Resume inventories must preserve coverage after top-k ranking."""
import pytest

from hybrid import HybridIndex
from retrieval import Document, Evidence, build_graph, tokens


@pytest.mark.parametrize('question,section', [
    ('list all projects', 'Projects'),
    ('name all projects in this resume', 'Projects'),
    ('experience', 'Work Experience'),
    ('experince', 'Work Experience'),
    ('list all skills', 'Skills'),
])
def test_resume_inventory_includes_items_beyond_top_five(question, section):
    expected = tuple(Evidence(i, 'Text', f'Entry {i}: explicitly documented detail.', section)
                     for i in range(1, 9))
    unrelated = Evidence(9, 'Text', 'Unrelated education entry.', 'Education')
    doc = Document('resume.pdf', expected + (unrelated,), 9)

    class Agent:
        def plan(self, question, structured):
            return 'entry detail', ['entry detail'], ['text']

        def answer(self, question, evidence, **kwargs):
            assert evidence == list(expected)
            assert 'List every explicitly stated item' in question
            if section == 'Work Experience':
                assert 'employment history only' in question
            return 'All eight entries.', list(range(1, 9))

    result = build_graph().invoke({'query': question, 'document': doc,
                                  'index': HybridIndex.build(doc.evidence, tokens, None), 'agent': Agent()})
    assert len(result['evidence']) == 8
    assert result['trace'][-1]['tool'] == 'Resume section coverage'


def test_oversize_inventory_marks_partial_context():
    doc = Document('resume.pdf', tuple(Evidence(i, 'Text', f'Project {i}', 'Projects')
                                       for i in range(1, 31)), 30)

    class Agent:
        def plan(self, *args):
            return 'projects', ['projects'], ['text']

        def answer(self, question, evidence, **kwargs):
            assert len(evidence) == 24
            assert 'Context is partial' in question
            return 'Partial list.', [1]

    result = build_graph().invoke({'query': 'list all projects', 'document': doc, 'agent': Agent()})
    assert result['trace'][-1]['tool'].endswith('(partial)')
