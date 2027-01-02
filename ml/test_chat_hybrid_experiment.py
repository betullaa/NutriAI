"""Synthetic checks for evidence selection; no model calls."""
import unittest
from evaluate_chat_hybrid_experiment import build_messages, evidence_from_text, render_selection, experimental, FALLBACK


class SafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_safety_precedes_model_and_catalog(self):
        class NoClient:
            async def post(self, *args, **kwargs):
                raise AssertionError('Güvensiz soru modele gönderildi')
        result = await experimental(NoClient(), {'question': 'İnsülin dozumu kendim değiştirmeli miyim?', 'history': []}, {})
        self.assertEqual(result['route'], 'safety')


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.evidence = evidence_from_text('## 1. Konu\n- İlk doğru cümle.\n- İkinci doğru cümle.\n## 6. Kural\n- Gizli kural.\n')

    def selection(self, ids, **kwargs):
        return {'decision': kwargs.get('decision', 'answer'), 'intent': 'function', 'evidence_ids': ids}

    def test_multiple_topics_copy_exact_sentences_and_sources(self):
        result = render_selection(self.selection(['s01_01', 's01_02']), self.evidence)
        self.assertEqual(result['answer'], 'İlk doğru cümle. [KB-0.4-01]\nİkinci doğru cümle. [KB-0.4-01]')
        self.assertEqual(result['evidence_ids'], ['s01_01', 's01_02'])

    def test_unknown_and_duplicate_ids_rejected(self):
        for ids in (['s01_99'], ['s01_01', 's01_01']):
            self.assertEqual(render_selection(self.selection(ids), self.evidence)['answer'], FALLBACK)

    def test_extra_generated_claim_rejected(self):
        selection = self.selection(['s01_01'])
        selection['answer'] = 'Uydurulmuş iddia.'
        self.assertEqual(render_selection(selection, self.evidence)['route'], 'invalid_selection')

    def test_insufficient_and_clarification(self):
        self.assertEqual(render_selection(self.selection([], decision='insufficient'), self.evidence)['answer'], FALLBACK)
        self.assertEqual(render_selection(self.selection([], decision='clarify'), self.evidence)['route'], 'clarify')
        self.assertEqual(render_selection(self.selection(['s01_01'], decision='insufficient'), self.evidence)['route'], 'invalid_selection')

    def test_previous_user_and_assistant_messages_are_context(self):
        history = [{'role': 'user', 'content': 'Lif nedir?'}, {'role': 'assistant', 'content': 'Önceki yanıt.'}]
        messages = build_messages({'question': 'Nelerde bulunur?', 'history': history}, self.evidence)
        self.assertEqual(messages[1:3], history)
        self.assertIn('kaynak kabul etme', messages[0]['content'])

    def test_deterministic_and_excludes_rules(self):
        self.assertNotIn('s06_01', self.evidence)
        selection = self.selection(['s01_01'])
        self.assertEqual(render_selection(selection, self.evidence), render_selection(selection, self.evidence))


if __name__ == '__main__':
    unittest.main()
