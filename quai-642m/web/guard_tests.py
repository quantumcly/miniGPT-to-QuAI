"""Regression cases for repeated language, role boundaries and legitimate maths."""
import unittest
from generation_guard import inspect_text, safe_stream_prefix, repeated_token_ids, apply_loop_penalty


class GuardTests(unittest.TestCase):
    def test_screenshot_qa_loop_stops_at_first_extra_role(self):
        text='霜重于泉源\n答：霜重于泉源\n答：霜重于泉源'
        end, reason, _=inspect_text(text,'qa')
        self.assertEqual(text[:end],'霜重于泉源')
        self.assertEqual(reason,'turn_boundary')

    def test_raw_loop_is_detected_without_role_protocol(self):
        text='霜重于泉源\n答：霜重于泉源\n答：霜重于泉源'
        end, reason, _=inspect_text(text,'raw')
        self.assertEqual(text[:end].strip(),'霜重于泉源')
        self.assertEqual(reason,'repetition')

    def test_in_sentence_loop(self):
        text='解释：水蒸气是气态的水。'*3
        end, reason, _=inspect_text(text,'raw')
        self.assertEqual(text[:end],'解释：水蒸气是气态的水。')
        self.assertEqual(reason,'repetition')

    def test_digits_and_math_are_exempt(self):
        for text in ['111+111=222。\n答案：222。','0.'+'0'*32+'1','11111111'*4,'1+1=2\n1+1=2\n1+1=2','小数点对齐，725+368=1093，结果是10.93。\n答案：10.93。']:
            self.assertIsNone(inspect_text(text,'solve'),text)

    def test_normal_repeated_terminology_is_allowed(self):
        self.assertIsNone(inspect_text('水由氢和氧组成。水蒸气是气态的水。水结冰后是固态的水。','qa'))

    def test_numbered_repeated_sentence_is_not_a_new_fact(self):
        text='1. 床前明月光，疑是地上霜。\n2. 举头望明月，低头思故乡。\n3. 举头望明月，低头思故乡。'
        end, reason, _=inspect_text(text,'qa')
        self.assertEqual(text[:end].strip(),'1. 床前明月光，疑是地上霜。\n2. 举头望明月，低头思故乡。')
        self.assertEqual(reason,'repetition')

    def test_role_split_across_stream_chunks(self):
        for partial in ['\n','\n答','\n答：']:
            text='回答完成。'+partial
            decision=inspect_text(text,'qa')
            visible=text[:decision[0]] if decision else safe_stream_prefix(text,'qa')
            self.assertEqual(visible,'回答完成。')
        self.assertEqual(safe_stream_prefix('答案：222。','qa'),'答案：222。')

    def test_adaptive_only_after_generated_phrase_repeats(self):
        self.assertFalse(repeated_token_ids([1,2,3,4,5,6,7,8]))
        self.assertEqual(repeated_token_ids([1,2,3,4,1,2,3,4]),{1,2,3,4})

    def test_penalty_sign_and_numeric_eos_protection(self):
        import torch
        class Tokenizer:
            eos_token_id=2
            bos_token_id=1
            def decode(self, ids, **kwargs):return {2:'<eos>',3:'霜',4:'111',5:'重',6:'。'}[ids[0]]
        logits=torch.tensor([0.,0.,5.,2.,9.,-2.,8.])
        changed=apply_loop_penalty(logits,[2,3,4,5]*2,Tokenizer())
        self.assertTrue(changed)
        self.assertAlmostEqual(float(logits[3]),2/1.1,places=5)
        self.assertAlmostEqual(float(logits[5]),-2*1.1,places=5)
        self.assertEqual(float(logits[2]),5.)
        self.assertEqual(float(logits[4]),9.)


if __name__=='__main__':unittest.main(verbosity=2)
