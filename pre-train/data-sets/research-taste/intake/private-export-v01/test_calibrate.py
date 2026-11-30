import unittest
from calibrate import vector_benchmark, text_benchmark

class CalibrationTests(unittest.TestCase):
    def test_text_updated_result(self):
        rows={r['fixture']:r for r in text_benchmark()}; self.assertTrue(rows['updated_result']['numeric_signature_changed']); self.assertGreater(rows['updated_result']['cosine'],.95); self.assertLess(rows['paraphrased_method']['cosine'],.9)
    def test_vector_receipt(self):
        for r in vector_benchmark(32,8,16):
            self.assertGreaterEqual(r['exact_matches'],8); self.assertLessEqual(r['retrieved_matches'],r['exact_matches']); self.assertLessEqual(r['rerank_fraction'],1)
if __name__=='__main__': unittest.main()
